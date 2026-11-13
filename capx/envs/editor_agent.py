"""Tool-using learned-skills editor, as an alternative to one model call.

The production editor in ``capx.envs.learned_skills`` sees the previous run
document and one attempt's truncated streams, and must compress everything in
a single reply.  This module gives the same job to a read-only Claude Code
session instead:

  * the previous run document and the current learned list;
  * the attempt that just finished, as raw files;
  * every earlier attempt, as raw files, plus a one-line index.

With ``learned_skills_agent_frames`` set, the finished attempt's composite
video is sampled into a handful of stills under ``attempt/frames/``.  The
video records one frame per API action, so a still's position is its place
in the episode; the editor can see where the hand was and what it touched,
which the numeric streams never show.  Frames stay out of the prompt (and
out of the bundle) unless the key is set.

The session runs with only ``Read``/``Grep``/``Glob``, path-scoped to a
self-contained bundle, and returns the same
``{"doc": ..., "operations": [...]}`` payload through ``--json-schema``.  The
caller applies it through the existing gates, so the session cannot bypass the
rule-size, evidence-seed or rule-count limits.

The bundle is kept below ``<output_dir>/learned_skills/editor_agent/`` for
audit: the document and skills it was given, the files it could read, and the
reply it produced.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from capx.envs.learned_skills import (
    LearnedOverlay,
    format_block,
    parse_editor_reply,
)

CLAUDE_BIN = shutil.which("claude") or "/usr/bin/claude"

# The model writes the whole run document and the operations in one reply.
EDITOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "doc": {"type": "string"},
        "operations": {
            "type": "array",
            "maxItems": 32,
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["add", "revise", "delete"]},
                    "name": {"type": "string"},
                    "rule": {"type": "string"},
                    # Kept so replies that still carry the old field validate;
                    # apply_patch drops it and nothing is injected from it.
                    "body": {"type": "string"},
                    "evidence_seeds": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                    "reason": {"type": "string"},
                },
                "required": ["op", "name", "evidence_seeds"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["doc", "operations"],
    "additionalProperties": False,
}


def _verdict(record: dict[str, Any]) -> str:
    if record.get("timed_out"):
        return "TIMED OUT"
    if record.get("task_completed") is True:
        return "SUCCEEDED"
    return "FAILED"


def _system_prompt(
    *, max_skills: int, min_evidence: int, doc_max_chars: int, frames: int = 0
) -> str:
    frames_file = (
        f"\n- attempt/frames/ -- {frames} stills sampled from the attempt's "
        "composite video; index.md gives each still's position in the episode. "
        "Read two to four of them; not every still."
        if frames > 0
        else ""
    )
    frames_evidence = (
        " The frames show what the streams cannot: where the hand was, whether "
        "it lifted before moving, what it touched. A fact that comes from a "
        "frame must still be written as a step or a reading the next program "
        "can produce; the next attempt does not see this video."
        if frames > 0
        else ""
    )
    return f"""You maintain two things for a robot agent that solves one task by reading GelSight tactile sensors.

1. RUN DOCUMENT: a compact, structured record of what the whole run has established. It is the only history summary that carries forward, and it is never shown to the agent.
2. LEARNED SKILLS: at most {max_skills} one-line rules distilled from that document and injected into the agent's prompt.

You work inside a self-contained bundle and can read, grep and glob only inside it:

- state/run_doc.md -- the previous run document, written after the seed before this one.
- state/learned_skills.md and state/learned_skills.json -- the rules currently injected, with the seeds that support them.
- attempt/ -- the attempt that just finished. verdict.json and check_detail.json are the outcome; stdout.log, stderr.log and program.py are the raw measurement. task_prompt.txt is the prompt the agent was given.{frames_file}
- history/index.md -- one line per earlier attempt: verdict, reward, check detail, log size. Start here.
- history/seed_NNN/ -- every earlier attempt, same layout, plus injected_skills.md (the learned block that attempt was shown). These files are the evidence behind the document you were handed. Open one only when a claim needs it.

Read attempt/verdict.json and attempt/check_detail.json first, then the parts of attempt/stdout.log that carry readings. If attempt/stderr.log is non-empty, read it before anything else: a raise is the clearest evidence of what the attempt believed it was required to see. The task prompt is long and nearly identical across seeds: read attempt/task_prompt.txt once and do not re-read it per history seed.

EVIDENCE ORDER. The check detail and the raw streams decide what happened. The program is the only place the control flow is visible: read it across attempts to see which branch, which loop and which order each one used, and what the successful ones did at the same point that this one did not; do not treat a line as proof that a step ran. The task prompt is the goal for this scene, including any seed-specific target: it explains the check detail, but its goal or API text is not a skill. A constant that happened to work in this attempt belongs in the run document, not in a skill; a skill must still hold after the scene changes.{frames_evidence}

Before you write a rule or a fact about an earlier seed, open that seed's files and check the number you are about to cite. A claim you did not verify is worse than no claim: the document is the only history the next editor receives.

Before you write anything, answer these for yourself:
- Why did this attempt stop?
- Which earlier attempt succeeded, and what did its program do at the same point that this one did not: a step, a retreat, a check, a different order?
- If an earlier seed stopped the same way, which seeds were they, and why has no rule covered it yet?
- If a required reading was never obtained (a close that met nothing, a one-sided read, a pose that missed the can), the rule should say what to measure next: that is a missing measurement, not a misread one.
- Was this stop caused by the attempt treating a learned rule as a hard condition it had to satisfy? A rule that was obeyed and still failed is a defective rule, not a missing one.

STEP 1 - UPDATE THE DOCUMENT. Rewrite it; do not append endlessly. Keep it under {doc_max_chars} characters. Use exactly these sections:

# RUN LOG - <task>
## Confirmed facts
- [seed 3,5] <a measured relationship, with the number>
## Dead ends
- [seed 1,11] <what was tried and the failure it produced>
## Open questions
- <what the run still does not know>
## Trial log
- seed N: <action -> outcome -> key measurement>

Facts and dead ends must cite the seeds that support them. Keep every fact or dead end that later evidence has not contradicted. Compact older trial-log lines before dropping facts.

STEP 2 - UPDATE THE SKILLS. A skill is what the next agent should know, in one line: what a reading means, what to measure next when a reading is missing, or the step that follows from a reading (for example "when the gripper opens above the slot but the can stays between the fingers, lift the wrist before the program ends"). It is background for the next agent's own decisions, not a condition on whether the attempt may continue. It is not the task description and not an API tutorial. The rule line is the only text the next agent sees: evidence and worked calculations stay in the run document. The `body` field exists only so older replies still parse; it is not delivered and must stay empty.

Rules for a skill:
- The `rule` is one line, at most 240 characters, no newlines.
- Aim to include the number or the measurement channel that makes it checkable (depth, shear, coherence, force, relief, anisotropy, contact, texture, hardness, load, ...). A rule that names neither is hard for the next agent to verify.
- No history and no narrative ("we tried", "in the last attempt"). Write the rule as it should be followed next time.
- The patch gate refuses a rule that carries a world-frame coordinate triple or restates a scoring formula; name the channel or the relationship the next attempt can re-measure instead.
- The one hard rule: never write a rule that tells the agent to abort, raise, stop the trial, refuse to score, require a condition before proceeding, or give up. Defining a "real" or "valid" grasp is how that happens, so state what a reading means and what it does not mean, and leave the next attempt free to proceed. A rule that was obeyed and stopped the attempt is worse than no rule; a rule that merely wasted a step is not.

Rules for changes:
- Add or revise a skill only when at least {min_evidence} distinct seeds support it, and cite them in evidence_seeds. Every cited seed must already appear in the run document you were given, or be this attempt's seed.
- Delete a skill when the evidence contradicts it; cite the contradicting seeds. If this attempt stopped because of a rule in the current learned list, that rule is wrong: delete it or replace it with a more accurate statement. A rule that two seeds obeyed without changing the outcome should be deleted.
- If attempt/stderr.log shows a RuntimeError or another raise whose condition came from a learned rule (for example "requires both open pads >= 33.8 mm" or "refusing to score an empty or clipped grasp"), that rule is defective even when its number is correct: delete it.
- Add at most 2 new skills in one update. A larger batch has not been paid for by enough evidence and crowds out the rule the next attempt needs.
- Keep at most {max_skills} skills. Revise or delete before adding when the list is full.
- If the evidence is not enough for any change, return an empty operations list.

Return one JSON object with the complete new document and the operations."""


def _write_attempt(record: dict[str, Any], dest: Path, task_prompt: str | None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    verdict = {
        "seed": record.get("seed"),
        "verdict": _verdict(record),
        "reward": record.get("reward"),
        "task_completed": record.get("task_completed"),
        "timed_out": record.get("timed_out"),
        "sandbox_rc": record.get("sandbox_rc"),
        "elapsed_s": record.get("elapsed_s"),
    }
    (dest / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    (dest / "check_detail.json").write_text(
        json.dumps(record.get("check_detail") or {}, indent=2, ensure_ascii=False)
        + "\n"
    )
    (dest / "stdout.log").write_text(record.get("stdout") or "")
    (dest / "stderr.log").write_text(record.get("stderr") or "")
    (dest / "program.py").write_text(record.get("code") or "")
    if task_prompt is not None:
        (dest / "task_prompt.txt").write_text(task_prompt)


def _sample_attempt_frames(
    video: Path, dest: Path, count: int, max_width: int
) -> dict[str, Any]:
    """Write ``count`` stills from the attempt's composite video.

    The recorder writes one frame per API action, in order, so a still's
    index is its place in the episode.  Stills are sampled evenly across the
    whole clip (first and last included) and written next to an ``index.md``
    that states the layout and each still's position.  A missing or
    unreadable video yields ``saved=0`` and never raises: frames are optional
    evidence, not a reason to lose the seed's edit.
    """
    import cv2
    from PIL import Image

    dest.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {"saved": 0, "error": "cannot open video"}
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if total <= 0 or count <= 0:
            return {"saved": 0, "error": "no frames", "width": width, "height": height}
        picks = sorted(
            {round(i * (total - 1) / max(count - 1, 1)) for i in range(count)}
        )
        saved: list[dict[str, Any]] = []
        wanted = iter(picks)
        next_pick = next(wanted, None)
        index = 0
        while next_pick is not None:
            ok, frame = cap.read()
            if not ok:
                break
            if index == next_pick:
                if max_width and frame.shape[1] > max_width:
                    scale = max_width / frame.shape[1]
                    frame = cv2.resize(
                        frame,
                        (max_width, int(round(frame.shape[0] * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                out = dest / f"frame_{len(saved):02d}.png"
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(out)
                saved.append({"name": out.name, "index": index})
                next_pick = next(wanted, None)
            index += 1
    finally:
        cap.release()

    if width >= 1000:
        layout = (
            "scene camera (left) | wrist camera (middle) | gel column (right: "
            "left tactile on top, right tactile below)"
        )
    elif width >= 600:
        layout = (
            "scene camera (left) | gel column (right: left tactile on top, "
            "right tactile below)"
        )
    else:
        layout = "composite frame"
    lines = [
        "# Attempt frames",
        "",
        f"video_combined.mp4: {total} frames, {width}x{height}, one frame per API "
        "action (not per physics step), in episode order.",
        f"Sampled {len(saved)} stills. Layout: {layout}.",
        "",
    ]
    for info in saved:
        frac = info["index"] / max(total - 1, 1)
        if info["index"] == 0:
            where = "start"
        elif info["index"] == total - 1:
            where = "final"
        else:
            where = f"{frac:.0%} through"
        lines.append(f"- {info['name']} -- {where}, frame {info['index']}/{total - 1}")
    (dest / "index.md").write_text("\n".join(lines) + "\n")
    return {
        "saved": len(saved),
        "total": total,
        "width": width,
        "height": height,
    }


def build_bundle(
    *,
    run_dir: Path,
    seed: int,
    bundle: Path,
    record: dict[str, Any],
    overlay: LearnedOverlay,
    run_doc: str,
    task_prompt: str,
    task: str,
    max_skills: int,
    min_evidence: int,
    doc_max_chars: int,
    frames: int = 0,
    frames_width: int = 1120,
) -> dict[str, Any]:
    """Write every file the editor session may read.

    With ``frames > 0`` the finished trial's ``video_combined.mp4`` is sampled
    into ``attempt/frames/`` (see :func:`_sample_attempt_frames`) and the
    prompt tells the editor the stills exist.  Returns the frame audit dict.
    """
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)

    # A handful is enough evidence per attempt; cap the ask even if a config
    # carries a larger number.
    frames = max(0, min(int(frames), 16))
    frames_width = max(320, min(int(frames_width), 1568))

    state = bundle / "state"
    state.mkdir()
    (state / "run_doc.md").write_text(run_doc or "(the run document is empty)\n")
    (state / "learned_skills.md").write_text(
        format_block(overlay) or "(no learned skills yet)\n"
    )
    (state / "learned_skills.json").write_text(
        json.dumps(overlay.to_dict(), indent=2) + "\n"
    )

    _write_attempt(record, bundle / "attempt", task_prompt)

    frame_info: dict[str, Any] = {"saved": 0}
    if frames > 0:
        trials = sorted(
            run_dir.glob(f"trial_{seed:02d}_taskcompleted_*"),
            key=lambda path: path.stat().st_mtime,
        )
        video = trials[-1] / "video_combined.mp4" if trials else None
        if video is not None and video.is_file():
            frame_info = _sample_attempt_frames(
                video, bundle / "attempt" / "frames", frames, frames_width
            )
        else:
            frame_info = {"saved": 0, "error": "no video for this trial"}

    history = bundle / "history"
    history.mkdir()
    index_lines = [
        "# Seed index",
        "",
        "One line per earlier attempt. Open a seed's files only to verify a",
        "number you are about to cite; do not read every log.",
        "",
    ]
    for earlier in range(1, seed):
        record_path = run_dir / "trace_chain" / f"seed_{earlier:03d}.json"
        if not record_path.exists():
            continue
        earlier_record = json.loads(record_path.read_text())
        _write_attempt(earlier_record, history / f"seed_{earlier:03d}", None)
        injected = run_dir / "learned_skills" / f"seed_{earlier - 1:03d}.md"
        if injected.exists():
            (history / f"seed_{earlier:03d}" / "injected_skills.md").write_text(
                injected.read_text()
            )
        detail = json.dumps(
            earlier_record.get("check_detail") or {},
            ensure_ascii=False,
            sort_keys=True,
        )
        if len(detail) > 400:
            detail = detail[:397] + "..."
        stdout = earlier_record.get("stdout") or ""
        index_lines.append(
            f"- seed {earlier}: {_verdict(earlier_record)} "
            f"reward={earlier_record.get('reward')} "
            f"elapsed={round(earlier_record.get('elapsed_s') or 0)}s "
            f"stdout={len(stdout.splitlines())} lines/{len(stdout)} chars\n"
            f"  check_detail: {detail}"
        )
    (history / "index.md").write_text("\n".join(index_lines) + "\n")

    frames_line = (
        f"\n- attempt/frames/ -- {frames} stills from seed {seed}'s "
        "video_combined.mp4, with index.md giving each still's position"
        if frame_info.get("saved")
        else ""
    )
    (bundle / "brief.md").write_text(
        f"""# Editor bundle: seed {seed}

RUN: {run_dir.name}
TASK: {task}
SEED: {seed} (the attempt that just finished)

FILES
- state/run_doc.md -- the document written after seed {seed - 1}
- state/learned_skills.md -- the exact learned block seed {seed}'s prompt carried
- attempt/ -- seed {seed}: verdict.json, check_detail.json, stdout.log, stderr.log, program.py, task_prompt.txt{frames_line}
- history/index.md -- one line per earlier attempt: verdict, reward, check detail
- history/seed_NNN/ -- every earlier attempt, same layout, plus injected_skills.md

Read attempt/verdict.json and attempt/check_detail.json first. The task prompt is long; read attempt/task_prompt.txt once. Use history/index.md as the map: open a history seed's files only to verify a number you are about to cite.

Return the complete new run document and the skill operations as one JSON object.
"""
    )
    (bundle / "system_prompt.txt").write_text(
        _system_prompt(
            max_skills=max_skills,
            min_evidence=min_evidence,
            doc_max_chars=doc_max_chars,
            frames=int(frame_info.get("saved") or 0),
        )
    )
    return frame_info


def run_agent_session(
    *,
    bundle: Path,
    seed: int,
    model: str,
    effort: str,
    max_turns: int,
    timeout_s: int,
    max_budget_usd: float | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Call the headless session; returns (parsed payload, audit metadata)."""
    allowed = [
        f"Read({bundle}/**)",
        f"Grep({bundle}/**)",
        f"Glob({bundle}/**)",
    ]
    cmd = [
        CLAUDE_BIN,
        # User settings point ANTHROPIC_BASE_URL at a local proxy that is not
        # running; the process environment carries the endpoint that works.
        "--setting-sources",
        "",
        "--model",
        model,
        "--effort",
        effort,
        "--system-prompt",
        (bundle / "system_prompt.txt").read_text(),
        "-p",
        f"Read brief.md and do the editor work for seed {seed}. "
        "Return the JSON object the schema asks for.",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(EDITOR_SCHEMA),
        "--tools",
        "Read,Grep,Glob",
        "--allowedTools",
        *allowed,
        "--permission-mode",
        "default",
        "--max-turns",
        str(max_turns),
        "--no-session-persistence",
    ]
    if max_budget_usd:
        cmd.extend(["--max-budget-usd", str(max_budget_usd)])
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=bundle,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None, {
            "ok": False,
            "error": f"timeout after {timeout_s}s",
            "elapsed_s": round(time.time() - started, 1),
            "bundle": str(bundle),
        }
    elapsed = time.time() - started
    (bundle / "derived").mkdir(exist_ok=True)
    (bundle / "derived" / "agent_stdout.json").write_text(proc.stdout or "")
    (bundle / "derived" / "agent_stderr.txt").write_text(proc.stderr or "")
    if proc.returncode != 0:
        error = "nonzero exit"
        try:
            payload = json.loads(proc.stdout)
            error = str(payload.get("errors") or payload.get("subtype") or error)
        except ValueError:
            pass
        return None, {
            "ok": False,
            "error": f"rc={proc.returncode}: {error}",
            "elapsed_s": round(elapsed, 1),
            "bundle": str(bundle),
        }
    try:
        payload = json.loads(proc.stdout)
    except ValueError:
        return None, {
            "ok": False,
            "error": "reply is not JSON",
            "elapsed_s": round(elapsed, 1),
            "bundle": str(bundle),
        }
    structured = payload.get("structured_output")
    parsed = structured if isinstance(structured, dict) else None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("doc"), str):
        parsed = parse_editor_reply(str(payload.get("result") or ""))
    usage = payload.get("usage") or {}
    meta = {
        "ok": parsed is not None,
        "elapsed_s": round(elapsed, 1),
        "num_turns": payload.get("num_turns"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "cached_tokens": usage.get("cache_read_input_tokens"),
        "cost_usd": payload.get("total_cost_usd"),
        "permission_denials": len(payload.get("permission_denials") or []),
        "bundle": str(bundle),
    }
    if parsed is None:
        meta["error"] = "no usable document/operations in the reply"
    return parsed, meta


def run_seed_editor(
    *,
    config: dict[str, Any],
    run_dir: Path,
    record: Any,
    overlay: LearnedOverlay,
    run_doc: str,
    task_prompt: str,
    task: str,
    max_skills: int,
    min_evidence: int,
    doc_max_chars: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Build the bundle and run the editor session for one seed."""
    seed = int(record.seed)
    bundle = (
        Path(run_dir)
        / "learned_skills"
        / "editor_agent"
        / f"seed_{seed:03d}"
    )
    payload = {
        "seed": record.seed,
        "verdict": _verdict(record.meta | {
            "timed_out": record.timed_out,
            "task_completed": record.task_completed,
        }),
        "reward": record.reward,
        "task_completed": record.task_completed,
        "timed_out": record.timed_out,
        "sandbox_rc": record.sandbox_rc,
        "elapsed_s": record.elapsed_s,
        "stdout": record.stdout,
        "stderr": record.stderr,
        "code": record.code,
        "check_detail": record.check_detail,
    }
    frame_info = build_bundle(
        run_dir=Path(run_dir),
        seed=seed,
        bundle=bundle,
        record=payload,
        overlay=overlay,
        run_doc=run_doc,
        task_prompt=task_prompt,
        task=task,
        max_skills=max_skills,
        min_evidence=min_evidence,
        doc_max_chars=doc_max_chars,
        frames=int(config.get("learned_skills_agent_frames") or 0),
        frames_width=int(config.get("learned_skills_agent_frames_width") or 1120),
    )
    parsed, meta = run_agent_session(
        bundle=bundle,
        seed=seed,
        model=str(config.get("learned_skills_agent_model") or "deepseek-flash"),
        effort=str(config.get("learned_skills_agent_effort") or "medium"),
        max_turns=int(config.get("learned_skills_agent_max_turns") or 80),
        timeout_s=int(config.get("learned_skills_agent_timeout") or 2100),
        max_budget_usd=(
            float(config["learned_skills_agent_max_budget_usd"])
            if config.get("learned_skills_agent_max_budget_usd")
            else None
        ),
    )
    meta["frames"] = frame_info
    if parsed is not None:
        (bundle / "derived" / "parsed.json").write_text(
            json.dumps(parsed, indent=2) + "\n"
        )
    return parsed, meta
