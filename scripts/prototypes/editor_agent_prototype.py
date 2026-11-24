#!/usr/bin/env python3
"""Tool-using learned-skills editor, offline prototype.

One finished seed is replayed through a Claude Code session instead of the
single-shot editor call in ``capx/envs/trial.py``.  The session gets:

  * the previous run document and the learned-skill list it produced;
  * the attempt that just finished, as raw files;
  * every earlier attempt, as raw files, so a claim about seed 3 can be
    checked by opening seed 3 instead of trusting a summary.

It runs read-only inside a self-contained bundle (Read/Grep/Glob scoped to that
directory -- no Bash, no Write) and returns the same
``{"doc": ..., "operations": [...]}`` payload through ``--json-schema``.  The
patch is then applied through the production gates in
``capx.envs.learned_skills``, so the agent cannot bypass the rule-size,
evidence-seed or rule-count limits.

The bundle is kept for audit::

    <out-root>/<run>_seed_007/
        brief.md
        state/run_doc.md            # doc after seed 6 (editor only)
        state/learned_skills.md     # exact block seed 7's prompt carried
        state/learned_skills.json
        attempt/                    # seed 7's files
        history/seed_001/ ...       # every earlier attempt
        derived/                    # parsed reply and post-gate overlay

Usage::

    ./.venv/bin/python3 scripts/prototypes/editor_agent_prototype.py \
        --run-dir outputs/gpt-6-astra/univtac_tactile_memory_match_learned \
        --seed 7

    # build the bundle but do not call the model
    ./.venv/bin/python3 scripts/prototypes/editor_agent_prototype.py \
        --run-dir ... --seed 7 --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from capx.envs.learned_skills import (  # noqa: E402
    LearnedOverlay,
    apply_patch,
    clamp_doc,
    format_block,
    parse_editor_reply,
    seeds_mentioned,
)

# Only these files are copied into an attempt directory.  The trace record is
# the source; everything else is a view of it.
ATTEMPT_JSON = ("check_detail",)
DEFAULT_OUT_ROOT = REPO / "outputs" / "_editor_agent"
CLAUDE_BIN = shutil.which("claude") or "/usr/bin/claude"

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


def _system_prompt(max_skills: int, min_evidence: int, doc_max_chars: int) -> str:
    """The production editor prompt, with a tools section.

    The wording of the document and skill rules is kept identical to
    ``build_editor_messages`` so a replay differs from the production editor
    only in what it can read, not in what it is asked to produce.
    """
    return f"""You maintain two things for a robot agent that solves one task by reading GelSight tactile sensors.

1. RUN DOCUMENT: a compact, structured record of what the whole run has established. It is the only history summary that carries forward, and it is never shown to the agent.
2. LEARNED SKILLS: at most {max_skills} one-line rules distilled from that document and injected into the agent's prompt.

You work inside a self-contained bundle and can read, grep and glob only inside it:

- state/run_doc.md -- the previous run document, written after the seed before this one.
- state/learned_skills.md and state/learned_skills.json -- the rules currently injected, with the seeds that support them.
- attempt/ -- the attempt that just finished. verdict.json and check_detail.json are the outcome; stdout.log, stderr.log and program.py are the raw measurement. task_prompt.txt is the prompt the agent was given.
- history/index.md -- one line per earlier attempt: verdict, reward, check detail, log size. Start here.
- history/seed_NNN/ -- every earlier attempt, same layout, plus injected_skills.md (the learned block that attempt was shown). These files are the evidence behind the document you were handed. Open one only when a claim needs it.

Read attempt/verdict.json and attempt/check_detail.json first, then the parts of attempt/stdout.log that carry readings. The task prompt is long and nearly identical across seeds: read attempt/task_prompt.txt once and do not re-read it per history seed.

EVIDENCE ORDER. The check detail and the raw streams decide every fact. The program says only what the attempt tried to run: use it to recover the control flow (which branch, which loop, which order), never as proof that a step happened. The task prompt is the goal for this scene, including any seed-specific target: it explains the check detail, but its goal or API text is not a skill. A constant that happened to work in this attempt belongs in the run document, not in a skill; a skill must still hold after the scene changes.

Before you write a rule or a fact about an earlier seed, open that seed's files and check the number you are about to cite. A claim you did not verify is worse than no claim: the document is the only history the next editor receives.

Before you write anything, answer this for yourself: why did this attempt stop? If an earlier seed stopped the same way, which seeds were they, and why has no rule covered it yet? Then check the other direction: was this stop caused by the attempt treating a learned rule as a hard condition it had to satisfy? A rule that was obeyed and still failed is a defective rule, not a missing one.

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

STEP 2 - UPDATE THE SKILLS. A skill's `rule` states what a reading means: which channel or condition, what the number implies, and what it does not imply. It is background for the next agent's own decisions, not a condition on whether the attempt may continue. It must be about how to read a measurement, not about what the task is or how to call a function. A skill may carry an optional `body` (at most 800 characters and 12 lines) only for a calculation or a measurement sequence -- how to obtain or compute a quantity; the next agent sees it verbatim under the rule.

Rules for a skill:
- The `rule` is one line, at most 240 characters, no newlines.
- Aim to include the number or the measurement channel that makes it checkable (depth, shear, coherence, force, relief, anisotropy, contact, texture, hardness, load, ...). A rule that names neither is hard for the next agent to verify.
- No history and no narrative ("we tried", "in the last attempt"). Write the rule as it should be followed next time.
- A rule may call a reading invalid or a measurement unavailable; say what that means for the measurement, not what it means for the attempt. Never write a rule or body that tells the agent to abort, raise, stop the trial, require a condition before proceeding, or give up. If a procedure is unavoidable, describe what to measure next (which channel, pose, or reference), not what to do after a failure.

Rules for changes:
- Add or revise a skill only when at least {min_evidence} distinct seeds support it, and cite them in evidence_seeds. Every cited seed must already appear in the run document you were given, or be this attempt's seed.
- Delete a skill when the evidence contradicts it; cite the contradicting seeds. If this attempt stopped because of a rule in the current learned list, that rule is wrong: delete it, or replace it with a more accurate statement about the reading. Do not tighten it into a stricter condition. A rule that two seeds obeyed without changing the outcome should be deleted.
- Keep at most {max_skills} skills. Revise or delete before adding when the list is full.
- If the evidence is not enough for any change, return an empty operations list.

Return one JSON object with the complete new document and the operations."""


def _verdict(record: dict[str, Any]) -> str:
    if record.get("timed_out"):
        return "TIMED OUT"
    if record.get("task_completed") is True:
        return "SUCCEEDED"
    return "FAILED"


def _load_path(run_dir: Path, name: str) -> Path:
    return run_dir / "learned_skills" / name


def _previous_artifacts(
    run_dir: Path, seed: int
) -> tuple[LearnedOverlay, str]:
    """The overlay and document seed ``seed`` started from."""
    if seed <= 1:
        return LearnedOverlay(seed=0, revision=0), ""
    overlay_path = _load_path(run_dir, f"seed_{seed - 1:03d}.json")
    doc_path = _load_path(run_dir, f"run_doc_seed_{seed - 1:03d}.md")
    overlay = (
        LearnedOverlay.from_dict(json.loads(overlay_path.read_text()))
        if overlay_path.exists()
        else LearnedOverlay(seed=0, revision=0)
    )
    doc = doc_path.read_text() if doc_path.exists() else ""
    return overlay, doc


def _record_path(run_dir: Path, seed: int) -> Path:
    return run_dir / "trace_chain" / f"seed_{seed:03d}.json"


def _task_prompt_path(run_dir: Path, seed: int) -> Path | None:
    matches = sorted(run_dir.glob(f"trial_{seed:02d}_*/prompts_and_responses/initial_prompt.txt"))
    return matches[0] if matches else None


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
    for key in ATTEMPT_JSON:
        value = record.get(key)
        (dest / f"{key}.json").write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        )
    (dest / "stdout.log").write_text(record.get("stdout") or "")
    (dest / "stderr.log").write_text(record.get("stderr") or "")
    (dest / "program.py").write_text(record.get("code") or "")
    if task_prompt is not None:
        (dest / "task_prompt.txt").write_text(task_prompt)


def build_bundle(
    *,
    run_dir: Path,
    seed: int,
    bundle: Path,
    task: str,
    max_skills: int,
    min_evidence: int,
    doc_max_chars: int,
) -> tuple[LearnedOverlay, str]:
    """Write every file the editor session may read.  Returns (overlay, doc)."""
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)

    overlay, run_doc = _previous_artifacts(run_dir, seed)
    state = bundle / "state"
    state.mkdir()
    (state / "run_doc.md").write_text(run_doc or "(the run document is empty)\n")
    (state / "learned_skills.md").write_text(
        format_block(overlay) or "(no learned skills yet)\n"
    )
    (state / "learned_skills.json").write_text(
        json.dumps(overlay.to_dict(), indent=2) + "\n"
    )

    task_prompt_file = _task_prompt_path(run_dir, seed)
    task_prompt = task_prompt_file.read_text() if task_prompt_file else None
    _write_attempt(
        json.loads(_record_path(run_dir, seed).read_text()),
        bundle / "attempt",
        task_prompt,
    )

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
        record_path = _record_path(run_dir, earlier)
        if not record_path.exists():
            continue
        record = json.loads(record_path.read_text())
        _write_attempt(record, history / f"seed_{earlier:03d}", None)
        injected = _load_path(run_dir, f"seed_{earlier - 1:03d}.md")
        if injected.exists():
            (history / f"seed_{earlier:03d}" / "injected_skills.md").write_text(
                injected.read_text()
            )
        detail = json.dumps(
            record.get("check_detail") or {}, ensure_ascii=False, sort_keys=True
        )
        if len(detail) > 400:
            detail = detail[:397] + "..."
        stdout = record.get("stdout") or ""
        index_lines.append(
            f"- seed {earlier}: {_verdict(record)} "
            f"reward={record.get('reward')} elapsed={round(record.get('elapsed_s') or 0)}s "
            f"stdout={len(stdout.splitlines())} lines/{len(stdout)} chars\n"
            f"  check_detail: {detail}"
        )
    (history / "index.md").write_text("\n".join(index_lines) + "\n")

    brief = f"""# Editor bundle: seed {seed}

RUN: {run_dir.name}
TASK: {task}
SEED: {seed} (the attempt that just finished)

FILES
- state/run_doc.md -- the document written after seed {seed - 1}
- state/learned_skills.md -- the exact learned block seed {seed}'s prompt carried
- attempt/ -- seed {seed}: verdict.json, check_detail.json, stdout.log, stderr.log, program.py, task_prompt.txt
- history/index.md -- one line per earlier attempt: verdict, reward, check detail
- history/seed_NNN/ -- every earlier attempt, same layout, plus injected_skills.md

Read attempt/verdict.json and attempt/check_detail.json first. The task prompt is long; read attempt/task_prompt.txt once. Use history/index.md as the map: open a history seed's files only to verify a number you are about to cite.

Return the complete new run document and the skill operations as one JSON object.
"""
    (bundle / "brief.md").write_text(brief)
    (bundle / "system_prompt.txt").write_text(
        _system_prompt(
            max_skills=max_skills,
            min_evidence=min_evidence,
            doc_max_chars=doc_max_chars,
        )
    )
    return overlay, run_doc


def run_agent(
    *,
    bundle: Path,
    seed: int,
    model: str,
    effort: str,
    max_turns: int,
    timeout_s: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call the headless session; returns (result payload, usage summary)."""
    allowed = [
        f"Read({bundle}/**)",
        f"Grep({bundle}/**)",
        f"Glob({bundle}/**)",
    ]
    user = (
        f"Read brief.md and do the editor work for seed {seed}. "
        "Return the JSON object the schema asks for."
    )
    cmd = [
        CLAUDE_BIN,
        # The user settings point ANTHROPIC_BASE_URL at a local proxy that is
        # not running; the process environment carries the endpoint that works.
        "--setting-sources",
        "",
        "--model",
        model,
        "--effort",
        effort,
        "--system-prompt",
        (bundle / "system_prompt.txt").read_text(),
        "-p",
        user,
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
    started = time.time()
    proc = subprocess.run(
        cmd,
        cwd=bundle,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed = time.time() - started
    (bundle / "derived").mkdir(exist_ok=True)
    (bundle / "derived" / "agent_stdout.json").write_text(proc.stdout)
    (bundle / "derived" / "agent_stderr.txt").write_text(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"claude exited rc={proc.returncode}; see derived/agent_stderr.txt"
        )
    payload = json.loads(proc.stdout)
    usage = {
        "elapsed_s": round(elapsed, 1),
        "num_turns": payload.get("num_turns"),
        "input_tokens": (payload.get("usage") or {}).get("input_tokens"),
        "cache_read_tokens": (payload.get("usage") or {}).get(
            "cache_read_input_tokens"
        ),
        "output_tokens": (payload.get("usage") or {}).get("output_tokens"),
        "cost_usd": payload.get("total_cost_usd"),
        "permission_denials": payload.get("permission_denials") or [],
    }
    return payload, usage


def _extract(payload: dict[str, Any]) -> dict[str, Any] | None:
    structured = payload.get("structured_output")
    if isinstance(structured, dict) and isinstance(structured.get("doc"), str):
        if isinstance(structured.get("operations"), list):
            return structured
    return parse_editor_reply(str(payload.get("result") or ""))


def _production_report(run_dir: Path, seed: int) -> dict[str, Any] | None:
    """What the single-shot editor wrote for the same seed, for comparison."""
    path = _load_path(run_dir, f"seed_{seed:03d}.json")
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return {
        "revision": data.get("revision"),
        "rules": [
            {"name": r.get("name"), "rule": r.get("rule")}
            for r in data.get("rules") or []
        ],
        "rejected": data.get("rejected") or [],
        "editor": data.get("editor") or {},
        "doc_chars": data.get("doc_chars"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--task", default="", help="task name for the brief")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--max-turns", type=int, default=80)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--max-skills", type=int, default=6)
    parser.add_argument("--min-evidence", type=int, default=2)
    parser.add_argument("--doc-max-chars", type=int, default=12000)
    parser.add_argument(
        "--dry-run", action="store_true", help="build the bundle, do not call the model"
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not _record_path(run_dir, args.seed).exists():
        parser.error(f"no trace record: {_record_path(run_dir, args.seed)}")

    bundle = args.out_root.resolve() / f"{run_dir.name}_seed_{args.seed:03d}"
    task = args.task or run_dir.name
    overlay, run_doc = build_bundle(
        run_dir=run_dir,
        seed=args.seed,
        bundle=bundle,
        task=task,
        max_skills=args.max_skills,
        min_evidence=args.min_evidence,
        doc_max_chars=args.doc_max_chars,
    )
    print(f"[prototype] bundle: {bundle}")

    if args.dry_run:
        print("[prototype] dry run: bundle built, model not called")
        return 0

    try:
        payload, usage = run_agent(
            bundle=bundle,
            seed=args.seed,
            model=args.model,
            effort=args.effort,
            max_turns=args.max_turns,
            timeout_s=args.timeout,
        )
    except Exception as exc:
        print(f"[prototype] editor session failed: {exc}")
        return 1

    parsed = _extract(payload)
    if parsed is None:
        print("[prototype] no usable document/operations in the reply")
        return 1

    record = json.loads(_record_path(run_dir, args.seed).read_text())
    new_doc, clamped = clamp_doc(parsed["doc"], args.doc_max_chars)
    available = seeds_mentioned(run_doc) | {args.seed}
    new_overlay, applied = apply_patch(
        overlay=overlay,
        patch=parsed,
        available_seeds=available,
        seed=args.seed,
        max_skills=args.max_skills,
        min_evidence=args.min_evidence,
    )

    derived = bundle / "derived"
    derived.mkdir(exist_ok=True)
    (derived / "parsed.json").write_text(json.dumps(parsed, indent=2) + "\n")
    (derived / "doc_after.md").write_text(new_doc)
    (derived / "learned_skills_after.json").write_text(
        json.dumps(new_overlay.to_dict(), indent=2) + "\n"
    )
    (derived / "learned_skills_after.md").write_text(format_block(new_overlay))

    report = {
        "run_dir": str(run_dir),
        "seed": args.seed,
        "verdict": _verdict(record),
        "model": args.model,
        "effort": args.effort,
        "agent": usage,
        "doc_chars": len(new_doc),
        "doc_clamped": clamped,
        "applied": applied,
        "rejected": new_overlay.rejected,
        "rules_after": [
            {"name": s.name, "rule": s.rule, "evidence_seeds": list(s.evidence_seeds)}
            for s in new_overlay.rules
        ],
        "production": _production_report(run_dir, args.seed),
    }
    (derived / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"[prototype] seed {args.seed} {report['verdict']}: "
        f"{usage['elapsed_s']}s, {usage['num_turns']} turns, "
        f"in={usage['input_tokens']} out={usage['output_tokens']} "
        f"cost=${usage['cost_usd']}"
    )
    print(f"  doc {len(new_doc)} chars{' (clamped)' if clamped else ''}")
    print(f"  applied: {', '.join(applied) or '(none)'}")
    if new_overlay.rejected:
        print(f"  rejected: {len(new_overlay.rejected)} op(s)")
        for item in new_overlay.rejected:
            print(f"    - {item.get('op')} {item.get('name')}: {item.get('reason')}")
    for skill in new_overlay.rules:
        print(f"  - {skill.name}: {skill.rule[:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
