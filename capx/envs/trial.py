"""Single-trial execution for CaP-X environments.

This module handles single trial execution including code generation,
multi-turn decisions, and visual feedback. It contains the core trial
loop extracted from launch.py, covering:

- Initial code generation and oracle code handling
- Code block execution with multi-turn regeneration
- Visual feedback capture and image/video differencing
- Trial artifact saving (code, logs, per-turn videos, combined video)
"""

from __future__ import annotations

import base64
import copy
import gc
import io
import json
import os
import time

# Use TYPE_CHECKING to avoid circular imports for type hints only
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from capx.envs.learned_skills import (
    apply_patch,
    build_editor_messages,
    clamp_doc,
    format_injected_block,
    load_overlay,
    load_run_doc,
    parse_editor_reply,
    seeds_mentioned,
    write_overlay,
    write_run_doc,
)
from capx.envs.tasks.base import CodeExecutionEnvBase
from capx.envs.trace_chain import (
    DEFAULT_MAX_CHARS,
    TraceRecord,
    build_reflection_prompt,
    filter_check_detail,
    format_card_trace,
    format_trace,
    format_window_cards,
    load_best_trace,
    load_previous_trace,
    load_recent_traces,
    parse_card,
    strip_final_check,
    trace_chain_dir,
    trace_enabled,
    trace_uses_card,
    trace_uses_window,
    write_injected_block,
    write_trace,
)
from capx.llm.client import (
    ModelQueryArgs,
    is_vlm_model,
    reset_token_usage,
    token_usage,
)
from capx.llm.client import (
    query_model as _query_model,
)
from capx.llm.client import (
    query_model_ensemble as _query_model_ensemble,
)
from capx.llm.client import (
    query_single_model_ensemble as _query_single_model_ensemble,
)
from capx.utils.launch_utils import (
    TrialSummary,
    _build_multi_turn_decision_prompt,
    _build_multi_turn_decision_prompt_legacy,
    _extract_code,
    _get_visual_feedback,
    _parse_multi_turn_decision,
    _save_trial_artifacts,
)
from capx.utils.video_utils import _encode_video_base64, _write_video

if TYPE_CHECKING:
    from capx.envs.launch import LaunchArgs


MULTITURN_LIMIT = 10  # default, overridden by --multiturn-limit

# Wall-clock execution budget armed after env.reset() (see _run_single_trial).
# This REPLACES the runner's configured trial timeout, so a SIGALRM raised
# while executed code runs (e.g. mid HTTP request) is this arm firing.
# 2026-09-07: raised 1000 -> 2400 s.  Contact-heavy sim ops occasionally
# grind for minutes each (server _MOTION_TIMEOUT 1500 s / client 1800 s now
# let them finish); a healthy run ~1000 s plus two such grinds no longer
# fits in 1000 s.  The runner's --trial-timeout wall clock still bounds it.
#
# A single default cannot fit every task: bulb_tightening's insertion is 1.2-3
# turns that must be done in ~180 deg segments with a release/unwind/regrasp
# between each (measured 213 s per segment + 493 s per gap), so its episode is
# 1900-4000 s depending on the seed's thread lead.  Such a task sets
# ``exec_alarm_seconds`` in its YAML and gets a longer budget; every config
# that does not set it keeps the value below.
TRIAL_EXEC_ALARM_SECONDS = 2400

# ---------------------------------------------------------------------------
# Shared formatting helpers
# ---------------------------------------------------------------------------

def _annotate_code_blocks(
    code_blocks: list[str],
    code_block_metadata: list[dict[str, Any]],
) -> str:
    """Join code blocks into a single string with ``# Code block N`` headers."""
    annotated = []
    for i, (block, metadata) in enumerate(zip(code_blocks, code_block_metadata, strict=False)):
        annotated.append(f"# Code block {i}\n{block}")
    return "\n\n".join(annotated)


def _build_log_lines(
    final_code: str,
    info_step: dict[str, Any],
    reward: float,
    terminated: bool,
    truncated: bool,
    num_regenerations: int,
    num_finishes: int,
    num_code_blocks: int,
    *,
    prefix: str = "",
    stderr_override: str | None = None,
) -> list[str]:
    """Build the standard log-line list used for both normal and timeout summaries."""
    stderr = stderr_override if stderr_override is not None else info_step.get("stderr", "")
    lines = ["-" * 100]
    if prefix:
        lines.append(prefix)
    lines.extend([
        "Generated program:",
        final_code if final_code else "(no program available)",
        "\n\nEnvironment response:",
        f"  Sandbox failed: {info_step.get('sandbox_rc', 1)}",
        f"  Stdout: {info_step.get('stdout', '')}",
        f"  Stderr: {stderr}",
        f"  Reward: {reward}",
        f"  Task Completed: {info_step.get('task_completed', False)}",
        f"  Terminated: {terminated}, Truncated: {truncated}",
        f"  Num Regenerations: {num_regenerations}",
        f"  Num Finishes: {num_finishes}",
        f"  Num Code Blocks: {num_code_blocks}",
        "-" * 100,
    ])
    return lines


# ---------------------------------------------------------------------------
# Trial video directory helper
# ---------------------------------------------------------------------------

def _trial_video_dir(
    config: dict[str, Any],
    trial: int,
    info_step: dict[str, Any],
    reward: float,
) -> str:
    """Return the trial output directory path used for video saving.

    Must match the directory created by :func:`_save_trial_artifacts` so that
    videos and other artifacts land in the same folder.
    """
    return os.path.join(
        config["output_dir"],
        f"trial_{trial:02d}_taskcompleted_{int(info_step.get('task_completed', False))}",
    )


def _save_trial_video(
    env: CodeExecutionEnvBase,
    config: dict[str, Any],
    trial: int,
    info_step: dict[str, Any],
    reward: float,
    num_code_blocks: int,
    *,
    suffix_extra: str = "",
) -> None:
    """Save recorded video frames from the environment, if available."""
    if not config["record_video"] or not hasattr(env, "get_video_frames"):
        return
    frames = env.get_video_frames(clear=True)
    if not frames or not config["output_dir"]:
        return

    base_dir = _trial_video_dir(config, trial, info_step, reward)
    suffix = f"{reward:.3f}"
    if suffix_extra:
        suffix += f"_{suffix_extra}"

    if isinstance(frames, list):
        _write_video(frames, base_dir, suffix=suffix)
    elif isinstance(frames, dict):
        for key, frame in frames.items():
            _write_video(frame, base_dir, suffix=f"{suffix}_{key}")


def _save_turn_and_combined_videos(
    env: CodeExecutionEnvBase,
    config: dict[str, Any],
    trial: int,
    info_step: dict[str, Any],
    reward: float,
    turn_frame_ranges: list[tuple[int, int]],
) -> None:
    """Save per-turn videos and a combined video of all turns.

    Gets all frames from the environment (clearing the buffer), then writes:
      - ``video_turn_00.mp4``, ``video_turn_01.mp4``, ... for each turn
      - ``video_combined.mp4`` for the full trial
      - If wrist camera is enabled: ``video_turn_00_wrist.mp4``, etc.
    """
    if not config["record_video"] or not config["output_dir"]:
        return
    if not hasattr(env, "get_video_frames"):
        return

    all_frames = env.get_video_frames(clear=True)
    if not all_frames:
        return

    base_dir = _trial_video_dir(config, trial, info_step, reward)

    # all_frames may be a list (Robosuite) or a dict of lists (R1Pro multi-camera).
    # Normalise to a list for slicing; dict case is handled by _write_multi_video.
    if isinstance(all_frames, dict):
        # Multi-camera: write each camera stream as a combined video
        for key, frames in all_frames.items():
            if frames:
                _write_video(frames, base_dir, suffix=f"combined_{key}")
        return

    # Per-turn videos
    for i, (start, end) in enumerate(turn_frame_ranges):
        turn_frames = all_frames[start:end]
        if turn_frames:
            _write_video(turn_frames, base_dir, suffix=f"turn_{i:02d}")

    # Combined video
    _write_video(all_frames, base_dir, suffix="combined")

    # Wrist camera videos
    if config.get("use_wrist_camera") and hasattr(env, "get_wrist_video_frames"):
        wrist_frames = env.get_wrist_video_frames(clear=True)
        if wrist_frames:
            for i, (start, end) in enumerate(turn_frame_ranges):
                wrist_turn = wrist_frames[start:end]
                if wrist_turn:
                    _write_video(wrist_turn, base_dir, suffix=f"turn_{i:02d}_wrist")
            _write_video(wrist_frames, base_dir, suffix="combined_wrist")


# ---------------------------------------------------------------------------
# Visual feedback and image differencing
# ---------------------------------------------------------------------------

def _capture_initial_visual_feedback(
    env: CodeExecutionEnvBase,
    obs: dict[str, Any],
    config: dict[str, Any],
    args: LaunchArgs,
    visual_differencing_args: ModelQueryArgs,
) -> tuple[list, list[str], str]:
    """Capture the initial environment image and optionally describe it.

    Returns:
        (visual_feedback_imgs, visual_feedback_base64_history, task_description)
    """
    visual_feedback_imgs: list = []
    visual_feedback_base64_history: list[str] = []
    task_description = ""

    use_wrist = config.get("use_wrist_camera", False)

    needs_visual = (
        (config["use_visual_feedback"] and is_vlm_model(args.model))
        or (config["use_img_differencing"] and is_vlm_model(visual_differencing_args.model))
        or config.get("use_video_differencing", False)
    )
    if not (needs_visual and hasattr(env, "render")):
        return visual_feedback_imgs, visual_feedback_base64_history, task_description

    initial_base64, initial_img = _get_visual_feedback(env)
    visual_feedback_imgs.append(initial_img)
    visual_feedback_base64_history.append(initial_base64)
    task_description = copy.deepcopy(obs["full_prompt"][-1]["content"][0]["text"])

    # Also capture wrist camera image for multiview initial description
    initial_wrist_base64 = None
    if use_wrist and hasattr(env, "render_wrist"):
        wrist_img = env.render_wrist()
        if wrist_img is not None:
            pil_wrist = Image.fromarray(wrist_img)
            buf = io.BytesIO()
            pil_wrist.save(buf, format="png")
            initial_wrist_base64 = (
                f"data:image/png;base64,"
                f"{base64.b64encode(buf.getvalue()).decode('utf-8')}"
            )
            visual_feedback_imgs.append(pil_wrist)

    # Append image to the prompt for VLM visual feedback
    if config["use_visual_feedback"]:
        obs["full_prompt"][-1]["content"][0]["text"] += (
            "\n\nIncluded below is an image of the initial state of the environment."
        )
        obs["full_prompt"][-1]["content"].append(
            {"type": "image_url", "image_url": {"url": initial_base64}}
        )
        if initial_wrist_base64 is not None:
            obs["full_prompt"][-1]["content"].append(
                {
                    "type": "text",
                    "text": "Included below is an image from the robot's wrist camera.",
                }
            )
            obs["full_prompt"][-1]["content"].append(
                {"type": "image_url", "image_url": {"url": initial_wrist_base64}}
            )

    # Image differencing: ask a VLM to describe the initial scene
    if config["use_img_differencing"] or config.get("use_video_differencing", False):
        description = _describe_initial_scene(
            visual_differencing_args, task_description, initial_base64,
            wrist_image_base64=initial_wrist_base64,
        )
        feedback = f"The initial state of the environment is described as follows:\n{description}"
        obs["full_prompt"][-1]["content"][0]["text"] += f"\n\n{feedback}"
        print(f"[VDM] Initial scene: {description}")

    return visual_feedback_imgs, visual_feedback_base64_history, task_description


def _describe_initial_scene(
    visual_differencing_args: ModelQueryArgs,
    task_description: str,
    image_base64: str,
    wrist_image_base64: str | None = None,
) -> str:
    """Query a VLM to describe the initial environment state."""
    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": task_description},
        {
            "type": "text",
            "text": (
                "Describe the initial state of the environment with the goal of the "
                "task in mind. You should try to provide objective information and no "
                "assumptions. Do *NOT* write any code."
            ),
        },
        {"type": "text", "text": "Main camera view:"},
        {"type": "image_url", "image_url": {"url": image_base64}},
    ]
    if wrist_image_base64 is not None:
        user_content.extend([
            {"type": "text", "text": "Wrist camera view:"},
            {"type": "image_url", "image_url": {"url": wrist_image_base64}},
        ])

    prompt = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that describes the initial state of the "
                "environment with the goal of the task in mind. You should try to provide "
                "objective information and no assumptions. Do *NOT* write any code."
            ),
        },
        {"role": "user", "content": user_content},
    ]
    return _query_model(visual_differencing_args, prompt)["content"]


def _get_visual_differencing_feedback(
    visual_differencing_args: ModelQueryArgs,
    task_description: str,
    visual_feedback_base64_history: list[str],
    wrist_base64_history: list[str] | None = None,
) -> str | None:
    """Query a VLM to describe what changed between the two most recent frames.

    Args:
        wrist_base64_history: Optional history of wrist camera images.  When provided
            and has >=2 entries, the before/after wrist images are included in the prompt.
    """
    if len(visual_feedback_base64_history) < 2:
        return None

    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": task_description},
        {
            "type": "text",
            "text": (
                "Describe the difference between the current state of the "
                "environment and the previous state of the environment with the "
                "goal of the task in mind and whether the task has been completed. "
                "You should try to provide objective information and no assumptions. "
                "Do *NOT* write any code.."
            ),
        },
        {"type": "text", "text": "Previous state (main camera):"},
        {"type": "image_url", "image_url": {"url": visual_feedback_base64_history[-2]}},
        {"type": "text", "text": "Current state (main camera):"},
        {"type": "image_url", "image_url": {"url": visual_feedback_base64_history[-1]}},
    ]

    if wrist_base64_history and len(wrist_base64_history) >= 2:
        user_content.extend([
            {"type": "text", "text": "Previous state (wrist camera):"},
            {"type": "image_url", "image_url": {"url": wrist_base64_history[-2]}},
            {"type": "text", "text": "Current state (wrist camera):"},
            {"type": "image_url", "image_url": {"url": wrist_base64_history[-1]}},
        ])

    prompt = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that describes the difference between the "
                "current state of the environment and the previous state of the environment "
                "with the goal of the task in mind and whether the task has been completed. "
                "You should try to provide objective information and no assumptions. "
                "Do *NOT* write any code."
            ),
        },
        {"role": "user", "content": user_content},
    ]
    return _query_model(visual_differencing_args, prompt)["content"]


# ---------------------------------------------------------------------------
# Video differencing
# ---------------------------------------------------------------------------

def _get_video_differencing_feedback(
    visual_differencing_args: ModelQueryArgs,
    task_description: str,
    turn_frames: list[np.ndarray],
    wrist_turn_frames: list[np.ndarray] | None = None,
) -> str | None:
    """Query a VLM with a video of the turn execution to describe what happened.

    Args:
        visual_differencing_args: Model query args for the VDM model.
        task_description: The task goal.
        turn_frames: RGB frames from the main camera for this turn.
        wrist_turn_frames: RGB frames from the wrist camera for this turn (optional).

    Returns:
        Text description of the execution, or None if no frames.
    """
    if not turn_frames:
        return None

    video_base64 = _encode_video_base64(turn_frames)

    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": task_description},
        {
            "type": "text",
            "text": (
                "The following video shows the robot executing code in the "
                "environment from the main camera view. Describe what happened "
                "during execution, including what actions the robot took, how "
                "the objects in the scene changed, and whether the task appears "
                "to have been completed. Provide objective information and no "
                "assumptions. Do *NOT* write any code."
            ),
        },
        {"type": "text", "text": "Main camera video:"},
        {"type": "image_url", "image_url": {"url": video_base64}},
    ]

    if wrist_turn_frames:
        wrist_video_base64 = _encode_video_base64(wrist_turn_frames)
        user_content.extend([
            {
                "type": "text",
                "text": (
                    "The following video shows the same execution from the "
                    "robot's wrist-mounted camera (eye-in-hand view), providing "
                    "a close-up perspective of the gripper and objects being "
                    "manipulated."
                ),
            },
            {"type": "text", "text": "Wrist camera video:"},
            {"type": "image_url", "image_url": {"url": wrist_video_base64}},
        ])

    prompt = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that analyzes robot execution "
                "videos. You describe what happened during the robot's code "
                "execution, what actions were taken, how the environment "
                "changed, and whether the task appears to have been completed. "
                "Provide objective information and no assumptions. "
                "Do *NOT* write any code."
            ),
        },
        {"role": "user", "content": user_content},
    ]
    return _query_model(visual_differencing_args, prompt)["content"]


# ---------------------------------------------------------------------------
# Initial code generation
# ---------------------------------------------------------------------------

def _query_initial_code(
    args: LaunchArgs,
    config: dict[str, Any],
    obs: dict[str, Any],
) -> tuple[str, str | None, dict | None]:
    """Query the model for the initial code generation.

    Returns:
        (raw_code, reasoning, ensemble_data)
    """
    # Save the initial prompt
    with open(os.path.join(config["output_dir"], "initial_prompt.txt"), "w") as f:
        f.write(str(obs["full_prompt"]))

    ensemble_data = None
    if config["use_parallel_ensemble"]:
        if config.get("use_multimodel", False):
            print("RUNNING MULTIMODEL ENSEMBLE QUERY")
            out = _query_model_ensemble(args, obs["full_prompt"], is_multiturn=False)
        else:
            print("RUNNING SINGLE MODEL ENSEMBLE QUERY")
            out = _query_single_model_ensemble(args, obs["full_prompt"], args.model, is_multiturn=False)
        ensemble_data = {
            "ensemble_candidates_txt": out["ensemble_candidates_txt"],
            "ensemble_synthesis_txt": out["ensemble_synthesis_txt"],
        }
    else:
        out = _query_model(args, obs["full_prompt"])

    return out["content"], out["reasoning"], ensemble_data


# ---------------------------------------------------------------------------
# Multi-turn decision handling
# ---------------------------------------------------------------------------

def _handle_multi_turn_step(
    env: CodeExecutionEnvBase,
    obs: dict[str, Any],
    args: LaunchArgs,
    config: dict[str, Any],
    visual_differencing_args: ModelQueryArgs,
    multi_turn_prompt: str,
    code_blocks: list[str],
    code_block_idx: int,
    info_step: dict[str, Any],
    task_description: str,
    visual_feedback_imgs: list,
    visual_feedback_base64_history: list[str],
    stderr_history: list[str],
    turn_frames: list[np.ndarray] | None = None,
    wrist_turn_frames: list[np.ndarray] | None = None,
    wrist_base64_history: list[str] | None = None,
) -> tuple[str, str | None, str | None, dict | None, list | None]:
    """Execute one multi-turn decision step.

    Captures visual feedback, builds the decision prompt, queries the model,
    and returns the parsed decision.

    Args:
        turn_frames: Frames from the main camera for this turn (for video differencing).
        wrist_turn_frames: Frames from the wrist camera for this turn (for video differencing).
        wrist_base64_history: History of wrist camera base64 images for image-based
            differencing with multiview.

    Returns:
        (decision, new_code, reasoning, multiturn_ensemble_entry)
        where decision is "regenerate", "finish", or "continue".
    """
    use_wrist = config.get("use_wrist_camera", False)

    executed_code = "\n".join(code_blocks[:code_block_idx])
    complete_multi_turn_prompt = multi_turn_prompt.format(
        executed_code=executed_code,
        console_stdout=info_step["stdout"],
        console_stderr=info_step["stderr"],
    )

    if info_step["stderr"] != "":
        stderr_history.append(info_step["stderr"])

    # Capture visual feedback if applicable
    visual_feedback_base64 = None
    needs_visual = (
        (config["use_visual_feedback"] and is_vlm_model(args.model))
        or (config["use_img_differencing"] and is_vlm_model(visual_differencing_args.model))
    )
    if needs_visual and hasattr(env, "render"):
        vf_base64, vf_img = _get_visual_feedback(env)
        visual_feedback_imgs.append(vf_img)
        visual_feedback_base64_history.append(vf_base64)

        # Also capture wrist camera snapshot for image-based multiview
        if use_wrist and hasattr(env, "render_wrist") and wrist_base64_history is not None:
            wrist_result = _get_visual_feedback(env, use_wrist_camera=True)
            if wrist_result[0] is not None and isinstance(wrist_result[0], list) and len(wrist_result[0]) > 1:
                wrist_base64_history.append(wrist_result[0][1])  # index 1 = wrist image

    # Determine differencing feedback
    differencing_feedback = None
    is_video_feedback = False

    if config.get("use_video_differencing") and turn_frames:
        # Video-based differencing: pass video of this turn to VDM
        differencing_feedback = _get_video_differencing_feedback(
            visual_differencing_args, task_description, turn_frames, wrist_turn_frames,
        )
        is_video_feedback = True
        if differencing_feedback:
            print(f"[VDM Video] Feedback: {differencing_feedback}")
    elif config["use_img_differencing"] and len(visual_feedback_base64_history) >= 2:
        # Image-based differencing: pass before/after images to VDM
        differencing_feedback = _get_visual_differencing_feedback(
            visual_differencing_args, task_description, visual_feedback_base64_history,
            wrist_base64_history=wrist_base64_history,
        )
        if differencing_feedback:
            print(f"[VDM] Feedback: {differencing_feedback}")

    # Only pass visual feedback to prompt if visual_feedback is enabled
    if not config["use_visual_feedback"]:
        visual_feedback_base64 = None
    elif needs_visual and hasattr(env, "render"):
        visual_feedback_base64 = visual_feedback_base64_history[-1] if visual_feedback_base64_history else None

    # Build decision prompt
    if args.use_legacy_multi_turn_decision_prompt:
        print("Using legacy multi-turn decision prompt")
        decision_prompt = _build_multi_turn_decision_prompt_legacy(
            obs, complete_multi_turn_prompt, visual_feedback_base64, differencing_feedback,
            is_video_feedback=is_video_feedback,
        )
    else:
        decision_prompt = _build_multi_turn_decision_prompt(
            obs, complete_multi_turn_prompt, visual_feedback_base64, differencing_feedback,
            is_video_feedback=is_video_feedback,
        )

    # Query model
    multiturn_ensemble_entry = None
    if config["use_parallel_ensemble"]:
        if config.get("use_multimodel", False):
            print("RUNNING MULTITURN MULTIMODEL ENSEMBLE QUERY")
            content = _query_model_ensemble(args, decision_prompt, is_multiturn=True)
        else:
            print("RUNNING MULTITURN SINGLE MODEL ENSEMBLE QUERY")
            content = _query_single_model_ensemble(args, decision_prompt, args.model, is_multiturn=True)
        multiturn_ensemble_entry = {
            "ensemble_candidates_txt": content.get("ensemble_candidates_txt", ""),
            "ensemble_synthesis_txt": content.get("ensemble_synthesis_txt", ""),
        }
    else:
        content = _query_model(args, decision_prompt)

    reasoning = content["reasoning"]
    decision, new_code = _parse_multi_turn_decision(content["content"])

    return decision, new_code, reasoning, multiturn_ensemble_entry, decision_prompt


# ---------------------------------------------------------------------------
# Cross-seed trace chain
# ---------------------------------------------------------------------------

def _join_turn_outputs(
    turns: list[dict[str, Any]],
    key: str,
) -> str:
    """Join one output stream over the blocks that produced any text."""
    parts = [
        (turn.get("block_idx", idx), turn.get(key, ""))
        for idx, turn in enumerate(turns)
    ]
    parts = [(idx, text) for idx, text in parts if text]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0][1]
    return "\n".join(f"[block {idx}]\n{text}" for idx, text in parts)


def _build_trace_record(
    *,
    trial: int,
    final_code: str,
    final_check: str | None,
    turn_records: list[dict[str, Any]],
    info_step: dict[str, Any],
    reward: float,
    task_completed: bool | None,
    num_regenerations: int,
    num_finishes: int,
    num_code_blocks: int,
    elapsed_s: float,
    injected_from_seed: int | None,
    injected_best_seed: int | None,
    injected_window_seeds: list[int] | None,
    meta: dict[str, Any],
    complete: bool,
    timed_out: bool,
    usage: dict[str, int] | None,
) -> TraceRecord:
    """Turn the trial's current state into the record the next seed reads."""
    usage = usage or {}
    return TraceRecord(
        seed=trial,
        complete=complete,
        timed_out=timed_out,
        sandbox_rc=int(info_step.get("sandbox_rc", 1)),
        reward=float(reward),
        # Keep the record JSON-friendly and truthiness unambiguous: some envs
        # answer with numpy bools or 1/0 rather than a Python bool.
        task_completed=None if task_completed is None else bool(task_completed),
        code=strip_final_check(final_code, final_check),
        stdout=_join_turn_outputs(turn_records, "stdout"),
        stderr=_join_turn_outputs(turn_records, "stderr"),
        check_detail=filter_check_detail(info_step.get("failure_detail")),
        num_code_blocks=num_code_blocks,
        num_regenerations=num_regenerations,
        num_finishes=num_finishes,
        elapsed_s=elapsed_s,
        injected_from_seed=injected_from_seed,
        injected_best_seed=injected_best_seed,
        injected_window_seeds=injected_window_seeds,
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
        reasoning_tokens=int(usage.get("reasoning_tokens", 0)),
        cached_tokens=int(usage.get("cached_tokens", 0)),
        token_calls=int(usage.get("calls", 0)),
        meta=meta,
    )


def _write_trace_record(
    trace_ctx: dict[str, Any],
    *,
    trial: int,
    final_code: str,
    final_check: str | None,
    info_step: dict[str, Any],
    reward: float,
    task_completed: bool | None,
    num_regenerations: int,
    num_finishes: int,
    num_code_blocks: int,
    complete: bool,
    timed_out: bool,
    usage: dict[str, int] | None = None,
) -> TraceRecord:
    """Build and write one record, partial or final."""
    record = _build_trace_record(
        trial=trial,
        final_code=final_code,
        final_check=final_check,
        turn_records=trace_ctx.get("turn_records", []),
        info_step=info_step,
        reward=reward,
        task_completed=task_completed,
        num_regenerations=num_regenerations,
        num_finishes=num_finishes,
        num_code_blocks=num_code_blocks,
        elapsed_s=time.time() - trace_ctx["start_time"],
        injected_from_seed=trace_ctx.get("injected_from_seed"),
        injected_best_seed=trace_ctx.get("injected_best_seed"),
        injected_window_seeds=trace_ctx.get("injected_window_seeds"),
        meta=trace_ctx.get("meta", {}),
        complete=complete,
        timed_out=timed_out,
        usage=usage,
    )
    write_trace(trace_ctx["dir"], record)
    return record


def _inject_previous_trace(
    obs: dict[str, Any],
    config: dict[str, Any],
    trial: int,
) -> tuple[TraceRecord | None, TraceRecord | None, list[int]]:
    """Append the chain's evidence to the initial prompt.

    Called after the initial visual description, so the VDM never sees the
    trace: it is asked what the current scene looks like, and the previous
    episode is not part of that scene.

    Returns ``(previous, best, window_seeds)``.  ``best`` is None unless the
    mode keeps a success slot; ``window_seeds`` is empty unless the mode keeps
    a window.  The caller records all of it on the new trace so an analysis can
    tell which slots a seed actually received.
    """
    chain_dir = trace_chain_dir(config)
    previous = load_previous_trace(chain_dir, trial)
    if previous is None:
        print(f"[trace] seed {trial}: no earlier record, cold start")
        return None, None, []

    mode = config.get("trace_mode", "last")
    max_chars = int(config.get("trace_max_chars") or DEFAULT_MAX_CHARS)
    window_seeds: list[int] = []
    if trace_uses_window(mode):
        window = load_recent_traces(
            chain_dir,
            trial,
            int(config.get("trace_window") or 3),
        )
        best = load_best_trace(chain_dir, trial)
        block = format_window_cards(window, best, max_chars=max_chars)
        window_seeds = [record.seed for record in window]
    else:
        best = None
        if trace_uses_card(mode):
            block = format_card_trace(previous, max_chars=max_chars)
        else:
            block = format_trace(previous, max_chars=max_chars)

    content = obs["full_prompt"][-1]["content"]
    if isinstance(content, str):
        obs["full_prompt"][-1]["content"] = [{"type": "text", "text": content}]
        content = obs["full_prompt"][-1]["content"]
    content.append({"type": "text", "text": block})
    write_injected_block(chain_dir, trial, block)

    if window_seeds:
        slots = f"window {window_seeds}"
        if best is not None and best.seed not in window_seeds:
            slots += f" + best seed {best.seed}"
    else:
        slots = f"seed {previous.seed}"
        if best is not None and best.seed != previous.seed:
            slots += f" + best seed {best.seed}"
    print(
        f"[trace] seed {trial}: injected {slots} ({len(block)} chars, "
        f"mode={mode})"
    )
    return previous, best, window_seeds


def _write_reflection_card(
    trace_ctx: dict[str, Any],
    record: TraceRecord,
    args: LaunchArgs,
) -> None:
    """Ask the model for the experience card of a finished attempt.

    Runs after the record is written: a failed reflection call costs the card,
    not the attempt.  The next seed falls back to this seed's raw trace when
    ``card`` is empty, so a card-mode arm degrades to a last-mode seed for that
    step rather than going blind.

    The card call is billed separately from the trial.  Its tokens are stored
    under ``meta["reflection"]`` because the trial summary has already been
    built from the trial's own usage.
    """
    # The attempt is over and its record is on disk.  The exec alarm must not
    # turn a slow reflection into a "timed out" verdict for this seed.
    import signal

    signal.alarm(0)

    card_args = ModelQueryArgs(
        model=args.model,
        server_url=args.server_url,
        api_key=getattr(args, "api_key", None),
        temperature=0.0,
        max_tokens=8192,
        reasoning_effort="low",
        debug=getattr(args, "debug", False),
    )
    before = token_usage()
    try:
        reply = _query_model(card_args, build_reflection_prompt(record))
    except Exception as exc:  # a card is optional evidence, never a trial
        print(f"[trace] seed {record.seed}: reflection failed: {exc}")
        return
    text = reply.get("content") if isinstance(reply, dict) else reply
    card = parse_card(str(text or ""))
    if not card:
        print(f"[trace] seed {record.seed}: reflection returned an empty card")
        return
    after = token_usage()
    record.card = card
    record.meta.setdefault("reflection", {}).update(
        {
            "input_tokens": after["input_tokens"] - before["input_tokens"],
            "output_tokens": after["output_tokens"] - before["output_tokens"],
            "reasoning_tokens": (
                after["reasoning_tokens"] - before["reasoning_tokens"]
            ),
            "cached_tokens": after["cached_tokens"] - before["cached_tokens"],
            "calls": after["calls"] - before["calls"],
        }
    )
    write_trace(trace_ctx["dir"], record)
    print(
        f"[trace] seed {record.seed}: wrote experience card "
        f"({len(card)} chars)"
    )


def _env_task_name(env: CodeExecutionEnvBase) -> str:
    """The simulator's task name, or "" when the env does not expose one."""
    fn = getattr(env, "_task_name", None)
    try:
        return fn() if callable(fn) else ""
    except Exception:
        return ""


def _env_base_skills(env: CodeExecutionEnvBase) -> str:
    """The curated skill block this task's prompt already carries."""
    fn = getattr(env, "_tactile_skill_block", None)
    try:
        return fn() if callable(fn) else ""
    except Exception:
        return ""


def _initial_prompt_text(obs: dict[str, Any]) -> str:
    """The text parts of the prompt this seed was given, images excluded.

    Captured after the initial visual description is appended (so the VDM's
    scene reading is included) and before the learned-skill block is injected
    (so the editor does not see its own previous rules twice).
    """
    parts: list[str] = []
    for message in obs.get("full_prompt") or []:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part.get("text") or "")
    return "\n\n".join(part for part in parts if part.strip())


def _inject_learned_skills(
    obs: dict[str, Any],
    config: dict[str, Any],
    trial: int,
    base_skills: str = "",
) -> dict[str, Any] | None:
    """Append this run's learned rules to the seed's curated skill block.

    The rules go immediately after the curated TACTILE SKILLS block and in the
    same ``- name: rule`` form, with no heading of their own: to the agent they
    are skills, and their provenance stays in the run document on disk.  When
    the task delivers no curated block, they fall back to a trailing text part.

    Returns what the seed received, for the record's meta; None when the
    switch is off or nothing has been learned yet.  Called before the trace
    block on purpose: the distilled rules are read first, the raw evidence
    they were drawn from after them.

    ``learned_skills_inject: false`` still returns the version that *would*
    have been injected, so the placebo arm can be audited like the real one.
    """
    if not config.get("learned_skills"):
        return None
    overlay = load_overlay(config, trial)
    if not overlay.rules:
        return None
    injected = bool(config.get("learned_skills_inject", True))
    info = {
        "seed": overlay.seed,
        "revision": overlay.revision,
        "rules": [skill.name for skill in overlay.rules],
        "injected": injected,
    }
    if not injected:
        print(
            f"[trace] seed {trial}: learned skills v{overlay.revision} "
            f"withheld (placebo)"
        )
        return info
    block = format_injected_block(overlay)
    content = obs["full_prompt"][-1]["content"]
    if isinstance(content, str):
        obs["full_prompt"][-1]["content"] = [{"type": "text", "text": content}]
        content = obs["full_prompt"][-1]["content"]
    first = content[0] if content else None
    spliced = False
    if (
        isinstance(first, dict)
        and first.get("type") == "text"
        and isinstance(first.get("text"), str)
        and base_skills.strip()
        and base_skills in first["text"]
    ):
        first["text"] = first["text"].replace(
            base_skills, base_skills + "\n" + block, 1
        )
        spliced = True
    if not spliced:
        content.append({"type": "text", "text": block})
    print(
        f"[trace] seed {trial}: injected {len(overlay.rules)} learned "
        f"skill(s) v{overlay.revision} ({len(block)} chars)"
    )
    return info


def _write_learned_skills(
    trace_ctx: dict[str, Any],
    record: TraceRecord,
    args: LaunchArgs,
    config: dict[str, Any],
) -> None:
    """Ask the editor to update the run document and the skill list.

    Two modes, selected by ``learned_skills_editor``:

    * ``call`` (default): one model call that reads the previous run document
      and this attempt's raw log and returns
      ``{"doc": ..., "operations": [...]}``.  History lives only in the
      document.
    * ``agent``: a read-only Claude Code session over a bundle of the same
      document plus the raw files of this attempt and every earlier one.  It
      returns the same payload through a JSON schema.

    The code writes the document first, then applies the skill patch through
    the same gates in both modes.  A failed editor costs only this seed's
    version; the next seed reads the latest earlier document and overlay.
    """
    # The attempt is over; a slow editor must not be turned into a timeout.
    import signal

    signal.alarm(0)

    chain_dir = trace_ctx["dir"]
    overlay = load_overlay(config, record.seed)
    run_doc = load_run_doc(config, record.seed)

    task = trace_ctx.get("task_name") or ""
    base_skills = trace_ctx.get("base_skills") or ""

    max_skills = int(config.get("learned_skills_max") or 6)
    min_evidence = int(config.get("learned_skills_evidence") or 2)
    doc_max_chars = int(config.get("learned_skills_doc_max_chars") or 12000)
    log_max_chars = int(config.get("learned_skills_log_max_chars") or 120000)
    include_code = bool(config.get("learned_skills_include_code", True))
    include_prompt = bool(config.get("learned_skills_include_prompt", True))
    code_max_chars = int(config.get("learned_skills_code_max_chars") or 20000)
    task_prompt = trace_ctx.get("task_prompt") or ""
    editor_mode = str(config.get("learned_skills_editor") or "call").lower()
    editor_usage: dict[str, Any] = {}
    trace_ctx["meta"]["editor_mode"] = editor_mode
    trace_ctx["meta"]["editor_task_prompt_chars"] = (
        len(task_prompt) if include_prompt else 0
    )
    if editor_mode == "agent":
        # A tool-using session over a self-contained bundle: it reads the
        # attempt and any earlier seed it needs, then returns the same
        # document/patch payload the single call returns.
        from pathlib import Path

        from capx.envs.editor_agent import run_seed_editor

        try:
            parsed, agent_meta = run_seed_editor(
                config=config,
                run_dir=Path(chain_dir).parent,
                record=record,
                overlay=overlay,
                run_doc=run_doc,
                task_prompt=task_prompt if include_prompt else "",
                task=task or config.get("task_name") or "unknown",
                max_skills=max_skills,
                min_evidence=min_evidence,
                doc_max_chars=doc_max_chars,
            )
        except Exception as exc:  # a version is optional evidence, never a trial
            parsed, agent_meta = None, {
                "ok": False,
                "error": f"editor crashed: {exc}",
            }
        editor_usage = agent_meta
        trace_ctx["meta"]["editor_agent"] = agent_meta
        bundle = Path(agent_meta.get("bundle") or "")
        if agent_meta.get("bundle") and bundle.is_dir():
            trace_ctx["meta"]["editor_prompt_chars"] = len(
                (bundle / "system_prompt.txt").read_text()
            ) + len((bundle / "brief.md").read_text())
            trace_ctx["meta"]["editor_bundle_bytes"] = sum(
                item.stat().st_size for item in bundle.rglob("*") if item.is_file()
            )
        if parsed is None:
            print(
                f"[trace] seed {record.seed}: learned-skills agent editor "
                f"failed: {agent_meta.get('error', 'no usable reply')}"
            )
            record.meta["learned_skills_edit"] = {
                "version": record.seed,
                "mode": editor_mode,
                "applied": [],
                "error": agent_meta,
            }
            write_trace(chain_dir, record)
            return
    else:
        editor_args = ModelQueryArgs(
            model=config.get("learned_skills_model")
            or getattr(args, "model", None),
            server_url=args.server_url,
            api_key=getattr(args, "api_key", None),
            temperature=0.0,
            # Reasoning tokens count against this budget, and the editor writes
            # an 11-12k-character document in the same call: 8192 was enough
            # at reasoning_effort="low" (0-59 reasoning tokens) and is not at
            # "medium", where a truncated reply would drop the whole version.
            max_tokens=16384,
            reasoning_effort="medium",
            debug=getattr(args, "debug", False),
        )
        messages = build_editor_messages(
            task=task or config.get("task_name") or "unknown",
            overlay=overlay,
            base_skills=base_skills,
            run_doc=run_doc,
            record=record,
            max_skills=max_skills,
            min_evidence=min_evidence,
            doc_max_chars=doc_max_chars,
            log_max_chars=log_max_chars,
            task_prompt=task_prompt if include_prompt else "",
            include_code=include_code,
            code_max_chars=code_max_chars,
        )
        before = token_usage()
        # Audit sizes, not the text: the prompt is large and the record only
        # needs to show that the task prompt and program actually reached the
        # editor.
        trace_ctx["meta"]["editor_prompt_chars"] = sum(
            len(part.get("text") or "")
            for message in messages
            for part in (message.get("content") or [])
            if isinstance(part, dict)
        )
        try:
            reply = _query_model(editor_args, messages)
        except Exception as exc:  # optional evidence, never a trial
            print(f"[trace] seed {record.seed}: learned-skills editor failed: {exc}")
            return
        text = reply.get("content") if isinstance(reply, dict) else reply
        parsed = parse_editor_reply(str(text or ""))
        if parsed is None:
            print(
                f"[trace] seed {record.seed}: learned-skills editor "
                "returned no usable document/patch"
            )
            return
        after = token_usage()
        editor_usage = {
            "input_tokens": after["input_tokens"] - before["input_tokens"],
            "output_tokens": after["output_tokens"] - before["output_tokens"],
            "reasoning_tokens": (
                after["reasoning_tokens"] - before["reasoning_tokens"]
            ),
            "cached_tokens": after["cached_tokens"] - before["cached_tokens"],
            "calls": after["calls"] - before["calls"],
        }

    new_doc, clamped = clamp_doc(parsed["doc"], doc_max_chars)
    # Only seeds this editor has actually seen can support a rule: the ones
    # the previous document cites, plus the attempt in front of it.
    available = seeds_mentioned(run_doc) | {record.seed}
    new_overlay, applied = apply_patch(
        overlay=overlay,
        patch=parsed,
        available_seeds=available,
        seed=record.seed,
        max_skills=max_skills,
        min_evidence=min_evidence,
    )
    new_overlay.editor = editor_usage
    new_overlay.doc_chars = len(new_doc)
    new_overlay.doc_clamped = clamped

    write_run_doc(config, record.seed, new_doc)
    write_overlay(config, new_overlay)
    record.meta["run_doc"] = {
        "version": record.seed,
        "chars": len(new_doc),
        "clamped": clamped,
    }
    record.meta["learned_skills_edit"] = {
        "version": new_overlay.seed,
        "revision": new_overlay.revision,
        "mode": editor_mode,
        "applied": applied,
        "rejected": new_overlay.rejected,
        "editor": new_overlay.editor,
        "rules": [skill.name for skill in new_overlay.rules],
    }
    write_trace(chain_dir, record)
    print(
        f"[trace] seed {record.seed}: run doc {len(new_doc)} chars"
        f"{' (clamped)' if clamped else ''}; learned skills "
        f"v{new_overlay.revision} ({len(new_overlay.rules)} rules; "
        f"applied {applied or 'none'})"
    )


def _write_timeout_trace(
    partial: dict[str, Any],
    trial: int,
    config: dict[str, Any],
    exc: BaseException,
) -> None:
    """Finalize the seed's record when the wall-clock alarm ends the trial.

    The per-block write already left a partial record; this replaces it with
    one that says the attempt timed out, so the next seed sees the failure
    rather than a silently missing step in the chain.
    """
    trace_ctx = partial.get("trace_ctx")
    if not trace_ctx:
        return

    info_step = dict(
        partial.get("info_step")
        or {"sandbox_rc": 1, "stdout": "", "stderr": ""}
    )
    if not info_step.get("stderr"):
        info_step["stderr"] = str(exc)

    code_blocks = partial.get("code_blocks", [])
    record = _write_trace_record(
        trace_ctx,
        trial=trial,
        final_code=_annotate_code_blocks(
            code_blocks, partial.get("code_block_metadata", [])
        ),
        final_check=partial.get("final_check"),
        info_step=info_step,
        reward=partial.get("reward", 0.0),
        task_completed=info_step.get("task_completed"),
        num_regenerations=partial.get("num_regenerations", 0),
        num_finishes=partial.get("num_finishes", 0),
        num_code_blocks=partial.get("num_code_blocks", len(code_blocks)),
        complete=True,
        timed_out=True,
        usage=token_usage(),
    )
    print(f"[trace] seed {trial}: wrote timeout record ({len(record.code)} code chars)")

    # A timed-out attempt is evidence too: it is exactly the seed the next one
    # should learn "this approach ran out of clock" from.
    if config.get("learned_skills"):
        editor_args = trace_ctx.get("args")
        if editor_args is not None:
            try:
                _write_learned_skills(trace_ctx, record, editor_args, config)
            except Exception as editor_exc:
                print(
                    f"[trace] seed {trial}: learned-skills update failed: "
                    f"{editor_exc}"
                )


# ---------------------------------------------------------------------------
# Core single-trial execution
# ---------------------------------------------------------------------------

def _run_single_trial(
    env: CodeExecutionEnvBase,
    trial: int,
    args: LaunchArgs,
    config: dict[str, Any],
    multi_turn_prompt: str | None,
    partial_artifacts: dict[str, Any] | None = None,
) -> TrialSummary:
    """Execute a single trial end-to-end.

    Steps:
        1. Reset the environment.
        2. Capture initial visual feedback (if configured).
        3. Query the model for initial code generation.
        4. Execute code blocks one-by-one, with optional multi-turn regeneration.
        5. Save artifacts (code, logs, per-turn videos, combined video) and return a TrialSummary.
    """
    trial_start_time = time.time()
    # Every model call this trial makes -- policy, VDM, ensemble -- is summed
    # from here.  The summary reports the API's own usage blocks; nothing in
    # that line is estimated from characters.
    reset_token_usage()

    # Every row the tactile trace writes from here on belongs to this trial.
    # The runner executes all trials in one process, so without this the run
    # leaves a single stream that no outcome can be attributed to.
    from capx.integrations.tactile import trace as tactile_trace
    tactile_trace.set_trial(trial)

    use_video_diff = config.get("use_video_differencing", False)
    use_wrist = config.get("use_wrist_camera", False)

    # --- 1. Reset environment ---
    obs, _ = env.reset(options={"trial": trial}, seed=trial)
    # Reset the SIGALRM timer AFTER env.reset() so the timeout only covers
    # actual task execution, not scene loading / cuRobo JIT compilation.
    import signal
    remaining = signal.alarm(0)  # cancel current alarm
    if remaining > 0:
        # A task whose ops are structurally long (see EXEC_ALARM_SECONDS) may
        # raise its own budget from its YAML; everything else keeps the default.
        budget = config.get("exec_alarm_seconds") or TRIAL_EXEC_ALARM_SECONDS
        signal.alarm(budget)  # restart fresh from now
    obs["full_prompt"] = copy.deepcopy(obs["full_prompt"])
    _patch_libero_goal(env, obs)

    if config["record_video"] and hasattr(env, "enable_video_capture"):
        env.enable_video_capture(True, clear=True, wrist_camera=use_wrist)
    elif use_video_diff and hasattr(env, "enable_video_capture"):
        # Video differencing needs frame recording even without record_video
        env.enable_video_capture(True, clear=True, wrist_camera=use_wrist)

    # --- Shared trial state ---
    code_blocks: list[str] = []
    code_block_metadata: list[dict[str, Any]] = []
    all_responses: list[dict[str, Any]] = []
    stderr_history: list[str] = []
    num_regenerations = 0
    num_finishes = 0
    info_step: dict[str, Any] = {"sandbox_rc": -1, "stdout": "", "stderr": ""}
    reward = 0.0
    terminated = truncated = False
    sandbox_rc_override = None
    ensemble_data = None
    multiturn_ensemble_data: list[dict[str, Any]] = []

    # Per-turn frame tracking (for video differencing and per-turn video saving)
    turn_frame_ranges: list[tuple[int, int]] = []

    # One entry per executed block: the record the next seed reads is built
    # from these, and the list is shared with partial_artifacts so a timeout
    # can still write what ran.
    turn_records: list[dict[str, Any]] = []

    # Wrist camera base64 history for image-based multiview differencing
    wrist_base64_history: list[str] | None = [] if use_wrist else None

    visual_differencing_args = ModelQueryArgs(
        model=args.visual_differencing_model,
        server_url=args.visual_differencing_model_server_url,
        api_key=args.visual_differencing_model_api_key,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        debug=args.debug,
    )

    if config["use_img_differencing"] or use_video_diff:
        assert is_vlm_model(visual_differencing_args.model), (
            "Image/video differencing model must be in the list of VLM models"
        )

    # --- 2. Capture initial visual feedback ---
    visual_feedback_imgs, visual_feedback_base64_history, task_description = (
        _capture_initial_visual_feedback(env, obs, config, args, visual_differencing_args)
    )

    # Seed wrist base64 history with initial wrist image
    if use_wrist and wrist_base64_history is not None and hasattr(env, "render_wrist"):
        wrist_img = env.render_wrist()
        if wrist_img is not None:
            pil_wrist = Image.fromarray(wrist_img)
            buf = io.BytesIO()
            pil_wrist.save(buf, format="png")
            wrist_base64_history.append(
                f"data:image/png;base64,"
                f"{base64.b64encode(buf.getvalue()).decode('utf-8')}"
            )

    # --- 2b. Carry the previous seed's trace into this prompt ---
    # After the initial visual description on purpose: the VDM must describe
    # the current scene, not read the previous episode into it.
    trace_ctx: dict[str, Any] | None = None
    learned_skills_on = bool(config.get("learned_skills"))
    if trace_enabled(config.get("trace_mode")) or learned_skills_on:
        trace_ctx = {
            "dir": trace_chain_dir(config),
            "meta": {
                "model": getattr(args, "model", None),
                "config_path": getattr(args, "config_path", None),
                "trace_mode": config.get("trace_mode"),
                "trace_max_chars": config.get("trace_max_chars"),
                "deliver_tactile_skills": config.get("deliver_tactile_skills"),
                "learned_skills": config.get("learned_skills"),
                "learned_skills_inject": config.get("learned_skills_inject"),
                "learned_skills_max": config.get("learned_skills_max"),
                "learned_skills_evidence": config.get("learned_skills_evidence"),
                "learned_skills_include_code": config.get(
                    "learned_skills_include_code"
                ),
                "learned_skills_include_prompt": config.get(
                    "learned_skills_include_prompt"
                ),
            },
            "injected_from_seed": None,
            "injected_best_seed": None,
            "injected_window_seeds": None,
            "turn_records": turn_records,
            "start_time": trial_start_time,
            # Kept for the timeout path, which has no env and no args but
            # still owes the next seed a version of the learned list.
            "args": args if learned_skills_on else None,
            "task_name": _env_task_name(env) if learned_skills_on else "",
            "base_skills": _env_base_skills(env) if learned_skills_on else "",
            "task_prompt": _initial_prompt_text(obs) if learned_skills_on else "",
        }
        # Rules first, then the evidence they were distilled from.
        trace_ctx["meta"]["task_prompt_chars"] = len(trace_ctx["task_prompt"])
        trace_ctx["meta"]["learned_skills_input"] = _inject_learned_skills(
            obs, config, trial, trace_ctx["base_skills"]
        )
        previous = best = None
        window_seeds: list[int] = []
        if trace_enabled(config.get("trace_mode")):
            previous, best, window_seeds = _inject_previous_trace(
                obs, config, trial
            )
        if previous is not None:
            trace_ctx["injected_from_seed"] = previous.seed
        trace_ctx["injected_best_seed"] = best.seed if best is not None else None
        trace_ctx["injected_window_seeds"] = window_seeds or None
        if partial_artifacts is not None:
            # Register the context before the model call: a timeout there has
            # no code to show, but the next seed should still learn that this
            # attempt happened and produced nothing.
            partial_artifacts["trace_ctx"] = trace_ctx
            partial_artifacts["turn_records"] = turn_records

    # --- 3. Initial code generation ---
    if config["use_oracle_code"]:
        raw_code = env.oracle_code
        with open(os.path.join(config["output_dir"], "oracle_code.py"), "w") as f:
            f.write(raw_code)
        reasoning = None
        ensemble_data = None
    else:
        raw_code, reasoning, ensemble_data = _query_initial_code(args, config, obs)

    # Initialize partial artifacts for timeout recovery
    if partial_artifacts is not None:
        partial_artifacts.update({
            "raw_code": raw_code,
            "code_blocks": code_blocks,
            "code_block_metadata": code_block_metadata,
            "all_responses": all_responses,
            "visual_feedback_imgs": visual_feedback_imgs,
            "info_step": info_step,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "num_regenerations": num_regenerations,
            "num_finishes": num_finishes,
            "num_code_blocks": 0,
            "ensemble_data": ensemble_data,
            "multiturn_ensemble_data": multiturn_ensemble_data,
            "trace_ctx": trace_ctx,
            "turn_records": turn_records,
        })

    # Parse initial code into blocks
    initial_blocks = _extract_code(raw_code)
    code_blocks.extend(initial_blocks)
    code_block_metadata.extend([{"generation": 0, "regenerated": False}] * len(initial_blocks))
    all_responses.append({
        "block_idx": [0],
        "code_blocks": initial_blocks,
        "decision": "initial",
        "initial_prompt": copy.deepcopy(obs["full_prompt"]),
        "reasoning": reasoning if reasoning is not None else "",
    })

    with open(os.path.join(config["output_dir"], "all_responses.json"), "w") as f:
        json.dump(all_responses, f)

    if args.debug:
        with open(os.path.join(config["output_dir"], "code_init.txt"), "w") as f:
            f.write("\n".join(initial_blocks))

    # --- 4. Execute code blocks (with optional multi-turn) ---
    info_step = {"sandbox_rc": -1, "stdout": "", "stderr": ""}
    reward = 0.0
    terminated = truncated = False
    code_block_idx = 0

    # Track whether we're recording frames (for video diff or record_video)
    recording_frames = (
        (config["record_video"] or use_video_diff)
        and hasattr(env, "get_video_frame_count")
    )

    limit = getattr(args, "multiturn_limit", MULTITURN_LIMIT) or MULTITURN_LIMIT
    # Framework-appended final-check call: an explicitly configured name
    # (CodeExecEnvConfig.append_final_check) wins, otherwise auto-detect a
    # function hidden from the LLM prompt but still bound in the exec
    # namespace (ApiBase._prompt_hidden).  The oracle code already ends with
    # its own final check, so only LLM-generated code gets the appended call.
    final_check = getattr(env.cfg, "append_final_check", None)
    if final_check is None:
        final_check = env.final_check_name()
    if final_check and config["use_oracle_code"]:
        final_check = None
    # The appended call's own stdout is a leak in a trace chain: on failure
    # check_success() prints the ground-truth texture and expected pad, and the
    # trace would carry that to the next seed.  The call is a logging
    # convenience -- env.step already calls /check_success for the verdict --
    # so traced runs drop it instead of trying to scrub its output.
    if final_check and trace_enabled(config.get("trace_mode")):
        print(
            f"[trace] seed {trial}: not appending {final_check}() "
            "(its output carries ground truth)"
        )
        final_check = None
    if partial_artifacts is not None:
        # The timeout path needs the name to strip the appended call from the
        # code it records; without it the hidden check would leak into the
        # next seed's prompt.
        partial_artifacts["final_check"] = final_check

    while code_block_idx < len(code_blocks) and code_block_idx <= limit:
        code = code_blocks[code_block_idx]
        # Append the final-check call to the last block.  The function is
        # excluded from the LLM prompt (ApiBase._prompt_hidden) but remains
        # bound in the exec namespace, and the reward is computed
        # framework-side after each step — so this only guarantees the trial
        # log records the final verification.
        if final_check and code_block_idx == len(code_blocks) - 1:
            code = code.rstrip() + f"\n\n{final_check}()\n"
            code_blocks[code_block_idx] = code
        code_block_idx += 1

        # Record frame index before step
        frame_start = env.get_video_frame_count() if recording_frames else 0

        obs_next, reward, terminated, truncated, info_step = env.step(code)

        # Record frame index after step
        frame_end = env.get_video_frame_count() if recording_frames else 0
        turn_frame_ranges.append((frame_start, frame_end))

        if trace_ctx is not None:
            trace_ctx["turn_records"].append({
                "block_idx": len(trace_ctx["turn_records"]),
                "stdout": info_step.get("stdout", ""),
                "stderr": info_step.get("stderr", ""),
            })

        if partial_artifacts is not None:
            partial_artifacts.update({
                "info_step": info_step,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
            })

        obs = obs_next

        # Multi-turn decision
        if multi_turn_prompt:
            if "terminated episode" in info_step["stderr"]:
                truncated = True
                break

            # Get turn frames for video differencing
            turn_frames = None
            wrist_turn_frames = None
            if use_video_diff and recording_frames:
                turn_frames = env.get_video_frames_range(frame_start, frame_end)
                if use_wrist and hasattr(env, "get_wrist_video_frames_range"):
                    wrist_turn_frames = env.get_wrist_video_frames_range(
                        frame_start, frame_end,
                    )

            decision, new_code, mt_reasoning, mt_ensemble, decision_prompt = _handle_multi_turn_step(
                env, obs, args, config, visual_differencing_args,
                multi_turn_prompt, code_blocks, code_block_idx, info_step,
                task_description, visual_feedback_imgs, visual_feedback_base64_history,
                stderr_history,
                turn_frames=turn_frames,
                wrist_turn_frames=wrist_turn_frames,
                wrist_base64_history=wrist_base64_history,
            )

            if mt_ensemble is not None:
                mt_ensemble["regeneration"] = num_regenerations + 1
                multiturn_ensemble_data.append(mt_ensemble)

            if decision == "regenerate":
                print("Model chose to regenerate code")
                new_blocks = _extract_code(new_code)
                all_responses.append({
                    "multi_turn_prompt": decision_prompt if config.get("save_multiturn_prompts", False) else None,
                    "block_idx": [code_block_idx],
                    "code_blocks": new_blocks,
                    "decision": "regenerate",
                    "reasoning": mt_reasoning if mt_reasoning is not None else "",
                })
                del code_blocks[code_block_idx:]
                del code_block_metadata[code_block_idx:]
                code_blocks.extend(new_blocks)
                code_block_metadata.extend(
                    [{"generation": num_regenerations + 1, "regenerated": True,
                      "regenerated_at_idx": code_block_idx}]
                    * len(new_blocks)
                )
                num_regenerations += 1
                if partial_artifacts is not None:
                    partial_artifacts["num_regenerations"] = num_regenerations

            elif decision == "finish":
                all_responses.append({
                    "decision": "finish",
                    "reasoning": mt_reasoning if mt_reasoning is not None else (new_code or ""),
                })
                print("Model chose to finish")
                num_finishes += 1
                if partial_artifacts is not None:
                    partial_artifacts["num_finishes"] = num_finishes
                break

        print(f"Code block {code_block_idx} done")
        print(f"Number of code blocks: {len(code_blocks)}")

        # Save intermediate artifacts (code, logs) per code block
        final_code = _annotate_code_blocks(code_blocks, code_block_metadata)
        _save_trial_artifacts(
            config, trial, info_step["sandbox_rc"], reward,
            info_step.get("task_completed", False), final_code, raw_code,
            all_responses, ["-" * 100, "Generated program:", final_code],
            visual_feedback_imgs,
        )

        # Intermediate record: a hard kill between blocks still leaves the next
        # seed something to read.  The final write replaces it.
        if trace_ctx is not None:
            _write_trace_record(
                trace_ctx,
                trial=trial,
                final_code=final_code,
                final_check=final_check,
                info_step=info_step,
                reward=reward,
                task_completed=info_step.get("task_completed"),
                num_regenerations=num_regenerations,
                num_finishes=num_finishes,
                num_code_blocks=len(code_blocks),
                complete=False,
                timed_out=False,
            )

        # Only save intermediate video if NOT doing per-turn saving
        # (per-turn saving is deferred to after the loop to avoid clearing the buffer)
        if not recording_frames:
            _save_trial_video(
                env, config, trial, info_step, reward, len(code_blocks),
                suffix_extra=str(len(code_blocks)),
            )

    print("Code blocks done")

    # --- 5. Build final summary ---
    final_code = _annotate_code_blocks(code_blocks, code_block_metadata)
    num_code_blocks = len(code_blocks)

    if partial_artifacts is not None:
        partial_artifacts["final_code"] = final_code
        partial_artifacts["num_code_blocks"] = num_code_blocks

    # Override sandbox_rc for terminated-episode stderr
    if "executing action in terminated episode" in info_step["stderr"]:
        sandbox_rc_override = 0
    if sandbox_rc_override is not None:
        info_step["sandbox_rc"] = sandbox_rc_override

    stderr = "\n\n".join(stderr_history) if stderr_history else info_step["stderr"]
    log_lines = _build_log_lines(
        final_code, info_step, reward, terminated, truncated,
        num_regenerations, num_finishes, num_code_blocks,
        stderr_override=stderr,
    )

    code_path = _save_trial_artifacts(
        config, trial, info_step["sandbox_rc"], reward,
        info_step.get("task_completed", False), final_code, raw_code,
        all_responses, log_lines, visual_feedback_imgs,
        ensemble_data=ensemble_data,
        multiturn_ensemble_data=multiturn_ensemble_data,
    )

    # Save per-turn and combined videos
    if recording_frames and turn_frame_ranges:
        _save_turn_and_combined_videos(
            env, config, trial, info_step, reward, turn_frame_ranges,
        )
    else:
        _save_trial_video(env, config, trial, info_step, reward, num_code_blocks)

    success = info_step["sandbox_rc"] == 0

    # --- Evolving skill library integration (opt-in) ---
    if config.get("evolve_skill_library", False) and info_step.get("task_completed", False):
        try:
            from capx.skills import SkillLibrary

            skill_lib_path = config.get("skill_library_path")
            skill_lib = SkillLibrary(path=skill_lib_path)
            task_name = config.get("task_name", f"trial_{trial}")
            new_skills = skill_lib.extract_from_code(final_code, task_name=task_name)
            skill_lib.save()
            if new_skills:
                print(f"[SkillLibrary] Extracted {len(new_skills)} new skill(s): {new_skills}")
        except Exception as exc:
            print(f"[SkillLibrary] Skill extraction failed: {exc}")

    elapsed_s = time.time() - trial_start_time
    print(f"Trial {trial} took {elapsed_s:.2f} seconds")

    # The server's episode clock: physics ticks since reset.  The motion and
    # tactile replies carry it, but generated code drops it; one query here
    # keeps a per-trial step count next to the wall time (UniVTAC tasks only).
    physics_step = None
    _low_level = getattr(env, "low_level_env", None)
    if _low_level is not None and hasattr(_low_level, "physics_step"):
        physics_step = _low_level.physics_step()
    if physics_step is not None:
        print(f"Trial {trial} physics steps: {physics_step}")

    # The API's own token counts, summed over every model call this trial made
    # (policy, VDM, ensemble).  reasoning_tokens is a subset of output_tokens;
    # it is printed alongside because a reasoning model's visible text is only
    # part of what it is billed for.
    usage = token_usage()
    print(
        f"Trial {trial} tokens: input={usage['input_tokens']} "
        f"output={usage['output_tokens']} reasoning={usage['reasoning_tokens']} "
        f"cached={usage['cached_tokens']} calls={usage['calls']}"
    )

    if trace_ctx is not None:
        record = _write_trace_record(
            trace_ctx,
            trial=trial,
            final_code=final_code,
            final_check=final_check,
            info_step=info_step,
            reward=reward,
            task_completed=info_step.get("task_completed"),
            num_regenerations=num_regenerations,
            num_finishes=num_finishes,
            num_code_blocks=num_code_blocks,
            complete=True,
            timed_out=False,
            usage=usage,
        )
        if trace_uses_card(trace_ctx.get("meta", {}).get("trace_mode")):
            _write_reflection_card(trace_ctx, record, args)
        if config.get("learned_skills"):
            _write_learned_skills(trace_ctx, record, args, config)

    # Keep the per-trial wall-clock in the trial's own summary: the console
    # line is the only other place it exists, and that log lives outside the
    # experiment directory.  Summary is written before this point, so append.
    if code_path:
        with open(
            os.path.join(os.path.dirname(code_path), "summary.txt"), "a"
        ) as f:
            f.write(f"\nTrial {trial} took {elapsed_s:.2f} seconds\n")
            if physics_step is not None:
                f.write(f"Trial {trial} physics steps: {physics_step}\n")
            f.write(
                f"Trial {trial} tokens: input={usage['input_tokens']} "
                f"output={usage['output_tokens']} "
                f"reasoning={usage['reasoning_tokens']} "
                f"cached={usage['cached_tokens']} "
                f"calls={usage['calls']}\n"
            )

    gc.collect()

    return TrialSummary(
        trial=trial,
        success=success,
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        sandbox_rc=info_step["sandbox_rc"],
        log="\n".join(log_lines),
        task_completed=info_step.get("task_completed", None),
        code_path=code_path,
        num_regenerations=num_regenerations,
        num_finishes=num_finishes,
        num_code_blocks=num_code_blocks,
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        reasoning_tokens=usage["reasoning_tokens"],
        cached_tokens=usage["cached_tokens"],
        token_calls=usage["calls"],
    )


def _patch_libero_goal(env: CodeExecutionEnvBase, obs: dict[str, Any]) -> None:
    """Inject the LIBERO task language into the prompt template if applicable."""
    if not hasattr(env.low_level_env, "handle"):
        return
    handle = env.low_level_env.handle
    if (
        hasattr(handle, "task_language")
        and "libero_environment_goal" in obs["full_prompt"][-1]["content"][0]["text"]
    ):
        goal = handle.task_language
        obs["full_prompt"][-1]["content"][0]["text"] = (
            obs["full_prompt"][-1]["content"][0]["text"].format(
                libero_environment_goal=goal
            )
        )
