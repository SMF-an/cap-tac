"""Tests for the agent editor's attempt-frame sampling.

When ``learned_skills_agent_frames`` is set, the finished trial's composite
video is sampled into a handful of stills under ``attempt/frames/``.  These
tests cover the behaviours that must hold without a simulator or a model:
stills are sampled across the whole episode with the first and last frame
included, and the frames and the prompt paragraph exist only when the option
is on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from capx.envs.editor_agent import _sample_attempt_frames, build_bundle
from capx.envs.learned_skills import LearnedOverlay
from capx.utils.video_utils import encode_frames_to_mp4


def _video(path: Path, n: int = 20, width: int = 640) -> Path:
    frames = [np.full((40, width, 3), i * 8, dtype=np.uint8) for i in range(n)]
    return encode_frames_to_mp4(frames, path, fps=10)


def _record(seed: int) -> dict:
    return {
        "seed": seed,
        "reward": 0.0,
        "task_completed": False,
        "timed_out": False,
        "sandbox_rc": 0,
        "elapsed_s": 1.0,
        "stdout": "",
        "stderr": "",
        "code": "",
        "check_detail": {},
        "meta": {},
    }


def test_stills_are_sampled_across_the_episode(tmp_path):
    video = _video(tmp_path / "video_combined.mp4", 20)
    dest = tmp_path / "frames"

    info = _sample_attempt_frames(video, dest, 5, 1120)

    assert info == {"saved": 5, "total": 20, "width": 640, "height": 40}
    assert len(list(dest.glob("frame_*.png"))) == 5
    index = (dest / "index.md").read_text()
    assert "frame 0/19" in index
    assert "frame 19/19" in index
    assert "left tactile on top" in index


def test_bundle_carries_frames_only_when_enabled(tmp_path):
    trial = tmp_path / "trial_01_taskcompleted_0"
    trial.mkdir()
    _video(trial / "video_combined.mp4", 12)
    bundle = tmp_path / "bundle"
    kwargs = dict(
        run_dir=tmp_path,
        seed=1,
        bundle=bundle,
        record=_record(1),
        overlay=LearnedOverlay(),
        run_doc="",
        task_prompt="",
        task="demo",
        max_skills=6,
        min_evidence=2,
        doc_max_chars=12000,
    )

    on = build_bundle(frames=4, **kwargs)
    assert on["saved"] == 4
    assert (bundle / "attempt" / "frames" / "index.md").is_file()
    assert "attempt/frames/" in (bundle / "system_prompt.txt").read_text()
    assert "attempt/frames/" in (bundle / "brief.md").read_text()

    off = build_bundle(frames=0, **kwargs)
    assert off["saved"] == 0
    assert not (bundle / "attempt" / "frames").exists()
    assert "attempt/frames/" not in (bundle / "system_prompt.txt").read_text()
    assert "attempt/frames/" not in (bundle / "brief.md").read_text()
