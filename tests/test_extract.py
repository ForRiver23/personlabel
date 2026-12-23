from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pytest

from personlabel import extract
from personlabel.common import Workspace, imread, read_jsonl
from personlabel.config import DEFAULTS


def write_video(path: Path, seconds: int, paint: Callable[[int], np.ndarray], fps: int = 10) -> None:
    """视频写到 ASCII 临时路径后再移动，只让读取一侧经受中文路径的考验。"""
    temporary = path.parent / "_writing.avi"
    frame = paint(0)
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()
    for index in range(seconds * fps):
        writer.write(paint(index))
    writer.release()
    shutil.move(temporary, path)


def background(_: int = 0) -> np.ndarray:
    rng = np.random.default_rng(0)
    image = rng.integers(40, 200, (360, 640, 3), dtype=np.uint8)
    return cv2.GaussianBlur(image, (31, 31), 0)


def settings(**overrides) -> dict:
    return {**DEFAULTS["extract"], **overrides}


def test_samples_at_requested_rate_without_dedupe(tmp_path: Path):
    def paint(index: int) -> np.ndarray:
        image = background()
        cv2.putText(image, str(index), (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 8)
        return image

    video = tmp_path / "clip.avi"
    write_video(video, 10, paint)
    workspace = Workspace(tmp_path / "ws")
    result = extract.extract_video(video, workspace, settings(fps=2.0, dedupe=False))
    assert result["decoded"] == 100
    assert result["kept"] == 20
    frames = read_jsonl(workspace.manifest)
    assert [frame["frame_index"] for frame in frames[:3]] == [0, 5, 10]
    assert frames[1]["timestamp_ms"] == pytest.approx(500, abs=1)


def test_static_video_is_deduplicated_but_keeps_periodic_frames(tmp_path: Path):
    video = tmp_path / "static.avi"
    write_video(video, 20, background)
    workspace = Workspace(tmp_path / "ws")
    result = extract.extract_video(video, workspace, settings(fps=1.0, max_gap_seconds=5.0))
    assert result["sampled"] == 20
    assert result["kept"] == 4  # 第 0、5、10、15 秒
    assert result["duplicates"] == 16


def test_small_moving_person_is_not_treated_as_duplicate(tmp_path: Path):
    """固定摄像头里走动的小人物几乎不改变全局哈希，但这些帧恰恰最有价值。"""

    def paint(index: int) -> np.ndarray:
        image = background()
        x = 40 + index * 5
        cv2.rectangle(image, (x, 150), (x + 12, 190), (240, 240, 240), -1)
        return image

    still = extract.frame_signature(paint(0))
    moved = extract.frame_signature(paint(30))
    assert (still.dhash ^ moved.dhash).bit_count() <= DEFAULTS["extract"]["hash_distance"]

    video = tmp_path / "walker.avi"
    write_video(video, 10, paint)
    workspace = Workspace(tmp_path / "ws")
    result = extract.extract_video(video, workspace, settings(fps=1.0))
    assert result["kept"] == result["sampled"] == 10


def test_chinese_paths_round_trip(tmp_path: Path):
    folder = tmp_path / "视频 素材"
    folder.mkdir()
    video = folder / "一号摄像头.avi"
    write_video(video, 3, background)
    workspace = Workspace(tmp_path / "工作区")
    extract.run([folder], workspace, settings(fps=1.0, dedupe=False), scene="一号机位")
    frames = read_jsonl(workspace.manifest)
    assert len(frames) == 3
    assert frames[0]["scene"] == "一号机位"
    assert frames[0]["video_id"].startswith("一号摄像头-")
    assert imread(workspace.root / frames[0]["path"]).shape == (360, 640, 3)


def test_rerun_and_renamed_copy_are_skipped(tmp_path: Path, capsys):
    video = tmp_path / "a.avi"
    write_video(video, 3, background)
    workspace = Workspace(tmp_path / "ws")
    extract.run([video], workspace, settings(dedupe=False))
    count = len(read_jsonl(workspace.manifest))

    extract.run([video], workspace, settings(dedupe=False))
    renamed = tmp_path / "copy_of_a.avi"
    shutil.copy(video, renamed)
    results, failures = extract.run([renamed], workspace, settings(dedupe=False))
    assert results == [] and failures == []
    assert len(read_jsonl(workspace.manifest)) == count


def test_one_bad_video_does_not_stop_the_others(tmp_path: Path):
    good = tmp_path / "good.avi"
    write_video(good, 2, background)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video at all")
    workspace = Workspace(tmp_path / "ws")
    results, failures = extract.run([bad, good], workspace, settings(dedupe=False))
    assert len(results) == 1
    assert len(failures) == 1 and "bad.mp4" in failures[0]
