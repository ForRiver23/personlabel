"""从视频按时间抽帧并去重，把结果追加到帧清单 frames.jsonl。"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .common import PipelineError, Workspace, append_jsonl, imwrite_jpeg, read_jsonl

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".ts", ".m4v", ".mpg", ".mpeg", ".webm"}
_HASH_SAMPLE_BYTES = 1024 * 1024


@dataclass(frozen=True)
class FrameSignature:
    """去重用的帧特征：64 位差值哈希 + 低分辨率灰度图。"""

    dhash: int
    thumbnail: np.ndarray


def frame_signature(image: np.ndarray) -> FrameSignature:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return FrameSignature(value, cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA))


def is_duplicate(a: FrameSignature, b: FrameSignature, hash_distance: int, changed_pixels: float) -> bool:
    """全局哈希对小目标不敏感，因此必须同时要求局部像素几乎没有变化。"""
    if (a.dhash ^ b.dhash).bit_count() > hash_distance:
        return False
    changed = np.count_nonzero(cv2.absdiff(a.thumbnail, b.thumbnail) > 25)
    return changed / a.thumbnail.size <= changed_pixels


def content_hash(path: Path) -> str:
    """按内容判重：同一视频换了路径或文件名，也不会被当成新场景而泄漏到别的划分。"""
    digest = hashlib.sha1()
    size = path.stat().st_size
    digest.update(str(size).encode())
    with open(path, "rb") as handle:
        digest.update(handle.read(_HASH_SAMPLE_BYTES))
        if size > _HASH_SAMPLE_BYTES:
            handle.seek(max(size - _HASH_SAMPLE_BYTES, _HASH_SAMPLE_BYTES))
            digest.update(handle.read())
    return digest.hexdigest()[:8]


def video_id_for(path: Path) -> str:
    slug = re.sub(r"[^\w-]+", "_", path.stem).strip("_")[:40] or "video"
    return f"{slug}-{content_hash(path)}"


def expand_videos(paths: Iterable[Path]) -> list[Path]:
    videos: list[Path] = []
    for path in paths:
        if path.is_dir():
            videos.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES))
        elif path.is_file():
            videos.append(path)
        else:
            raise PipelineError(f"找不到视频或目录：{path}")
    return videos


def extract_video(
    path: Path, workspace: Workspace, settings: dict[str, Any], scene: str | None = None
) -> dict[str, Any]:
    """抽取一段视频。整段成功后才写入清单，中断后重跑会覆盖残留文件。"""
    video_id = video_id_for(path)
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise PipelineError(f"无法打开视频：{path}")

    native_fps = capture.get(cv2.CAP_PROP_FPS)
    expected_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    interval_ms = 1000.0 / float(settings["fps"])
    max_gap_ms = float(settings["max_gap_seconds"]) * 1000.0

    records: list[dict[str, Any]] = []
    next_due_ms = 0.0
    last_signature: FrameSignature | None = None
    last_kept_ms = -math.inf
    index = -1
    sampled = duplicates = retrieve_failures = 0
    try:
        while capture.grab():
            index += 1
            timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            if (timestamp_ms <= 0 or not math.isfinite(timestamp_ms)) and native_fps > 0:
                timestamp_ms = index * 1000.0 / native_fps
            if timestamp_ms + 1e-6 < next_due_ms:
                continue
            # 跳到下一个还没到的时间点，时间戳有跳变时不会连续抽出一串帧。
            next_due_ms = (math.floor(timestamp_ms / interval_ms) + 1) * interval_ms

            ok, image = capture.retrieve()
            if not ok or image is None:
                retrieve_failures += 1
                continue
            sampled += 1

            signature = frame_signature(image)
            if (
                settings["dedupe"]
                and last_signature is not None
                and timestamp_ms - last_kept_ms < max_gap_ms
                and is_duplicate(signature, last_signature, settings["hash_distance"], settings["changed_pixels"])
            ):
                duplicates += 1
                continue

            frame_id = f"{video_id}__f{index:08d}"
            relative = Path("frames") / video_id / f"{frame_id}.jpg"
            imwrite_jpeg(workspace.root / relative, image, settings["jpeg_quality"])
            height, width = image.shape[:2]
            records.append(
                {
                    "id": frame_id,
                    "path": relative.as_posix(),
                    "video_id": video_id,
                    "scene": scene or video_id,
                    "source": str(path),
                    "frame_index": index,
                    "timestamp_ms": round(timestamp_ms, 1),
                    "width": width,
                    "height": height,
                }
            )
            last_signature = signature
            last_kept_ms = timestamp_ms
    finally:
        capture.release()

    if not records:
        raise PipelineError(f"视频里没有解码出任何帧：{path}")
    append_jsonl(workspace.manifest, records)
    decoded = index + 1
    truncated = expected_frames > 0 and decoded < expected_frames * 0.9
    return {
        "video_id": video_id,
        "scene": scene or video_id,
        "decoded": decoded,
        "expected": int(expected_frames),
        "sampled": sampled,
        "duplicates": duplicates,
        "kept": len(records),
        "retrieve_failures": retrieve_failures,
        "possibly_truncated": truncated,
    }


def run(
    paths: Iterable[Path], workspace: Workspace, settings: dict[str, Any], scene: str | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """返回 (统计结果, 失败信息)。单个视频失败不影响其他视频。"""
    videos = expand_videos(paths)
    if not videos:
        raise PipelineError("没有找到视频文件")

    known = {record["video_id"].rsplit("-", 1)[-1] for record in read_jsonl(workspace.manifest)}
    results: list[dict[str, Any]] = []
    failures: list[str] = []
    for video in videos:
        try:
            digest = content_hash(video)
            if digest in known:
                print(f"跳过（内容相同的视频已抽取过）：{video}")
                continue
            result = extract_video(video, workspace, settings, scene)
        except (PipelineError, OSError) as error:
            failures.append(f"{video}: {error}")
            print(f"失败：{video}: {error}")
            continue
        known.add(digest)
        results.append(result)
        note = "（解码帧数明显少于标称值，文件可能损坏）" if result["possibly_truncated"] else ""
        print(
            f"{video.name}: 场景 {result['scene']}，解码 {result['decoded']} 帧，采样 {result['sampled']}，"
            f"去重 {result['duplicates']}，保留 {result['kept']}{note}"
        )
    return results, failures
