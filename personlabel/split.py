"""按场景划分 train / val / test。已分配的场景永不移动，保证各轮指标可比。"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any, Mapping

from .common import SPLITS, PipelineError, Workspace, read_json, read_jsonl, write_json


def assign_scenes(
    sizes: Mapping[str, int], existing: Mapping[str, str], ratios: Mapping[str, float], seed: int
) -> dict[str, str]:
    """为新场景分配划分，按帧数向目标比例贪心靠拢。"""
    active = [split for split in SPLITS if ratios.get(split, 0) > 0]
    if not active:
        raise PipelineError("split 比例至少要有一个大于 0")

    result = dict(existing)
    new_scenes = sorted(
        (scene for scene in sizes if scene not in existing),
        key=lambda scene: (-sizes[scene], hashlib.sha1(f"{seed}:{scene}".encode()).hexdigest()),
    )
    totals: Counter[str] = Counter()
    for scene, split in existing.items():
        totals[split] += sizes.get(scene, 0)

    def place(scene: str, split: str) -> None:
        result[scene] = split
        totals[split] += sizes[scene]

    # 先保证每个划分有场景；数量不够时优先 train，其次 val。
    # 比例小的划分拿较小的场景，比例最大的拿最大的场景。
    occupied = set(existing.values())
    empty = [split for split in active if split not in occupied][: len(new_scenes)]
    by_ratio = sorted(empty, key=lambda split: ratios[split])
    for split in by_ratio[:-1]:
        place(new_scenes.pop(), split)
    if by_ratio:
        place(new_scenes.pop(0), by_ratio[-1])

    grand_total = sum(sizes.values())
    ratio_sum = sum(ratios[split] for split in active)
    for scene in new_scenes:
        target = max(active, key=lambda split: ratios[split] / ratio_sum * grand_total - totals[split])
        place(scene, target)
    return result


def load_assignment(workspace: Workspace) -> dict[str, str]:
    data = read_json(workspace.splits, default={})
    return dict(data.get("scenes", {}))


def run(workspace: Workspace, ratios: Mapping[str, float], seed: int) -> dict[str, Any]:
    frames = read_jsonl(workspace.manifest)
    if not frames:
        raise PipelineError("还没有帧，请先运行 extract")
    sizes = Counter(frame["scene"] for frame in frames)
    existing = load_assignment(workspace)
    assignment = assign_scenes(sizes, existing, ratios, seed)
    write_json(workspace.splits, {"seed": seed, "ratios": dict(ratios), "scenes": assignment})

    summary: dict[str, dict[str, int]] = {split: {"scenes": 0, "frames": 0} for split in SPLITS}
    for scene, split in assignment.items():
        summary[split]["scenes"] += 1
        summary[split]["frames"] += sizes.get(scene, 0)
    return {"summary": summary, "new_scenes": len(assignment) - len(existing)}


def frame_split(frame: Mapping[str, Any], assignment: Mapping[str, str]) -> str:
    try:
        return assignment[frame["scene"]]
    except KeyError:
        raise PipelineError(f"场景 {frame['scene']} 还没有划分，请先运行 split") from None
