"""融合多个模型的检测框，并计算用于排序复核队列的不确定度。"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .common import iou

Detection = Sequence[float]  # x1, y1, x2, y2, score


@dataclass
class _Cluster:
    box: list[float]
    members: dict[str, Detection] = field(default_factory=dict)

    def add(self, model: str, detection: Detection) -> None:
        self.members[model] = detection
        total = sum(member[4] for member in self.members.values())
        self.box = [
            sum(member[k] * member[4] for member in self.members.values()) / total for k in range(4)
        ]


def box_uncertainty(scores: Sequence[float], model_count: int, min_pair_iou: float | None) -> float:
    """取三种信号的最大值：模型分歧、分数接近 0.5、定位不一致。"""
    full = list(scores) + [0.0] * (model_count - len(scores))
    mean = sum(full) / model_count
    spread = max(full) - min(full)
    ambiguity = 1.0 - abs(2.0 * mean - 1.0)
    localisation = 1.0 - min_pair_iou if min_pair_iou is not None else 0.0
    return max(spread, ambiguity, localisation)


def fuse(predictions: Mapping[str, Sequence[Detection]], iou_threshold: float) -> list[dict[str, Any]]:
    """加权框融合。同一模型的两个框不会合并，否则相邻的两个人会被融合成一个。"""
    model_count = len(predictions)
    detections = sorted(
        ((model, detection) for model, items in predictions.items() for detection in items),
        key=lambda item: item[1][4],
        reverse=True,
    )

    clusters: list[_Cluster] = []
    for model, detection in detections:
        best: _Cluster | None = None
        best_iou = iou_threshold
        for cluster in clusters:
            if model in cluster.members:
                continue
            overlap = iou(detection[:4], cluster.box)
            if overlap >= best_iou:
                best, best_iou = cluster, overlap
        if best is None:
            best = _Cluster(box=list(detection[:4]))
            clusters.append(best)
        best.add(model, detection)

    fused = []
    for cluster in clusters:
        members = list(cluster.members.values())
        pair_ious = [
            iou(members[i][:4], members[j][:4])
            for i in range(len(members))
            for j in range(i + 1, len(members))
        ]
        min_pair_iou = min(pair_ious) if pair_ious else None
        scores = [member[4] for member in members]
        fused.append(
            {
                "bbox": [round(value, 2) for value in cluster.box],
                "score": round(sum(scores) / model_count, 4),
                "sources": {model: round(member[4], 4) for model, member in cluster.members.items()},
                "uncertainty": round(box_uncertainty(scores, model_count, min_pair_iou), 4),
            }
        )
    fused.sort(key=lambda box: box["score"], reverse=True)
    return fused


def frame_priority(boxes: Sequence[Mapping[str, Any]]) -> float:
    """主要看最不确定的框，同一帧里其他不确定的框只用来细分先后。"""
    values = [box["uncertainty"] for box in boxes]
    if not values:
        return 0.0
    top = max(values)
    return round(top + 0.1 * (sum(values) - top), 4)


def build_queue(
    priorities: Mapping[str, float], random_fraction: float, seed: int
) -> list[tuple[str, str]]:
    """按优先级排序并穿插随机帧，这样复核到任意位置停下，都包含一定比例的普通样本。

    返回 (frame_id, reason)，reason 为 uncertain 或 random。
    """
    ordered_ids = sorted(priorities)
    count = round(len(ordered_ids) * random_fraction)
    random_ids = random.Random(seed).sample(ordered_ids, count) if count else []
    random_set = set(random_ids)
    ranked = sorted(
        (frame_id for frame_id in ordered_ids if frame_id not in random_set),
        key=lambda frame_id: (-priorities[frame_id], frame_id),
    )
    if not random_ids:
        return [(frame_id, "uncertain") for frame_id in ranked]

    step = max(round(len(ranked) / len(random_ids)), 1)
    queue: list[tuple[str, str]] = []
    pending = iter(random_ids)
    for position, frame_id in enumerate(ranked, start=1):
        queue.append((frame_id, "uncertain"))
        if position % step == 0:
            next_random = next(pending, None)
            if next_random is not None:
                queue.append((next_random, "random"))
    queue.extend((frame_id, "random") for frame_id in pending)
    return queue
