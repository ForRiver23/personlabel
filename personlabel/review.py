"""导出 X-AnyLabeling 复核批次，并把复核结果导入标注主数据。

复核状态取自标注文件的 checked 字段（X-AnyLabeling 4.x，括号里是它中文界面的叫法）：
  true     合格（Ctrl+Alt+K）：框已确认，进入训练数据；没有框表示确认无人
  "failed" 不合格（Ctrl+Alt+J）：这一帧不可用，不进入数据集，也不再进入复核队列
  false    未检查：不导入
"""

from __future__ import annotations

import csv
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import split as split_module
from .common import CATEGORY, PipelineError, Workspace, link_or_copy, match_boxes, read_json, read_jsonl, write_json
from .labels import load_frames, load_rejected, load_reviewed, save_rejected, save_reviewed

EXPORT_FILE = "_export.json"
LABEL_FORMAT_VERSION = "4.3.1"
UNCHANGED_IOU = 0.95
MATCH_IOU = 0.5
MIN_BOX_SIZE = 1.0


def _clip_box(box: Sequence[float], width: int, height: int) -> list[float]:
    return [
        round(min(max(box[0], 0.0), width), 2),
        round(min(max(box[1], 0.0), height), 2),
        round(min(max(box[2], 0.0), width), 2),
        round(min(max(box[3], 0.0), height), 2),
    ]


def _shape(box: Sequence[float], score: float | None, description: str) -> dict[str, Any]:
    x1, y1, x2, y2 = box
    return {
        "label": CATEGORY,
        "score": score,
        "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "group_id": None,
        "description": description,
        "difficult": False,
        "shape_type": "rectangle",
        "flags": {},
        "attributes": {},
        "kie_linking": [],
    }


def _review_hint(box: Mapping[str, Any], model_count: int) -> str:
    """复核界面会把说明显示在框上。只给有分歧的框写，既不遮挡画面，也让可疑的框更醒目。"""
    if len(box["sources"]) >= model_count:
        return ""
    return " ".join(f"{name}={score:.2f}" for name, score in box["sources"].items())


def _next_batch_name(workspace: Workspace, prefix: str) -> str:
    """批次目录只增不覆盖，复核结果不会被重新导出冲掉。"""
    pattern = re.compile(re.escape(prefix) + r"_(\d{3,})$")
    used = [0]
    if workspace.review_root.exists():
        for path in workspace.review_root.iterdir():
            match = pattern.match(path.name)
            if match:
                used.append(int(match.group(1)))
    return f"{prefix}_{max(used) + 1:03d}"


def _already_exported(workspace: Workspace, prefix: str) -> set[str]:
    exported: set[str] = set()
    if workspace.review_root.exists():
        for path in workspace.review_root.glob(f"{prefix}_*/{EXPORT_FILE}"):
            exported.update(item["frame_id"] for item in read_json(path)["items"])
    return exported


def _write_batch(
    workspace: Workspace,
    batch: str,
    entries: Sequence[tuple[str, list[dict[str, Any]]]],
    frames: Mapping[str, Mapping[str, Any]],
    metadata: Mapping[str, Any],
    model_count: int = 1,
) -> Path:
    batch_dir = workspace.review_root / batch
    batch_dir.mkdir(parents=True)
    items = []
    for rank, (frame_id, boxes) in enumerate(entries, start=1):
        frame = frames[frame_id]
        # 排名写进文件名，复核工具按文件名排序时就是优先级顺序。
        file_name = f"{rank:06d}__{frame_id}.jpg"
        link_or_copy(workspace.root / frame["path"], batch_dir / file_name)
        clipped = []
        shapes = []
        for box in boxes:
            bbox = _clip_box(box["bbox"], frame["width"], frame["height"])
            clipped.append(bbox)
            shapes.append(_shape(bbox, box["score"], _review_hint(box, model_count)))
        write_json(
            batch_dir / f"{Path(file_name).stem}.json",
            {
                "version": LABEL_FORMAT_VERSION,
                "flags": {},
                "checked": False,
                "shapes": shapes,
                "imagePath": file_name,
                "imageData": None,
                "imageHeight": frame["height"],
                "imageWidth": frame["width"],
            },
        )
        items.append({"rank": rank, "frame_id": frame_id, "file": file_name, "boxes": clipped})
    write_json(batch_dir / EXPORT_FILE, {**metadata, "batch": batch, "items": items})
    return batch_dir


def export_round(workspace: Workspace, config: Mapping[str, Any], round_name: str, limit: int | None) -> dict[str, Any]:
    """按队列顺序导出尚未复核、也未在本轮导出过的帧。"""
    round_dir = workspace.prelabel_dir(round_name)
    queue_path = round_dir / "queue.csv"
    if not queue_path.exists():
        raise PipelineError(f"第 {round_name} 轮还没有预标注结果，请先运行 prelabel")

    fused = {record["id"]: record for record in read_jsonl(round_dir / "fused.jsonl")}
    frames = load_frames(workspace)
    reviewed = load_reviewed(workspace)
    rejected = load_rejected(workspace)
    exported = _already_exported(workspace, round_name)
    min_score = config["review"]["min_score"]
    limit = limit or config["review"]["batch_size"]

    entries: list[tuple[str, list[dict[str, Any]]]] = []
    hidden = 0
    with open(queue_path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            frame_id = row["frame_id"]
            if frame_id in reviewed or frame_id in rejected or frame_id in exported:
                continue
            boxes = fused[frame_id]["boxes"]
            visible = [box for box in boxes if box["score"] >= min_score]
            hidden += len(boxes) - len(visible)
            entries.append((frame_id, visible))
            if len(entries) >= limit:
                break
    if not entries:
        raise PipelineError(f"第 {round_name} 轮的队列已全部导出或复核，可以开始下一轮 prelabel")

    batch = _next_batch_name(workspace, round_name)
    batch_dir = _write_batch(
        workspace,
        batch,
        entries,
        frames,
        {"kind": "prelabel", "round": round_name, "min_score": min_score},
        model_count=len(read_json(round_dir / "round.json")["labels"]),
    )
    return {"batch": batch, "dir": batch_dir, "frames": len(entries), "hidden_boxes": hidden}


def export_test_set(workspace: Workspace, config: Mapping[str, Any], limit: int | None) -> dict[str, Any]:
    """导出测试集帧，不带任何预标注框，由人工从零标注。"""
    frames = load_frames(workspace)
    assignment = split_module.load_assignment(workspace)
    reviewed = load_reviewed(workspace)
    rejected = load_rejected(workspace)
    exported = _already_exported(workspace, "test")
    candidates = sorted(
        frame_id
        for frame_id, frame in frames.items()
        if split_module.frame_split(frame, assignment) == "test"
        and frame_id not in reviewed
        and frame_id not in rejected
        and frame_id not in exported
    )
    if not candidates:
        raise PipelineError("没有可导出的测试集帧：可能还没有分到测试集的场景，或已全部导出")
    random.Random(config["seed"]).shuffle(candidates)
    chosen = candidates[: limit or config["review"]["batch_size"]]
    batch = _next_batch_name(workspace, "test")
    batch_dir = _write_batch(workspace, batch, [(frame_id, []) for frame_id in chosen], frames, {"kind": "test"})
    return {"batch": batch, "dir": batch_dir, "frames": len(chosen), "hidden_boxes": 0}


def _parse_sidecar(data: Mapping[str, Any], frame: Mapping[str, Any]) -> tuple[list[list[float]], int]:
    """返回 (框, 被丢弃的退化框数量)。标注不符合约定时抛 ValueError。"""
    if data.get("imageWidth") != frame["width"] or data.get("imageHeight") != frame["height"]:
        raise ValueError(
            f"图像尺寸不一致：标注文件 {data.get('imageWidth')}x{data.get('imageHeight')}，"
            f"原始帧 {frame['width']}x{frame['height']}"
        )
    boxes: list[list[float]] = []
    dropped = 0
    for shape in data.get("shapes", []):
        if shape.get("label") != CATEGORY:
            raise ValueError(f"未知标签 {shape.get('label')!r}，只允许 {CATEGORY}")
        if shape.get("shape_type") != "rectangle":
            raise ValueError(f"只支持矩形框，发现 {shape.get('shape_type')!r}")
        points = shape["points"]
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        box = _clip_box([min(xs), min(ys), max(xs), max(ys)], frame["width"], frame["height"])
        if box[2] - box[0] < MIN_BOX_SIZE or box[3] - box[1] < MIN_BOX_SIZE:
            dropped += 1
            continue
        boxes.append(box)
    return boxes, dropped


def _same_boxes(first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]) -> bool:
    return len(first) == len(second) and len(match_boxes(first, second, UNCHANGED_IOU)) == len(first)


def import_batch(
    workspace: Workspace, batch: str, through: int | None = None, accept_all: bool = False
) -> dict[str, Any]:
    """让主数据与批次当前状态一致，可重复运行。

    through / accept_all 用于批量确认未单独打勾的帧，也用于没有 checked 字段的旧版工具。
    一旦有任何帧不合法就整批中止，不写入任何内容。
    """
    batch_dir = workspace.review_root / batch
    export = read_json(batch_dir / EXPORT_FILE)
    if export is None:
        raise PipelineError(f"找不到复核批次：{batch_dir}")

    frames = load_frames(workspace)
    reviewed = load_reviewed(workspace)
    rejected = load_rejected(workspace)
    now = datetime.now().isoformat(timespec="seconds")

    stats: Counter[str] = Counter()
    errors: list[str] = []
    passed: dict[str, list[list[float]]] = {}
    failed: list[str] = []
    undecided: list[str] = []

    for item in export["items"]:
        frame_id = item["frame_id"]
        frame = frames.get(frame_id)
        if frame is None:
            errors.append(f"{item['file']}: 帧清单里没有 {frame_id}")
            continue
        sidecar = batch_dir / f"{Path(item['file']).stem}.json"
        data = read_json(sidecar)
        state = data.get("checked", False) if data else False
        declared = accept_all or (through is not None and item["rank"] <= through)

        if state == "failed":
            failed.append(frame_id)
            continue
        if state is True or declared:
            if data is None:
                passed[frame_id] = []
                continue
            try:
                boxes, dropped = _parse_sidecar(data, frame)
            except (ValueError, KeyError, TypeError, IndexError) as error:
                errors.append(f"{item['file']}: {error}")
                continue
            stats["degenerate_boxes"] += dropped
            passed[frame_id] = boxes
            continue

        undecided.append(frame_id)
        if data is not None:
            try:
                edited = not _same_boxes(_parse_sidecar(data, frame)[0], item["boxes"])
            except (ValueError, KeyError, TypeError, IndexError):
                edited = True
            if edited:
                stats["edited_unchecked"] += 1

    if errors:
        listing = "\n  ".join(errors[:20])
        more = f"\n  ……共 {len(errors)} 个问题" if len(errors) > 20 else ""
        raise PipelineError(f"批次 {batch} 有不合法的标注，未导入任何内容：\n  {listing}{more}")

    for item in export["items"]:
        frame_id = item["frame_id"]
        if frame_id not in passed:
            continue
        reviewed[frame_id] = {"boxes": passed[frame_id], "batch": batch, "reviewed_at": now}
        rejected.pop(frame_id, None)
        matches = match_boxes(item["boxes"], passed[frame_id], MATCH_IOU)
        unchanged = sum(1 for _, _, value in matches if value >= UNCHANGED_IOU)
        stats["boxes_unchanged"] += unchanged
        stats["boxes_adjusted"] += len(matches) - unchanged
        stats["boxes_deleted"] += len(item["boxes"]) - len(matches)
        stats["boxes_added"] += len(passed[frame_id]) - len(matches)
    for frame_id in failed:
        rejected[frame_id] = {"batch": batch, "rejected_at": now}
        reviewed.pop(frame_id, None)
    # 之前从本批次导入、现在又被改回未检查的帧要撤回。
    for frame_id in undecided:
        if reviewed.get(frame_id, {}).get("batch") == batch:
            reviewed.pop(frame_id)
            stats["withdrawn"] += 1
        if rejected.get(frame_id, {}).get("batch") == batch:
            rejected.pop(frame_id)
            stats["withdrawn"] += 1

    save_reviewed(workspace, reviewed, frames)
    save_rejected(workspace, rejected)

    summary = {
        "batch": batch,
        "passed": len(passed),
        "rejected": len(failed),
        "undecided": len(undecided),
        **{key: stats[key] for key in (
            "boxes_unchanged", "boxes_adjusted", "boxes_deleted", "boxes_added",
            "edited_unchecked", "degenerate_boxes", "withdrawn",
        )},
    }
    write_json(batch_dir / "_import.json", {"imported_at": now, **summary})
    return summary
