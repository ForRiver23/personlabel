"""把复核通过的帧导出为训练数据集：YOLO 和 COCO 两种布局，都用全帧和全帧坐标。

数据集按名称只写一次，不覆盖，这样各轮训练结果可以追溯到确定的数据。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from . import split as split_module
from .common import (
    CATEGORY,
    SPLITS,
    PipelineError,
    Workspace,
    link_or_copy,
    write_coco_json,
    write_json,
    write_text_atomic,
)
from .labels import CATEGORY_ID, load_frames, load_reviewed

COCO_SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}
MIN_RECOMMENDED_VAL = 20


def yolo_label_lines(boxes: Sequence[Sequence[float]], width: int, height: int) -> list[str]:
    lines = []
    for x1, y1, x2, y2 in boxes:
        center_x = (x1 + x2) / 2 / width
        center_y = (y1 + y2) / 2 / height
        lines.append(f"0 {center_x:.6f} {center_y:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def coco_document(
    frame_ids: Sequence[str], frames: Mapping[str, Mapping[str, Any]], reviewed: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, frame_id in enumerate(frame_ids, start=1):
        frame = frames[frame_id]
        images.append(
            {
                "id": image_id,
                "file_name": f"{frame_id}.jpg",
                "width": frame["width"],
                "height": frame["height"],
                "scene": frame["scene"],
            }
        )
        for x1, y1, x2, y2 in reviewed[frame_id]["boxes"]:
            width, height = x2 - x1, y2 - y1
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": CATEGORY_ID,
                    "bbox": [x1, y1, width, height],
                    "area": width * height,
                    "iscrowd": 0,
                }
            )
    return {
        "info": {"description": "person dataset"},
        "licenses": [],
        "categories": [{"id": CATEGORY_ID, "name": CATEGORY, "supercategory": "none"}],
        "images": images,
        "annotations": annotations,
    }


def build(workspace: Workspace, name: str) -> dict[str, Any]:
    dataset_dir = workspace.dataset_dir(name)
    if dataset_dir.exists():
        raise PipelineError(f"数据集 {name} 已存在，请换一个名字：{dataset_dir}")

    frames = load_frames(workspace)
    reviewed = load_reviewed(workspace)
    if not reviewed:
        raise PipelineError("还没有复核通过的帧，请先运行 import-review")
    assignment = split_module.load_assignment(workspace)

    members: dict[str, list[str]] = {split: [] for split in SPLITS}
    for frame_id in sorted(reviewed):
        members[split_module.frame_split(frames[frame_id], assignment)].append(frame_id)
    if not members["train"]:
        raise PipelineError("训练集没有复核通过的帧")
    if not members["val"]:
        raise PipelineError("验证集没有复核通过的帧：至少需要 2 个场景，并且验证场景里要有已复核的帧")

    warnings = []
    if not members["test"]:
        warnings.append("测试集为空，evaluate 只能使用验证集，指标可能偏乐观")
    if len(members["val"]) < MIN_RECOMMENDED_VAL:
        warnings.append(f"验证集只有 {len(members['val'])} 帧，早停和选模型的结果不稳定")

    summary: dict[str, Any] = {}
    for split, frame_ids in members.items():
        if not frame_ids:
            continue
        coco_dir = dataset_dir / "coco" / COCO_SPLIT_DIRS[split]
        image_dir = dataset_dir / "yolo" / "images" / split
        label_dir = dataset_dir / "yolo" / "labels" / split
        label_dir.mkdir(parents=True)
        box_count = negatives = 0
        for frame_id in frame_ids:
            frame = frames[frame_id]
            boxes = reviewed[frame_id]["boxes"]
            box_count += len(boxes)
            negatives += 0 if boxes else 1
            source = workspace.root / frame["path"]
            link_or_copy(source, image_dir / f"{frame_id}.jpg")
            link_or_copy(source, coco_dir / f"{frame_id}.jpg")
            # 无人帧也写空标签文件：明确表示这是负样本，而不是漏了标注。
            lines = yolo_label_lines(boxes, frame["width"], frame["height"])
            (label_dir / f"{frame_id}.txt").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        write_coco_json(coco_dir / "_annotations.coco.json", coco_document(frame_ids, frames, reviewed))
        scenes = sorted({frames[frame_id]["scene"] for frame_id in frame_ids})
        summary[split] = {"frames": len(frame_ids), "boxes": box_count, "negatives": negatives, "scenes": scenes}

    data = {
        "path": str((dataset_dir / "yolo").resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: CATEGORY},
    }
    if members["test"]:
        data["test"] = "images/test"
    write_text_atomic(dataset_dir / "yolo" / "data.yaml", yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    write_json(dataset_dir / "dataset.json", {"name": name, "splits": summary, "warnings": warnings})
    return {"dir": dataset_dir, "splits": summary, "warnings": warnings}


def require_dataset(workspace: Workspace, name: str) -> Path:
    dataset_dir = workspace.dataset_dir(name)
    if not (dataset_dir / "dataset.json").exists():
        raise PipelineError(f"找不到数据集 {name}，请先运行 build-dataset")
    return dataset_dir
