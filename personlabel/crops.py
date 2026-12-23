"""从复核通过的标注裁剪人物图，供分类、ReID、属性识别等后续任务使用。

裁剪图不用于训练检测模型。目录仍按 train / val / test 分开，后续任务不会泄漏场景。
"""

from __future__ import annotations

import csv
from typing import Any

from . import split as split_module
from .common import PipelineError, Workspace, imread, imwrite_jpeg
from .labels import load_frames, load_reviewed


def run(workspace: Workspace, name: str, padding: float, min_size: int, jpeg_quality: int = 95) -> dict[str, Any]:
    output = workspace.crops_dir(name)
    if output.exists():
        raise PipelineError(f"裁剪集 {name} 已存在，请换一个名字：{output}")
    reviewed = load_reviewed(workspace)
    if not reviewed:
        raise PipelineError("还没有复核通过的帧，请先运行 import-review")
    frames = load_frames(workspace)
    assignment = split_module.load_assignment(workspace)

    rows = []
    skipped = 0
    for frame_id, entry in sorted(reviewed.items()):
        if not entry["boxes"]:
            continue
        frame = frames[frame_id]
        split = split_module.frame_split(frame, assignment)
        image = imread(workspace.root / frame["path"])
        height, width = image.shape[:2]
        for index, (x1, y1, x2, y2) in enumerate(entry["boxes"]):
            if x2 - x1 < min_size or y2 - y1 < min_size:
                skipped += 1
                continue
            pad_x, pad_y = (x2 - x1) * padding, (y2 - y1) * padding
            left, top = max(int(x1 - pad_x), 0), max(int(y1 - pad_y), 0)
            right, bottom = min(int(x2 + pad_x + 0.5), width), min(int(y2 + pad_y + 0.5), height)
            relative = f"{split}/{frame_id}__{index:03d}.jpg"
            imwrite_jpeg(output / relative, image[top:bottom, left:right], jpeg_quality)
            rows.append(
                {
                    "crop": relative,
                    "frame_id": frame_id,
                    "split": split,
                    "scene": frame["scene"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
    if not rows:
        raise PipelineError(f"没有符合条件的人物框（最小边长 {min_size} 像素）")
    with open(output / "index.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"dir": output, "crops": len(rows), "skipped_small": skipped}
