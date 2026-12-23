"""帧清单和人工标注主数据的读写。

reviewed.coco.json 是标准 COCO 文件，只包含复核通过的帧；
没有标注的图片表示“确认无人”，可作负样本。复核时判为不可用的帧单独记在 rejected.json。
"""

from __future__ import annotations

from typing import Any, Mapping

from .common import CATEGORY, Workspace, read_json, read_jsonl, write_coco_json, write_json

CATEGORY_ID = 1


def load_frames(workspace: Workspace) -> dict[str, dict[str, Any]]:
    return {record["id"]: record for record in read_jsonl(workspace.manifest)}


def load_reviewed(workspace: Workspace) -> dict[str, dict[str, Any]]:
    """返回 {帧 ID: {"boxes": [[x1, y1, x2, y2], ...], "batch": ..., "reviewed_at": ...}}。"""
    data = read_json(workspace.reviewed)
    if not data:
        return {}
    reviewed: dict[str, dict[str, Any]] = {}
    by_image_id: dict[int, str] = {}
    for image in data["images"]:
        by_image_id[image["id"]] = image["frame_id"]
        reviewed[image["frame_id"]] = {
            "boxes": [],
            "batch": image["review_batch"],
            "reviewed_at": image["reviewed_at"],
        }
    for annotation in data["annotations"]:
        x, y, width, height = annotation["bbox"]
        reviewed[by_image_id[annotation["image_id"]]]["boxes"].append([x, y, x + width, y + height])
    return reviewed


def save_reviewed(
    workspace: Workspace, reviewed: Mapping[str, Mapping[str, Any]], frames: Mapping[str, Mapping[str, Any]]
) -> None:
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, frame_id in enumerate(sorted(reviewed), start=1):
        frame = frames[frame_id]
        entry = reviewed[frame_id]
        images.append(
            {
                "id": image_id,
                "file_name": frame["path"],
                "width": frame["width"],
                "height": frame["height"],
                "frame_id": frame_id,
                "video_id": frame["video_id"],
                "scene": frame["scene"],
                "review_batch": entry["batch"],
                "reviewed_at": entry["reviewed_at"],
            }
        )
        for x1, y1, x2, y2 in entry["boxes"]:
            width, height = round(x2 - x1, 2), round(y2 - y1, 2)
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": CATEGORY_ID,
                    "bbox": [round(x1, 2), round(y1, 2), width, height],
                    "area": round(width * height, 2),
                    "iscrowd": 0,
                }
            )
    write_coco_json(
        workspace.reviewed,
        {
            "info": {"description": "人工复核通过的人物标注"},
            "licenses": [],
            "categories": [{"id": CATEGORY_ID, "name": CATEGORY, "supercategory": "none"}],
            "images": images,
            "annotations": annotations,
        },
    )


def load_rejected(workspace: Workspace) -> dict[str, dict[str, Any]]:
    return read_json(workspace.rejected, default={})


def save_rejected(workspace: Workspace, rejected: Mapping[str, Mapping[str, Any]]) -> None:
    write_json(workspace.rejected, dict(sorted(rejected.items())))
