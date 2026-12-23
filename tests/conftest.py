from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from personlabel.common import Workspace, append_jsonl, imwrite_jpeg, write_json
from personlabel.config import DEFAULTS


@pytest.fixture
def config() -> dict[str, Any]:
    return copy.deepcopy(DEFAULTS)


def add_frames(workspace: Workspace, scene: str, count: int, width: int = 100, height: int = 80) -> list[str]:
    """写入真实的 JPEG 帧和清单记录。"""
    video_id = f"{scene}-abcd1234"
    records = []
    for index in range(count):
        frame_id = f"{video_id}__f{index:08d}"
        relative = f"frames/{video_id}/{frame_id}.jpg"
        image = np.full((height, width, 3), 40 + index * 3 % 200, dtype=np.uint8)
        imwrite_jpeg(workspace.root / relative, image)
        records.append(
            {
                "id": frame_id,
                "path": relative,
                "video_id": video_id,
                "scene": scene,
                "source": f"{scene}.mp4",
                "frame_index": index,
                "timestamp_ms": index * 1000.0,
                "width": width,
                "height": height,
            }
        )
    append_jsonl(workspace.manifest, records)
    return [record["id"] for record in records]


def assign(workspace: Workspace, mapping: dict[str, str]) -> None:
    write_json(workspace.splits, {"seed": 42, "ratios": {}, "scenes": mapping})


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    # 路径带中文，覆盖 Windows 下 cv2.imread 打不开非 ASCII 路径的问题。
    root = tmp_path / "工作区"
    root.mkdir()
    return Workspace(root)
