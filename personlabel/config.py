"""加载 config.yaml。未知键直接报错，避免拼写错误被静默忽略。"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .common import PipelineError

DEFAULTS: dict[str, Any] = {
    "workspace": "workspace",
    "device": "auto",
    "seed": 42,
    "extract": {
        "fps": 1.0,
        "jpeg_quality": 95,
        "dedupe": True,
        "hash_distance": 4,
        "changed_pixels": 0.002,
        "max_gap_seconds": 30.0,
    },
    "split": {"train": 0.7, "val": 0.2, "test": 0.1},
    "prelabel": {
        "models": ["ultralytics:weights/yolo11m.pt", "rfdetr:medium"],
        "conf": 0.1,
        "fusion_iou": 0.55,
        "batch": 8,
        "imgsz": 640,
        "random_fraction": 0.1,
    },
    "review": {"min_score": 0.15, "batch_size": 500},
    "train": {
        "model": "ultralytics:weights/yolo11s.pt",
        "epochs": 100,
        "imgsz": 640,
        "batch": 16,
        "workers": 4,
        "patience": 30,
        "optimizer": "SGD",
        "lr0": 0.001,
        "rfdetr_batch": 4,
        "rfdetr_grad_accum": 4,
    },
    "evaluate": {"conf": 0.001, "report_conf": 0.25, "batch": 8, "imgsz": 640},
}


def _merge(base: dict[str, Any], overrides: dict[str, Any], prefix: str = "") -> None:
    for key, value in overrides.items():
        path = f"{prefix}{key}"
        if key not in base:
            raise PipelineError(f"配置文件里有未知的键：{path}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise PipelineError(f"配置项 {path} 应该是一个映射")
            _merge(base[key], value, f"{path}.")
        else:
            base[key] = value


def load_config(path: Path | None) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULTS)
    if path is None:
        return config
    if not path.exists():
        raise PipelineError(f"找不到配置文件：{path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise PipelineError(f"配置文件顶层应该是映射：{path}")
    _merge(config, loaded)
    return config
