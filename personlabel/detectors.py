"""统一 Ultralytics 和 RF-DETR 的推理接口，只输出 person 类。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import cv2
import numpy as np

from .common import CATEGORY, PipelineError, configure_output

RFDETR_VARIANTS = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
    "base": "RFDETRBase",
}


@dataclass(frozen=True)
class ModelSpec:
    """模型写法：ultralytics:<权重> 或 rfdetr:<尺寸>[:<权重>]。"""

    kind: str
    weights: str | None
    variant: str | None
    raw: str

    @property
    def label(self) -> str:
        """给人看的短名，显示在复核框的说明里。"""
        if self.weights:
            return Path(self.weights).stem
        return f"rfdetr_{self.variant}"

    @property
    def cache_name(self) -> str:
        """缓存文件名。权重常都叫 best.pt，所以要加上完整写法的哈希。"""
        digest = hashlib.sha1(self.raw.encode()).hexdigest()[:8]
        return f"{self.kind}_{self.label}_{digest}"


def parse_spec(text: str) -> ModelSpec:
    kind, _, rest = text.partition(":")
    if kind == "ultralytics" and rest:
        return ModelSpec(kind, rest, None, text)
    if kind == "rfdetr":
        variant, _, weights = rest.partition(":")
        if variant not in RFDETR_VARIANTS:
            raise PipelineError(f"不支持的 RF-DETR 尺寸 {variant!r}，可选：{', '.join(RFDETR_VARIANTS)}")
        return ModelSpec(kind, weights or None, variant, text)
    raise PipelineError(f"看不懂模型写法 {text!r}，应为 ultralytics:<权重> 或 rfdetr:<尺寸>[:<权重>]")


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        print("警告：没有检测到可用的 GPU，将使用 CPU，速度会很慢")
        return "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise PipelineError("配置要求使用 GPU，但 PyTorch 检测不到 CUDA")
    return requested


class Detector(Protocol):
    def predict(self, images: Sequence[np.ndarray], conf: float) -> list[list[list[float]]]:
        """输入 BGR 图像，返回每张图的 [x1, y1, x2, y2, score] 列表。"""
        ...

    def close(self) -> None: ...


def load_yolo(weights: str) -> Any:
    """加载 Ultralytics 模型。它在导入时会把 Windows 上的 stdout 强制改成 UTF-8，所以要改回来。"""
    from ultralytics import YOLO

    configure_output()
    Path(weights).parent.mkdir(parents=True, exist_ok=True)
    return YOLO(weights)


class UltralyticsDetector:
    def __init__(self, weights: str, device: str, imgsz: int) -> None:
        self._model = load_yolo(weights)
        person_ids = [k for k, name in self._model.names.items() if str(name).lower() == CATEGORY]
        if not person_ids:
            raise PipelineError(f"{weights} 的类别里没有 {CATEGORY}：{self._model.names}")
        self._person_id = person_ids[0]
        self._device = 0 if device == "cuda" else device
        self._imgsz = imgsz

    def predict(self, images: Sequence[np.ndarray], conf: float) -> list[list[list[float]]]:
        results = self._model.predict(
            list(images),
            conf=conf,
            imgsz=self._imgsz,
            device=self._device,
            classes=[self._person_id],
            batch=len(images),
            verbose=False,
        )
        output = []
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            output.append([[*map(float, box), float(score)] for box, score in zip(boxes, scores)])
        return output

    def close(self) -> None:
        _release_gpu(self, "_model")


class RFDETRDetector:
    def __init__(self, variant: str, weights: str | None, device: str) -> None:
        import rfdetr

        model_class = getattr(rfdetr, RFDETR_VARIANTS[variant])
        if weights:
            if not Path(weights).exists():
                raise PipelineError(f"找不到 RF-DETR 权重：{weights}")
            self._model = model_class.from_checkpoint(weights, device=device)
        else:
            self._model = model_class(device=device)

    def predict(self, images: Sequence[np.ndarray], conf: float) -> list[list[list[float]]]:
        rgb = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]
        detections = self._model.predict(rgb, threshold=conf, include_source_image=False)
        output = []
        for item in detections:
            names = item.data.get("class_name")
            if names is None:
                raise PipelineError("RF-DETR 的输出里没有 class_name，无法筛选 person 类")
            keep = np.asarray(names) == CATEGORY
            output.append(
                [[*map(float, box), float(score)] for box, score in zip(item.xyxy[keep], item.confidence[keep])]
            )
        return output

    def close(self) -> None:
        _release_gpu(self, "_model")


def _release_gpu(owner: object, attribute: str) -> None:
    import gc

    import torch

    delattr(owner, attribute)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_detector(spec: ModelSpec, device: str, imgsz: int) -> Detector:
    if spec.kind == "ultralytics":
        assert spec.weights is not None
        return UltralyticsDetector(spec.weights, device, imgsz)
    assert spec.variant is not None
    return RFDETRDetector(spec.variant, spec.weights, device)
