"""用同一套 COCO 指标评估任意模型，这样预训练模型和微调模型可以直接比较。"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any, Mapping, Sequence

from .common import CATEGORY, PipelineError, Workspace, chunks, imread, match_boxes, read_json, write_json
from .dataset import COCO_SPLIT_DIRS, require_dataset
from .detectors import ModelSpec, load_detector, resolve_device

MATCH_IOU = 0.5


def precision_recall(
    ground_truth: Mapping[int, Sequence[Sequence[float]]],
    detections: Mapping[int, Sequence[Sequence[float]]],
    conf: float,
) -> dict[str, float]:
    """在固定阈值下按 IoU≥0.5 一对一匹配，计算 P / R / F1。"""
    true_positive = false_positive = false_negative = 0
    for image_id, truth in ground_truth.items():
        predicted = [box[:4] for box in detections.get(image_id, []) if box[4] >= conf]
        matched = len(match_boxes(truth, predicted, MATCH_IOU))
        true_positive += matched
        false_positive += len(predicted) - matched
        false_negative += len(truth) - matched
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def coco_metrics(annotation_file: Path, detections: Mapping[int, Sequence[Sequence[float]]]) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = [
        {
            "image_id": image_id,
            "category_id": 1,
            "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
            "score": box[4],
        }
        for image_id, boxes in detections.items()
        for box in boxes
    ]
    if not results:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(annotation_file))
        evaluator = COCOeval(truth, truth.loadRes(results), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    return {"AP": float(stats[0]), "AP50": float(stats[1]), "AP75": float(stats[2]), "AR100": float(stats[8])}


def evaluate_model(
    spec: ModelSpec, split_dir: Path, settings: Mapping[str, Any], device: str
) -> dict[str, Any]:
    annotation_file = split_dir / "_annotations.coco.json"
    document = read_json(annotation_file)
    ground_truth: dict[int, list[list[float]]] = {image["id"]: [] for image in document["images"]}
    for annotation in document["annotations"]:
        x, y, width, height = annotation["bbox"]
        ground_truth[annotation["image_id"]].append([x, y, x + width, y + height])

    detector = load_detector(spec, device, settings["imgsz"])
    detections: dict[int, list[list[float]]] = {}
    try:
        for batch in chunks(document["images"], settings["batch"]):
            images = [imread(split_dir / image["file_name"]) for image in batch]
            for image, boxes in zip(batch, detector.predict(images, settings["conf"])):
                detections[image["id"]] = boxes
    finally:
        detector.close()

    return {
        "model": spec.raw,
        "images": len(document["images"]),
        "ground_truth_boxes": len(document["annotations"]),
        **coco_metrics(annotation_file, detections),
        "at_conf": settings["report_conf"],
        **precision_recall(ground_truth, detections, settings["report_conf"]),
    }


def run(
    workspace: Workspace, config: dict[str, Any], dataset: str, split: str, specs: Sequence[ModelSpec]
) -> list[dict[str, Any]]:
    dataset_dir = require_dataset(workspace, dataset)
    split_dir = dataset_dir / "coco" / COCO_SPLIT_DIRS[split]
    if not (split_dir / "_annotations.coco.json").exists():
        raise PipelineError(f"数据集 {dataset} 没有 {split} 划分")
    device = resolve_device(config["device"])
    reports = [evaluate_model(spec, split_dir, config["evaluate"], device) for spec in specs]
    write_json(dataset_dir / f"evaluation_{split}.json", {"category": CATEGORY, "split": split, "models": reports})
    return reports
