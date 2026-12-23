"""在复核后的数据集上微调模型，并检查训练曲线是否健康。"""

from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .common import PipelineError, Workspace, write_json
from .dataset import require_dataset
from .detectors import RFDETR_VARIANTS, ModelSpec, load_yolo, resolve_device

# 最后一轮的 mAP 低于最佳值的这个比例，就认为训练中途崩溃了。
COLLAPSE_RATIO = 0.5


def read_curve(path: Path, metric: str, loss: str | None = None) -> tuple[list[float], int]:
    """读取每轮的验证 mAP，并统计验证损失为 NaN 的轮数。RF-DETR 的日志里有不含验证指标的行，要跳过。"""
    if not path.exists():
        return [], 0
    with open(path, encoding="utf-8", newline="") as handle:
        rows = [{key.strip(): (value or "").strip() for key, value in row.items()} for row in csv.DictReader(handle)]
    values = [float(row[metric]) for row in rows if row.get(metric)]
    nan_epochs = sum(1 for row in rows if loss and math.isnan(float(row.get(loss) or 0)))
    return values, nan_epochs


def check_curve(values: Sequence[float], nan_epochs: int) -> list[str]:
    """只看最佳权重会漏掉训练崩溃：崩溃后 best.pt 还是第 1 轮的权重，评估结果看起来依然正常。"""
    if not values:
        return ["没有读到训练曲线，无法确认训练是否正常，请自行检查"]
    best = max(values)
    best_epoch = values.index(best) + 1
    final = values[-1]
    problems = []
    if nan_epochs:
        problems.append(f"有 {nan_epochs} 轮验证损失为 NaN，训练在数值上发散了")
    if final < best * COLLAPSE_RATIO:
        problems.append(
            f"训练中途崩溃：最后一轮 mAP 只有 {final:.3f}，远低于第 {best_epoch} 轮的 {best:.3f}。"
            f"best 权重来自第 {best_epoch} 轮，不代表训练成功。可以调低 train.lr0 后重新训练"
        )
    elif best_epoch == 1 and len(values) > 1:
        problems.append(
            f"最佳结果在第 1 轮（mAP {best:.3f}），之后没有超过它，best 权重基本还是预训练模型。"
            "数据太少，或标注基本来自模型自身时，常见这种情况"
        )
    return problems


def _train_ultralytics(
    spec: ModelSpec, data_yaml: Path, settings: dict[str, Any], device: str, run_dir: Path, seed: int
) -> Path:
    assert spec.weights is not None
    model = load_yolo(spec.weights)
    model.train(
        data=str(data_yaml),
        epochs=settings["epochs"],
        imgsz=settings["imgsz"],
        batch=settings["batch"],
        workers=settings["workers"],
        patience=settings["patience"],
        optimizer=settings["optimizer"],
        lr0=settings["lr0"],
        device=0 if device == "cuda" else device,
        project=str(run_dir.parent),
        name=run_dir.name,
        exist_ok=True,
        seed=seed,
    )
    return Path(model.trainer.best)


def _train_rfdetr(
    spec: ModelSpec, coco_dir: Path, settings: dict[str, Any], device: str, run_dir: Path, seed: int
) -> Path:
    import rfdetr

    assert spec.variant is not None
    model_class = getattr(rfdetr, RFDETR_VARIANTS[spec.variant])
    arguments = {"device": device}
    if spec.weights:
        if not Path(spec.weights).exists():
            raise PipelineError(f"找不到 RF-DETR 权重：{spec.weights}")
        arguments["pretrain_weights"] = spec.weights
    model = model_class(**arguments)
    model.train(
        dataset_dir=str(coco_dir),
        output_dir=str(run_dir),
        epochs=settings["epochs"],
        batch_size=settings["rfdetr_batch"],
        grad_accum_steps=settings["rfdetr_grad_accum"],
        num_workers=settings["workers"],
        early_stopping=True,
        early_stopping_patience=settings["patience"],
        tensorboard=False,
        progress_bar="tqdm",
        seed=seed,
        device=device,
    )
    best = run_dir / "checkpoint_best_total.pth"
    if not best.exists():
        raise PipelineError(f"训练结束，但没有找到最佳权重：{best}")
    return best


def run(workspace: Workspace, config: dict[str, Any], dataset: str, spec: ModelSpec) -> dict[str, Any]:
    dataset_dir = require_dataset(workspace, dataset)
    device = resolve_device(config["device"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = workspace.runs_dir / f"{dataset}__{spec.label}__{stamp}"
    run_dir.mkdir(parents=True)
    settings = config["train"]

    if spec.kind == "ultralytics":
        best = _train_ultralytics(spec, dataset_dir / "yolo" / "data.yaml", settings, device, run_dir, config["seed"])
        trained = f"ultralytics:{best}"
        curve, nan_epochs = read_curve(run_dir / "results.csv", "metrics/mAP50-95(B)", "val/box_loss")
    else:
        best = _train_rfdetr(spec, dataset_dir / "coco", settings, device, run_dir, config["seed"])
        trained = f"rfdetr:{spec.variant}:{best}"
        curve, nan_epochs = read_curve(run_dir / "metrics.csv", "val/ema_mAP_50_95")

    result = {
        "dataset": dataset,
        "base_model": spec.raw,
        "best": str(best),
        "trained_model": trained,
        "val_map_curve": [round(value, 4) for value in curve],
        "warnings": check_curve(curve, nan_epochs),
    }
    write_json(run_dir / "personlabel_run.json", result)
    return result
