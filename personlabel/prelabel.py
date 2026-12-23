"""运行预标注模型，融合结果并生成复核队列。

测试集场景不做预标注：它要由人工从零标注，否则评估结果会偏向模型自身的错误。
各模型的原始结果逐批落盘，中断后重跑会跳过已完成的帧。
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Sequence

from . import split as split_module
from .common import PipelineError, Workspace, append_jsonl, chunks, imread, read_jsonl, write_json, write_jsonl
from .detectors import ModelSpec, load_detector, resolve_device
from .fusion import build_queue, frame_priority, fuse
from .labels import load_frames, load_rejected, load_reviewed

QUEUE_FIELDS = ["position", "frame_id", "reason", "priority", "split", "scene", "boxes", "single_source"]


def _run_model(
    workspace: Workspace,
    spec: ModelSpec,
    frames: Sequence[dict[str, Any]],
    output: Path,
    device: str,
    settings: dict[str, Any],
) -> None:
    done = read_jsonl(output)
    # 重写一次，清掉上次中断可能留下的半行，之后才能安全地继续追加。
    write_jsonl(output, done)
    finished = {record["id"] for record in done}
    pending = [frame for frame in frames if frame["id"] not in finished]
    if not pending:
        print(f"{spec.label}: 全部 {len(frames)} 帧已有结果，跳过")
        return

    print(f"{spec.label}: 处理 {len(pending)} 帧（已有 {len(finished)} 帧）")
    detector = load_detector(spec, device, settings["imgsz"])
    started = time.perf_counter()
    processed = 0
    report_every = max(1, 200 // settings["batch"])
    try:
        for batch_index, batch in enumerate(chunks(pending, settings["batch"]), start=1):
            images = [imread(workspace.root / frame["path"]) for frame in batch]
            predictions = detector.predict(images, settings["conf"])
            append_jsonl(
                output,
                (
                    {"id": frame["id"], "boxes": [[round(v, 4) for v in box] for box in boxes]}
                    for frame, boxes in zip(batch, predictions)
                ),
            )
            processed += len(batch)
            if batch_index % report_every == 0:
                rate = processed / (time.perf_counter() - started)
                print(f"  {processed}/{len(pending)}，{rate:.1f} 帧/秒")
    finally:
        detector.close()
    rate = processed / (time.perf_counter() - started)
    print(f"{spec.label}: 完成，{rate:.1f} 帧/秒")


def run(workspace: Workspace, config: dict[str, Any], round_name: str, specs: Sequence[ModelSpec]) -> dict[str, Any]:
    if not specs:
        raise PipelineError("没有配置预标注模型")
    labels = [spec.label for spec in specs]
    if len(set(labels)) != len(labels):
        raise PipelineError(f"预标注模型的短名不能重复：{labels}（可以把权重文件改名区分）")

    settings = config["prelabel"]
    frames = load_frames(workspace)
    if not frames:
        raise PipelineError("还没有帧，请先运行 extract")
    assignment = split_module.load_assignment(workspace)
    reviewed = load_reviewed(workspace)
    rejected = load_rejected(workspace)

    splits = {frame_id: split_module.frame_split(frame, assignment) for frame_id, frame in frames.items()}
    targets = [
        frame
        for frame_id, frame in sorted(frames.items())
        if splits[frame_id] != "test" and frame_id not in reviewed and frame_id not in rejected
    ]
    if not targets:
        raise PipelineError("没有需要预标注的帧：训练和验证场景的帧都已复核")

    round_dir = workspace.prelabel_dir(round_name)
    raw_dir = round_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config["device"])
    raw_paths = {spec.label: raw_dir / f"{spec.cache_name}.jsonl" for spec in specs}
    for spec in specs:
        _run_model(workspace, spec, targets, raw_paths[spec.label], device, settings)

    per_model = {
        label: {record["id"]: record["boxes"] for record in read_jsonl(path)} for label, path in raw_paths.items()
    }
    fused_records = []
    priorities: dict[str, float] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for frame in targets:
        boxes = fuse({label: per_model[label][frame["id"]] for label in labels}, settings["fusion_iou"])
        priority = frame_priority(boxes)
        priorities[frame["id"]] = priority
        record = {"id": frame["id"], "priority": priority, "boxes": boxes}
        fused_records.append(record)
        by_id[frame["id"]] = record
    write_jsonl(round_dir / "fused.jsonl", fused_records)

    queue = build_queue(priorities, settings["random_fraction"], config["seed"])
    with open(round_dir / "queue.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUEUE_FIELDS)
        writer.writeheader()
        for position, (frame_id, reason) in enumerate(queue, start=1):
            boxes = by_id[frame_id]["boxes"]
            writer.writerow(
                {
                    "position": position,
                    "frame_id": frame_id,
                    "reason": reason,
                    "priority": priorities[frame_id],
                    "split": splits[frame_id],
                    "scene": frames[frame_id]["scene"],
                    "boxes": len(boxes),
                    "single_source": sum(1 for box in boxes if len(box["sources"]) < len(labels)),
                }
            )
    write_json(
        round_dir / "round.json",
        {
            "round": round_name,
            "models": [spec.raw for spec in specs],
            "labels": labels,
            "conf": settings["conf"],
            "fusion_iou": settings["fusion_iou"],
            "frames": len(targets),
        },
    )

    box_count = sum(len(record["boxes"]) for record in fused_records)
    single = sum(1 for record in fused_records for box in record["boxes"] if len(box["sources"]) < len(labels))
    silent = [label for label in labels if not any(per_model[label][frame["id"]] for frame in targets)]
    return {
        "frames": len(targets),
        "boxes": box_count,
        "single_source": single,
        "queue": len(queue),
        "silent_models": silent,
    }
