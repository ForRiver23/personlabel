"""命令行入口：python -m personlabel <命令>。"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from .common import SPLITS, PipelineError, Workspace, configure_output, read_json
from .config import load_config

# argparse 通过模块级的 gettext 函数取提示语，换成中文后帮助和报错就不会中英混杂。
# 这里没有列到的提示语会保持英文，不影响功能。
_ARGPARSE_TEXT = {
    "usage: ": "用法：",
    "%(heading)s:": "%(heading)s：",
    "positional arguments": "位置参数",
    "options": "选项",
    "show this help message and exit": "显示帮助信息并退出",
    "%(prog)s: error: %(message)s\n": "%(prog)s：错误：%(message)s\n",
    "argument %(argument_name)s: %(message)s": "参数 %(argument_name)s：%(message)s",
    "the following arguments are required: %s": "缺少必需的参数：%s",
    "unrecognized arguments: %s": "无法识别的参数：%s",
    "expected one argument": "需要提供一个值",
    "invalid choice: %(value)r (choose from %(choices)s)": "无效的选择 %(value)r（可选：%(choices)s）",
    "invalid %(type)s value: %(value)r": "%(type)s 类型的值无效：%(value)r",
    "ambiguous option: %(option)s could match %(matches)s": "选项 %(option)s 有歧义，可能是：%(matches)s",
}
argparse._ = lambda text: _ARGPARSE_TEXT.get(text, text)

DEFAULT_CONFIG = Path("config.yaml")
# 排序能力正常（AP 不低）但固定阈值下几乎没有召回，说明置信度没有校准。
UNCALIBRATED_MIN_AP = 0.3
UNCALIBRATED_MAX_RECALL = 0.1


def _context(args: argparse.Namespace) -> tuple[dict[str, Any], Workspace]:
    path = args.config if args.config is not None else (DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else None)
    config = load_config(path)
    root = Path(args.workspace if args.workspace is not None else config["workspace"]).resolve()
    return config, Workspace(root)


def _specs(values: Sequence[str] | None, fallback: Sequence[str]) -> list[Any]:
    from .detectors import parse_spec

    return [parse_spec(value) for value in (values or fallback)]


def cmd_extract(args: argparse.Namespace) -> int:
    from . import extract

    config, workspace = _context(args)
    settings = dict(config["extract"])
    if args.fps is not None:
        settings["fps"] = args.fps
    results, failures = extract.run(args.videos, workspace, settings, args.scene)
    print(f"完成：新增 {len(results)} 段视频，共保留 {sum(r['kept'] for r in results)} 帧")
    if failures:
        print(f"有 {len(failures)} 段视频失败，见上方日志")
        return 1
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    from . import split

    config, workspace = _context(args)
    result = split.run(workspace, config["split"], config["seed"])
    print(f"新分配 {result['new_scenes']} 个场景")
    for name in SPLITS:
        item = result["summary"][name]
        print(f"  {name:5s} {item['scenes']:4d} 个场景  {item['frames']:6d} 帧")
    return 0


def cmd_prelabel(args: argparse.Namespace) -> int:
    from . import prelabel

    config, workspace = _context(args)
    specs = _specs(args.model, config["prelabel"]["models"])
    result = prelabel.run(workspace, config, args.round, specs)
    print(
        f"完成：{result['frames']} 帧，融合后 {result['boxes']} 个框，"
        f"其中 {result['single_source']} 个只被部分模型检出"
    )
    for label in result["silent_models"]:
        print(
            f"警告：模型 {label} 没有输出任何置信度≥{config['prelabel']['conf']} 的框。"
            "如果这些帧里确实有人，它就没有起作用。刚微调的模型常见这种情况，"
            "通常是训练轮数不够、置信度还没校准，可以先用 evaluate 检查"
        )
    print(f"下一步：python -m personlabel export-review --round {args.round}")
    return 0


def cmd_export_review(args: argparse.Namespace) -> int:
    from . import review

    config, workspace = _context(args)
    if args.test_set:
        result = review.export_test_set(workspace, config, args.limit)
        print("这是测试集批次：不带预标注框，请人工从零标注")
    elif args.round:
        result = review.export_round(workspace, config, args.round, args.limit)
    else:
        raise PipelineError("请指定 --round <轮次>，或用 --test-set 导出测试集")
    print(f"已导出批次 {result['batch']}：{result['frames']} 帧")
    if result["hidden_boxes"]:
        print(f"有 {result['hidden_boxes']} 个低分框没有显示（review.min_score）")
    print(f"批次目录：{result['dir']}")
    print(f"打开复核工具：python -m personlabel review --batch {result['batch']}")
    print(f"复核后运行：python -m personlabel import-review --batch {result['batch']}")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    from . import review_app

    _, workspace = _context(args)
    batch_dir = review_app.launch(workspace, args.batch)
    print(f"已打开复核批次：{batch_dir}")
    print("这一帧的框正确按 Ctrl+Alt+K（合格），这一帧不可用按 Ctrl+Alt+J（不合格），改动会自动保存")
    print(f"复核后运行：python -m personlabel import-review --batch {args.batch}")
    return 0


def cmd_import_review(args: argparse.Namespace) -> int:
    from . import review

    _, workspace = _context(args)
    result = review.import_batch(workspace, args.batch, through=args.through, accept_all=args.accept_all)
    print(
        f"批次 {result['batch']}：通过 {result['passed']} 帧，不可用 {result['rejected']} 帧，"
        f"未检查 {result['undecided']} 帧"
    )
    print(
        f"框的改动：未改 {result['boxes_unchanged']}，调整 {result['boxes_adjusted']}，"
        f"删除 {result['boxes_deleted']}，新增 {result['boxes_added']}"
    )
    if result["edited_unchecked"]:
        print(f"注意：有 {result['edited_unchecked']} 帧改过框但没有判合格，未导入。请按 Ctrl+Alt+K 后重新导入")
    if result["degenerate_boxes"]:
        print(f"注意：丢弃了 {result['degenerate_boxes']} 个边长不足 1 像素的框")
    if result["withdrawn"]:
        print(f"注意：撤回了 {result['withdrawn']} 帧此前从本批次导入、现在已改回未检查的结果")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from . import split
    from .labels import load_frames, load_rejected, load_reviewed

    _, workspace = _context(args)
    frames = load_frames(workspace)
    if not frames:
        print(f"工作区还没有帧：{workspace.root}")
        return 0
    assignment = split.load_assignment(workspace)
    reviewed = load_reviewed(workspace)
    rejected = load_rejected(workspace)

    totals: Counter[str] = Counter()
    passed: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    boxes: Counter[str] = Counter()
    for frame_id, frame in frames.items():
        name = assignment.get(frame["scene"], "未划分")
        totals[name] += 1
        if frame_id in reviewed:
            passed[name] += 1
            boxes[name] += len(reviewed[frame_id]["boxes"])
        elif frame_id in rejected:
            failed[name] += 1
    print(f"工作区：{workspace.root}")
    # 中文在终端里占两列，所以表头和数据行的宽度不同。
    print(f"{'划分':<7}{'总帧数':>7}{'已通过':>7}{'不可用':>7}{'人物框':>7}")
    for name in [*SPLITS, "未划分"]:
        if totals[name]:
            print(f"{name:<9}{totals[name]:>10}{passed[name]:>10}{failed[name]:>10}{boxes[name]:>10}")
    if workspace.review_root.exists():
        for batch_dir in sorted(p for p in workspace.review_root.iterdir() if p.is_dir()):
            info = read_json(batch_dir / "_import.json")
            if info:
                note = f"通过 {info['passed']}，不可用 {info['rejected']}，未检查 {info['undecided']}"
            else:
                note = "尚未导入"
            print(f"批次 {batch_dir.name}：{note}")
    return 0


def cmd_build_dataset(args: argparse.Namespace) -> int:
    from . import dataset

    _, workspace = _context(args)
    result = dataset.build(workspace, args.name)
    print(f"数据集已生成：{result['dir']}")
    for name, item in result["splits"].items():
        print(
            f"  {name:5s} {item['frames']:6d} 帧  {item['boxes']:7d} 框  "
            f"{item['negatives']:5d} 无人帧  {len(item['scenes'])} 个场景"
        )
    for warning in result["warnings"]:
        print(f"警告：{warning}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from . import train
    from .detectors import parse_spec

    config, workspace = _context(args)
    settings = config["train"]
    for key in ("epochs", "batch", "imgsz"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    if args.batch is not None:
        settings["rfdetr_batch"] = args.batch
    result = train.run(workspace, config, args.dataset, parse_spec(args.model or settings["model"]))
    print(f"训练结束，最佳权重：{result['best']}")
    curve = result["val_map_curve"]
    if curve:
        print(f"验证集 mAP：第 1 轮 {curve[0]:.3f}，最佳 {max(curve):.3f}，最后一轮 {curve[-1]:.3f}")
    for warning in result["warnings"]:
        print(f"警告：{warning}")
    print(f"下一轮或评估时使用：{result['trained_model']}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from . import evaluate

    config, workspace = _context(args)
    specs = _specs(args.model, [config["train"]["model"]])
    reports = evaluate.run(workspace, config, args.dataset, args.split, specs)
    header = f"{'AP':>7}{'AP50':>7}{'AR100':>7}{'P':>7}{'R':>7}{'F1':>7}  模型"
    first = reports[0]
    print(
        f"划分 {args.split}：{first['images']} 帧，{first['ground_truth_boxes']} 个标注框；"
        f"P/R/F1 的阈值 conf≥{first['at_conf']}，IoU≥0.5"
    )
    print(header)
    for report in reports:
        print(
            f"{report['AP']:7.3f}{report['AP50']:7.3f}{report['AR100']:7.3f}"
            f"{report['precision']:7.3f}{report['recall']:7.3f}{report['f1']:7.3f}  {report['model']}"
        )
    for report in reports:
        if report["AP"] >= UNCALIBRATED_MIN_AP and report["recall"] < UNCALIBRATED_MAX_RECALL:
            print(
                f"注意：{report['model']} 的 AP 正常，但在 conf≥{report['at_conf']} 时几乎检不出目标。"
                "置信度还没校准，通常是训练轮数不够，这样的模型还不适合用来预标注"
            )
    return 0


def cmd_crops(args: argparse.Namespace) -> int:
    from . import crops

    _, workspace = _context(args)
    result = crops.run(workspace, args.name, args.padding, args.min_size)
    print(f"已生成 {result['crops']} 张裁剪图：{result['dir']}（跳过 {result['skipped_small']} 个过小的框）")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="personlabel", description="视频人物预标注、人工复核与微调训练")
    parser.add_argument("--config", type=Path, metavar="文件", help="配置文件，默认读取当前目录的 config.yaml")
    parser.add_argument("--workspace", type=Path, metavar="目录", help="工作区目录，覆盖配置文件里的 workspace")
    commands = parser.add_subparsers(dest="command", required=True, metavar="命令")

    command = commands.add_parser("extract", help="从视频抽帧并去重")
    command.add_argument("videos", nargs="+", type=Path, metavar="视频", help="视频文件或目录")
    command.add_argument("--scene", metavar="场景", help="场景名。同一摄像头或地点的多段视频请用相同的名字")
    command.add_argument("--fps", type=float, metavar="帧率", help="每秒抽几帧，覆盖配置")
    command.set_defaults(handler=cmd_extract)

    command = commands.add_parser("split", help="把场景分配到 train / val / test")
    command.set_defaults(handler=cmd_split)

    command = commands.add_parser("prelabel", help="运行模型预标注并生成复核队列")
    command.add_argument("--round", required=True, metavar="轮次", help="轮次名，例如 r1")
    command.add_argument("--model", action="append", metavar="模型", help="模型写法，可重复；默认读配置")
    command.set_defaults(handler=cmd_prelabel)

    command = commands.add_parser("export-review", help="导出一批帧给 X-AnyLabeling 复核")
    command.add_argument("--round", metavar="轮次", help="轮次名")
    command.add_argument("--test-set", action="store_true", help="导出不带预标注的测试集帧")
    command.add_argument("--limit", type=int, metavar="帧数", help="本批帧数，默认读配置")
    command.set_defaults(handler=cmd_export_review)

    command = commands.add_parser("review", help="用 X-AnyLabeling 打开一个复核批次")
    command.add_argument("--batch", required=True, metavar="批次", help="批次名，例如 r1_001")
    command.set_defaults(handler=cmd_review)

    command = commands.add_parser("import-review", help="把复核结果导入标注主数据")
    command.add_argument("--batch", required=True, metavar="批次", help="批次名，例如 r1_001")
    command.add_argument("--through", type=int, metavar="N", help="把排名不超过 N 的帧都视为已确认")
    command.add_argument("--accept-all", action="store_true", help="把整批都视为已确认（判为不可用的帧除外）")
    command.set_defaults(handler=cmd_import_review)

    command = commands.add_parser("status", help="查看各划分和批次的进度")
    command.set_defaults(handler=cmd_status)

    command = commands.add_parser("build-dataset", help="用复核通过的帧生成训练数据集")
    command.add_argument("--name", required=True, metavar="名称", help="数据集名，例如 d1")
    command.set_defaults(handler=cmd_build_dataset)

    command = commands.add_parser("train", help="微调模型")
    command.add_argument("--dataset", required=True, metavar="数据集", help="数据集名")
    command.add_argument("--model", metavar="模型", help="模型写法，默认读配置")
    command.add_argument("--epochs", type=int, metavar="轮数", help="训练轮数，默认读配置")
    command.add_argument("--batch", type=int, metavar="大小", help="批大小，默认读配置")
    command.add_argument("--imgsz", type=int, metavar="尺寸", help="输入尺寸，只对 Ultralytics 模型生效")
    command.set_defaults(handler=cmd_train)

    command = commands.add_parser("evaluate", help="在指定划分上比较模型")
    command.add_argument("--dataset", required=True, metavar="数据集", help="数据集名")
    command.add_argument("--split", choices=SPLITS, default="test", help="评估哪个划分，默认 test")
    command.add_argument("--model", action="append", metavar="模型", help="模型写法，可重复以便对比")
    command.set_defaults(handler=cmd_evaluate)

    command = commands.add_parser("crops", help="从复核后的标注裁剪人物图")
    command.add_argument("--name", required=True, metavar="名称", help="裁剪集名")
    command.add_argument("--padding", type=float, default=0.1, metavar="比例", help="框四周外扩比例")
    command.add_argument("--min-size", type=int, default=32, metavar="像素", help="宽或高小于它的框不裁剪")
    command.set_defaults(handler=cmd_crops)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_output()
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except PipelineError as error:
        print(f"错误：{error}", file=sys.stderr)
        return 2
