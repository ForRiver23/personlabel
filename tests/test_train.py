from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import add_frames, assign
from personlabel import dataset, train
from personlabel.common import Workspace
from personlabel.detectors import parse_spec
from personlabel.labels import load_frames, save_reviewed


def test_collapse_is_reported_even_though_best_looks_fine():
    """真实发生过：第 1 轮 0.974，之后一直是 0，只看 best.pt 的评估结果完全发现不了。"""
    curve = [0.974] + [0.0] * 18 + [0.001]
    problems = train.check_curve(curve, nan_epochs=14)
    assert any("NaN" in problem for problem in problems)
    assert any("训练中途崩溃" in problem and "第 1 轮" in problem for problem in problems)


def test_collapse_without_nan_is_still_reported():
    assert any("崩溃" in problem for problem in train.check_curve([0.9, 0.5, 0.2, 0.3], nan_epochs=0))


def test_healthy_training_has_no_warnings():
    assert train.check_curve([0.60, 0.72, 0.80, 0.85, 0.84], nan_epochs=0) == []


def test_small_dip_at_the_end_is_not_a_collapse():
    assert train.check_curve([0.5, 0.9, 0.8], nan_epochs=0) == []


def test_best_at_first_epoch_means_no_real_improvement():
    problems = train.check_curve([0.974, 0.96, 0.92, 0.969], nan_epochs=0)
    assert len(problems) == 1
    assert "基本还是预训练模型" in problems[0]


def test_missing_curve_is_not_treated_as_success():
    assert "没有读到训练曲线" in train.check_curve([], nan_epochs=0)[0]


def test_read_ultralytics_results(tmp_path: Path):
    path = tmp_path / "results.csv"
    path.write_text(
        "epoch, val/box_loss, metrics/mAP50-95(B)\n1, 0.2, 0.974\n2, nan, 0\n3, nan, 0.001\n",
        encoding="utf-8",
    )
    assert train.read_curve(path, "metrics/mAP50-95(B)", "val/box_loss") == ([0.974, 0.0, 0.001], 2)


def test_read_rfdetr_metrics_skips_rows_without_validation(tmp_path: Path):
    path = tmp_path / "metrics.csv"
    path.write_text(
        "epoch,train/loss,val/ema_mAP_50_95\n0,9.8,\n0,,0.67\n1,7.2,\n1,,0.87\n",
        encoding="utf-8",
    )
    assert train.read_curve(path, "val/ema_mAP_50_95") == ([0.67, 0.87], 0)


def test_missing_log_gives_empty_curve(tmp_path: Path):
    assert train.read_curve(tmp_path / "没有.csv", "x") == ([], 0)


@pytest.fixture
def dataset_ready(workspace: Workspace) -> Workspace:
    add_frames(workspace, "t", 2)
    add_frames(workspace, "v", 2)
    assign(workspace, {"t": "train", "v": "val"})
    frames = load_frames(workspace)
    save_reviewed(
        workspace, {key: {"boxes": [[1, 1, 9, 9]], "batch": "b", "reviewed_at": "t"} for key in frames}, frames
    )
    dataset.build(workspace, "d1")
    return workspace


def test_training_never_uses_the_auto_optimizer(monkeypatch, dataset_ready: Workspace, config):
    """回归测试：optimizer=auto 在小数据上会把预训练权重冲垮。"""
    received = {}

    class FakeModel:
        trainer = SimpleNamespace(best="best.pt")

        def train(self, **kwargs):
            received.update(kwargs)
            run_dir = Path(kwargs["project"]) / kwargs["name"]
            (run_dir / "results.csv").write_text(
                "epoch,val/box_loss,metrics/mAP50-95(B)\n1,0.2,0.5\n2,0.2,0.7\n", encoding="utf-8"
            )

    monkeypatch.setattr(train, "load_yolo", lambda weights: FakeModel())
    monkeypatch.setattr(train, "resolve_device", lambda requested: "cpu")
    result = train.run(dataset_ready, config, "d1", parse_spec("ultralytics:x.pt"))

    assert received["optimizer"] == "SGD"
    assert received["lr0"] <= 0.001
    assert result["val_map_curve"] == [0.5, 0.7]
    assert result["warnings"] == []


def test_collapsed_training_surfaces_in_the_result(monkeypatch, dataset_ready: Workspace, config):
    class FakeModel:
        trainer = SimpleNamespace(best="best.pt")

        def train(self, **kwargs):
            run_dir = Path(kwargs["project"]) / kwargs["name"]
            (run_dir / "results.csv").write_text(
                "epoch,val/box_loss,metrics/mAP50-95(B)\n1,0.2,0.97\n2,nan,0\n", encoding="utf-8"
            )

    monkeypatch.setattr(train, "load_yolo", lambda weights: FakeModel())
    monkeypatch.setattr(train, "resolve_device", lambda requested: "cpu")
    result = train.run(dataset_ready, config, "d1", parse_spec("ultralytics:x.pt"))
    assert any("崩溃" in warning for warning in result["warnings"])
