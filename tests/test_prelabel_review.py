from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from conftest import add_frames, assign
from personlabel import prelabel, review
from personlabel.common import PipelineError, Workspace, read_json, read_jsonl
from personlabel.detectors import parse_spec
from personlabel.labels import load_rejected, load_reviewed


class FakeDetector:
    """替代真实模型，只验证流程逻辑；真实模型由端到端测试覆盖。"""

    calls = 0

    def __init__(self, boxes: list[list[float]], fail_after: int | None = None) -> None:
        self.boxes = boxes
        self.fail_after = fail_after

    def predict(self, images, conf):
        FakeDetector.calls += 1
        if self.fail_after is not None and FakeDetector.calls > self.fail_after:
            raise RuntimeError("模拟中断")
        return [[list(box) for box in self.boxes] for _ in images]

    def close(self) -> None:
        pass


@pytest.fixture
def fake_models(monkeypatch):
    """a 和 b 都检出第一个框；第二个框只有 a 检出，所以这是优先复核的分歧框。"""
    FakeDetector.calls = 0
    outputs = {
        "ultralytics:a.pt": [[10, 10, 50, 70, 0.9], [60, 10, 90, 70, 0.8]],
        "ultralytics:b.pt": [[10, 10, 50, 70, 0.9]],
    }
    monkeypatch.setattr(prelabel, "load_detector", lambda spec, device, imgsz: FakeDetector(outputs[spec.raw]))
    monkeypatch.setattr(prelabel, "resolve_device", lambda requested: "cpu")
    return [parse_spec("ultralytics:a.pt"), parse_spec("ultralytics:b.pt")]


@pytest.fixture
def prepared(workspace: Workspace, config: dict[str, Any], fake_models) -> Workspace:
    add_frames(workspace, "train_scene", 6)
    add_frames(workspace, "val_scene", 2)
    add_frames(workspace, "test_scene", 3)
    assign(workspace, {"train_scene": "train", "val_scene": "val", "test_scene": "test"})
    config["prelabel"]["random_fraction"] = 0.0
    prelabel.run(workspace, config, "r1", fake_models)
    return workspace


def sidecars(batch_dir: Path) -> list[Path]:
    return sorted(path for path in batch_dir.glob("*.json") if not path.name.startswith("_"))


def set_checked(path: Path, checked: Any, shapes: list | None = None) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["checked"] = checked
    if shapes is not None:
        data["shapes"] = shapes
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_prelabel_never_touches_test_scenes(prepared: Workspace):
    records = read_jsonl(prepared.prelabel_dir("r1") / "fused.jsonl")
    assert len(records) == 8
    assert not any("test_scene" in record["id"] for record in records)


def test_prelabel_resumes_after_interruption(workspace: Workspace, config, monkeypatch):
    add_frames(workspace, "a", 10)
    assign(workspace, {"a": "train"})
    config["prelabel"]["batch"] = 4
    monkeypatch.setattr(prelabel, "resolve_device", lambda requested: "cpu")
    spec = parse_spec("ultralytics:a.pt")

    FakeDetector.calls = 0
    monkeypatch.setattr(prelabel, "load_detector", lambda *a: FakeDetector([[1, 1, 9, 9, 0.9]], fail_after=1))
    with pytest.raises(RuntimeError):
        prelabel.run(workspace, config, "r1", [spec])
    raw = workspace.prelabel_dir("r1") / "raw" / f"{spec.cache_name}.jsonl"
    assert len(read_jsonl(raw)) == 4

    # 模拟上次写到一半断电留下的半行。
    with open(raw, "a", encoding="utf-8") as handle:
        handle.write('{"id": "broken')

    seen: list[int] = []

    class Counting(FakeDetector):
        def predict(self, images, conf):
            seen.append(len(images))
            return super().predict(images, conf)

    FakeDetector.calls = 0
    monkeypatch.setattr(prelabel, "load_detector", lambda *a: Counting([[1, 1, 9, 9, 0.9]]))
    result = prelabel.run(workspace, config, "r1", [spec])
    assert sum(seen) == 6
    assert result["frames"] == 10
    assert len(read_jsonl(raw)) == 10


def test_prelabel_flags_a_model_that_outputs_nothing(workspace: Workspace, config, monkeypatch):
    """训练不足的模型会被置信度阈值全部过滤，必须提示，不能静默变成单模型预标注。"""
    add_frames(workspace, "a", 3)
    assign(workspace, {"a": "train"})
    monkeypatch.setattr(prelabel, "resolve_device", lambda requested: "cpu")
    outputs = {"ultralytics:good.pt": [[1, 1, 9, 9, 0.9]], "ultralytics:silent.pt": []}
    monkeypatch.setattr(prelabel, "load_detector", lambda spec, *a: FakeDetector(outputs[spec.raw]))
    specs = [parse_spec("ultralytics:good.pt"), parse_spec("ultralytics:silent.pt")]
    result = prelabel.run(workspace, config, "r1", specs)
    assert result["silent_models"] == ["silent"]


def test_export_writes_label_files_x_anylabeling_can_load(prepared: Workspace, config):
    result = review.export_round(prepared, config, "r1", limit=3)
    batch_dir = result["dir"]
    assert result["batch"] == "r1_001"
    files = sidecars(batch_dir)
    assert len(files) == 3
    assert files[0].name.startswith("000001__")

    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["checked"] is False
    assert data["imageData"] is None
    assert data["imagePath"] == files[0].stem + ".jpg"
    assert (batch_dir / data["imagePath"]).exists()
    assert {"imageWidth", "imageHeight", "version", "flags"} <= set(data)

    agreed, disputed = data["shapes"]
    assert agreed["label"] == "person"
    assert agreed["shape_type"] == "rectangle"
    assert len(agreed["points"]) == 4
    # 说明会显示在框上，所以只有模型分歧的框才写。
    assert agreed["description"] == ""
    assert disputed["description"] == "a=0.80"


def test_export_hides_low_scores_and_clips_to_image(workspace: Workspace, config, monkeypatch):
    add_frames(workspace, "a", 1)  # 100x80
    assign(workspace, {"a": "train"})
    monkeypatch.setattr(prelabel, "resolve_device", lambda requested: "cpu")
    boxes = [[-5, -5, 500, 500, 0.9], [10, 10, 20, 20, 0.11]]
    monkeypatch.setattr(prelabel, "load_detector", lambda *a: FakeDetector(boxes))
    config["prelabel"]["random_fraction"] = 0.0
    prelabel.run(workspace, config, "r1", [parse_spec("ultralytics:a.pt")])
    result = review.export_round(workspace, config, "r1", limit=None)
    assert result["hidden_boxes"] == 1
    item = read_json(result["dir"] / review.EXPORT_FILE)["items"][0]
    assert item["boxes"] == [[0.0, 0.0, 100.0, 80.0]]


def test_batches_never_overlap_or_overwrite(prepared: Workspace, config):
    first = review.export_round(prepared, config, "r1", limit=3)
    sidecar = sidecars(first["dir"])[0]
    set_checked(sidecar, True)
    second = review.export_round(prepared, config, "r1", limit=3)
    assert second["batch"] == "r1_002"
    assert json.loads(sidecar.read_text(encoding="utf-8"))["checked"] is True

    ids = lambda r: {i["frame_id"] for i in read_json(r["dir"] / review.EXPORT_FILE)["items"]}
    assert not ids(first) & ids(second)


def test_export_stops_when_queue_is_exhausted(prepared: Workspace, config):
    review.export_round(prepared, config, "r1", limit=100)
    with pytest.raises(PipelineError, match="全部导出"):
        review.export_round(prepared, config, "r1", limit=100)


def test_import_only_takes_checked_frames(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=4)["dir"]
    files = sidecars(batch_dir)
    set_checked(files[0], True)
    set_checked(files[1], "failed")
    # files[2] 改了框但没有确认；files[3] 没动。
    set_checked(files[2], False, shapes=[])

    summary = review.import_batch(prepared, "r1_001")
    assert (summary["passed"], summary["rejected"], summary["undecided"]) == (1, 1, 2)
    assert summary["edited_unchecked"] == 1
    assert len(load_reviewed(prepared)) == 1
    assert len(load_rejected(prepared)) == 1


def test_checked_frame_without_boxes_is_a_negative_sample(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=1)["dir"]
    set_checked(sidecars(batch_dir)[0], True, shapes=[])
    summary = review.import_batch(prepared, "r1_001")
    assert summary["passed"] == 1
    assert summary["boxes_deleted"] == 2
    assert list(load_reviewed(prepared).values())[0]["boxes"] == []


def test_import_reports_how_much_the_reviewer_changed(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=1)["dir"]
    file = sidecars(batch_dir)[0]
    data = json.loads(file.read_text(encoding="utf-8"))
    # 第一个框保持不变，第二个框挪动，再加一个新框。
    moved = dict(data["shapes"][1])
    moved["points"] = [[62, 10], [92, 10], [92, 62], [62, 62]]
    added = dict(data["shapes"][0])
    added["points"] = [[1, 1], [9, 1], [9, 9], [1, 9]]
    set_checked(file, True, shapes=[data["shapes"][0], moved, added])
    summary = review.import_batch(prepared, "r1_001")
    assert summary["boxes_unchanged"] == 1
    assert summary["boxes_adjusted"] == 1
    assert summary["boxes_added"] == 1
    assert summary["boxes_deleted"] == 0


def test_two_point_rectangles_from_older_tools_are_accepted(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=1)["dir"]
    file = sidecars(batch_dir)[0]
    shape = json.loads(file.read_text(encoding="utf-8"))["shapes"][0]
    shape["points"] = [[50, 70], [10, 10]]  # 对角点顺序还是反的
    set_checked(file, True, shapes=[shape])
    review.import_batch(prepared, "r1_001")
    assert list(load_reviewed(prepared).values())[0]["boxes"] == [[10, 10, 50, 70]]


@pytest.mark.parametrize(
    "field, value, message",
    [("label", "Person", "未知标签"), ("shape_type", "polygon", "只支持矩形框")],
)
def test_invalid_label_aborts_whole_import(prepared: Workspace, config, field, value, message):
    batch_dir = review.export_round(prepared, config, "r1", limit=2)["dir"]
    files = sidecars(batch_dir)
    set_checked(files[0], True)
    bad = json.loads(files[1].read_text(encoding="utf-8"))["shapes"][0]
    bad[field] = value
    set_checked(files[1], True, shapes=[bad])
    with pytest.raises(PipelineError, match=message):
        review.import_batch(prepared, "r1_001")
    assert load_reviewed(prepared) == {}


def test_wrong_image_size_is_refused(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=1)["dir"]
    file = sidecars(batch_dir)[0]
    data = json.loads(file.read_text(encoding="utf-8"))
    data["checked"] = True
    data["imageWidth"] = 1920
    file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PipelineError, match="图像尺寸不一致"):
        review.import_batch(prepared, "r1_001")


def test_reimport_is_idempotent_and_withdraws_unchecked(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=2)["dir"]
    files = sidecars(batch_dir)
    set_checked(files[0], True)
    set_checked(files[1], True)
    review.import_batch(prepared, "r1_001")
    before = {key: value["boxes"] for key, value in load_reviewed(prepared).items()}
    review.import_batch(prepared, "r1_001")
    assert {key: value["boxes"] for key, value in load_reviewed(prepared).items()} == before

    set_checked(files[1], False)
    summary = review.import_batch(prepared, "r1_001")
    assert summary["withdrawn"] == 1
    assert len(load_reviewed(prepared)) == 1


def test_reviewer_can_flip_a_frame_from_passed_to_failed(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=1)["dir"]
    file = sidecars(batch_dir)[0]
    set_checked(file, True)
    review.import_batch(prepared, "r1_001")
    set_checked(file, "failed")
    review.import_batch(prepared, "r1_001")
    assert load_reviewed(prepared) == {}
    assert len(load_rejected(prepared)) == 1


def test_through_confirms_by_rank_but_respects_failed(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=4)["dir"]
    files = sidecars(batch_dir)
    set_checked(files[0], "failed")
    summary = review.import_batch(prepared, "r1_001", through=3)
    assert (summary["passed"], summary["rejected"], summary["undecided"]) == (2, 1, 1)


def test_through_treats_missing_label_file_as_no_person(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=2)["dir"]
    sidecars(batch_dir)[0].unlink()
    review.import_batch(prepared, "r1_001", through=1)
    assert list(load_reviewed(prepared).values())[0]["boxes"] == []


def test_missing_label_file_without_declaration_stays_undecided(prepared: Workspace, config):
    batch_dir = review.export_round(prepared, config, "r1", limit=1)["dir"]
    sidecars(batch_dir)[0].unlink()
    summary = review.import_batch(prepared, "r1_001")
    assert summary["undecided"] == 1
    assert load_reviewed(prepared) == {}


def test_reviewed_frames_leave_later_rounds(prepared: Workspace, config, fake_models):
    batch_dir = review.export_round(prepared, config, "r1", limit=3)["dir"]
    files = sidecars(batch_dir)
    set_checked(files[0], True)
    set_checked(files[1], "failed")
    review.import_batch(prepared, "r1_001")
    result = prelabel.run(prepared, config, "r2", fake_models)
    assert result["frames"] == 6


def test_test_set_batch_has_no_prelabels(prepared: Workspace, config):
    result = review.export_test_set(prepared, config, limit=None)
    assert result["batch"] == "test_001"
    assert result["frames"] == 3
    for file in sidecars(result["dir"]):
        data = json.loads(file.read_text(encoding="utf-8"))
        assert data["shapes"] == []
        assert "test_scene" in file.name
    with pytest.raises(PipelineError):
        review.export_test_set(prepared, config, limit=None)


def test_import_rejects_unknown_batch(prepared: Workspace):
    with pytest.raises(PipelineError, match="找不到复核批次"):
        review.import_batch(prepared, "nope_001")


def test_prelabel_requires_split(workspace: Workspace, config, fake_models):
    add_frames(workspace, "a", 1)
    with pytest.raises(PipelineError, match="请先运行 split"):
        prelabel.run(workspace, config, "r1", fake_models)
