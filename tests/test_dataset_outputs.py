from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from conftest import add_frames, assign
from personlabel import crops, dataset
from personlabel import evaluate as evaluate_module
from personlabel.common import PipelineError, Workspace, imread, read_json
from personlabel.config import DEFAULTS, load_config
from personlabel.detectors import parse_spec
from personlabel.evaluate import coco_metrics, precision_recall
from personlabel.labels import load_frames, load_reviewed, save_reviewed


def review_all(workspace: Workspace, boxes_by_scene: dict[str, list[list[float]]]) -> None:
    frames = load_frames(workspace)
    reviewed = {
        frame_id: {"boxes": boxes_by_scene.get(frame["scene"], []), "batch": "b", "reviewed_at": "t"}
        for frame_id, frame in frames.items()
    }
    save_reviewed(workspace, reviewed, frames)


@pytest.fixture
def labelled(workspace: Workspace) -> Workspace:
    add_frames(workspace, "t1", 3, width=200, height=100)
    add_frames(workspace, "v1", 2, width=200, height=100)
    add_frames(workspace, "x1", 2, width=200, height=100)
    assign(workspace, {"t1": "train", "v1": "val", "x1": "test"})
    review_all(workspace, {"t1": [[20, 10, 60, 90]], "x1": [[100, 0, 200, 100]]})
    return workspace


def test_master_labels_round_trip_as_valid_coco(labelled: Workspace):
    from pycocotools.coco import COCO

    before = load_reviewed(labelled)
    frames = load_frames(labelled)
    save_reviewed(labelled, before, frames)
    assert load_reviewed(labelled) == before
    coco = COCO(str(labelled.reviewed))
    assert len(coco.getImgIds()) == 7
    assert coco.loadCats(1)[0]["name"] == "person"


def test_coco_files_are_readable_under_any_system_encoding(workspace: Workspace):
    """pycocotools 用系统默认编码读文件，中文场景名和文件名必须在 GBK 系统上也能读对。"""
    from pycocotools.coco import COCO

    add_frames(workspace, "一号机位", 1)
    add_frames(workspace, "二号机位", 1)
    assign(workspace, {"一号机位": "train", "二号机位": "val"})
    review_all(workspace, {"一号机位": [[1, 1, 50, 50]]})
    result = dataset.build(workspace, "d1")

    annotation = result["dir"] / "coco" / "train" / "_annotations.coco.json"
    for path in (workspace.reviewed, annotation):
        assert path.read_bytes().isascii()
    image = COCO(str(annotation)).loadImgs(1)[0]
    assert image["file_name"].startswith("一号机位")
    assert (annotation.parent / image["file_name"]).exists()


def test_yolo_labels_are_normalised(labelled: Workspace):
    result = dataset.build(labelled, "d1")
    labels = sorted((result["dir"] / "yolo" / "labels" / "train").glob("*.txt"))
    assert len(labels) == 3
    assert labels[0].read_text(encoding="utf-8").strip() == "0 0.200000 0.500000 0.200000 0.800000"


def test_negative_frames_get_empty_label_files(labelled: Workspace):
    result = dataset.build(labelled, "d1")
    labels = list((result["dir"] / "yolo" / "labels" / "val").glob("*.txt"))
    assert len(labels) == 2
    assert all(path.read_text(encoding="utf-8") == "" for path in labels)
    assert result["splits"]["val"]["negatives"] == 2


def test_no_scene_appears_in_two_splits(labelled: Workspace):
    result = dataset.build(labelled, "d1")
    seen = [scene for item in result["splits"].values() for scene in item["scenes"]]
    assert len(seen) == len(set(seen))


def test_data_yaml_points_at_real_folders(labelled: Workspace):
    result = dataset.build(labelled, "d1")
    data = yaml.safe_load((result["dir"] / "yolo" / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == {0: "person"}
    for split in ("train", "val", "test"):
        assert (Path(data["path"]) / data[split]).is_dir()


def test_coco_layout_matches_rfdetr_expectation(labelled: Workspace):
    from pycocotools.coco import COCO

    from rfdetr.datasets.coco import is_valid_coco_dataset

    result = dataset.build(labelled, "d1")
    coco_dir = result["dir"] / "coco"
    assert is_valid_coco_dataset(str(coco_dir))
    for folder in ("train", "valid", "test"):
        document = read_json(coco_dir / folder / "_annotations.coco.json")
        for image in document["images"]:
            assert (coco_dir / folder / image["file_name"]).exists()
        COCO(str(coco_dir / folder / "_annotations.coco.json"))
    train = read_json(coco_dir / "train" / "_annotations.coco.json")
    assert train["annotations"][0]["bbox"] == [20, 10, 40, 80]


def test_existing_dataset_is_never_overwritten(labelled: Workspace):
    dataset.build(labelled, "d1")
    with pytest.raises(PipelineError, match="已存在"):
        dataset.build(labelled, "d1")


def test_build_requires_validation_frames(workspace: Workspace):
    add_frames(workspace, "t1", 2)
    assign(workspace, {"t1": "train"})
    review_all(workspace, {})
    with pytest.raises(PipelineError, match="验证集"):
        dataset.build(workspace, "d1")


def test_build_warns_when_test_is_empty(workspace: Workspace):
    add_frames(workspace, "t1", 2)
    add_frames(workspace, "v1", 2)
    assign(workspace, {"t1": "train", "v1": "val"})
    review_all(workspace, {})
    result = dataset.build(workspace, "d1")
    assert any("测试集为空" in warning for warning in result["warnings"])
    data = yaml.safe_load((result["dir"] / "yolo" / "data.yaml").read_text(encoding="utf-8"))
    assert "test" not in data


def test_crops_stay_in_their_split_and_are_clipped(labelled: Workspace):
    result = crops.run(labelled, "c1", padding=0.1, min_size=32)
    # train 3 帧各 1 个框，test 2 帧各 1 个框；val 没有框。
    assert result["crops"] == 5
    assert len(list((result["dir"] / "train").glob("*.jpg"))) == 3
    assert not (result["dir"] / "val").exists()

    with open(result["dir"] / "index.csv", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    first = next(row for row in rows if row["split"] == "test")
    image = imread(result["dir"] / first["crop"])
    # 框已贴右下边界，外扩后也不能超出 200x100 的原图。
    assert image.shape[0] == 100
    assert image.shape[1] == 110


def test_crops_skip_small_boxes(workspace: Workspace):
    add_frames(workspace, "t1", 1, width=200, height=100)
    assign(workspace, {"t1": "train"})
    review_all(workspace, {"t1": [[0, 0, 10, 10], [50, 0, 150, 100]]})
    result = crops.run(workspace, "c1", padding=0.0, min_size=32)
    assert (result["crops"], result["skipped_small"]) == (1, 1)


def test_precision_recall_counts():
    truth = {1: [[0, 0, 10, 10], [20, 20, 30, 30]], 2: []}
    detections = {
        1: [[0, 0, 10, 10, 0.9], [50, 50, 60, 60, 0.8], [20, 20, 30, 30, 0.1]],
        2: [[0, 0, 5, 5, 0.9]],
    }
    result = precision_recall(truth, detections, conf=0.25)
    assert (result["true_positive"], result["false_positive"], result["false_negative"]) == (1, 2, 1)
    assert result["recall"] == 0.5
    assert result["precision"] == pytest.approx(1 / 3)


def test_coco_metrics_perfect_and_empty(labelled: Workspace):
    result = dataset.build(labelled, "d1")
    annotation = result["dir"] / "coco" / "test" / "_annotations.coco.json"
    document = read_json(annotation)
    perfect = {
        annotation_item["image_id"]: [
            [
                annotation_item["bbox"][0],
                annotation_item["bbox"][1],
                annotation_item["bbox"][0] + annotation_item["bbox"][2],
                annotation_item["bbox"][1] + annotation_item["bbox"][3],
                0.99,
            ]
        ]
        for annotation_item in document["annotations"]
    }
    assert coco_metrics(annotation, perfect)["AP50"] == pytest.approx(1.0)
    assert coco_metrics(annotation, {})["AP"] == 0.0


def test_low_confidence_model_keeps_its_real_ap(labelled: Workspace, config, monkeypatch):
    """回归测试：训练不足的 RF-DETR 置信度只有 0.01 左右，AP 不能因为评估阈值而被算成接近 0。"""
    result = dataset.build(labelled, "d1")
    split_dir = result["dir"] / "coco" / "test"
    document = read_json(split_dir / "_annotations.coco.json")
    truth = {
        annotation["image_id"]: [
            annotation["bbox"][0],
            annotation["bbox"][1],
            annotation["bbox"][0] + annotation["bbox"][2],
            annotation["bbox"][1] + annotation["bbox"][3],
        ]
        for annotation in document["annotations"]
    }
    ordered = [truth[image["id"]] for image in document["images"]]

    class LowConfidence:
        def __init__(self) -> None:
            self.position = 0

        def predict(self, images, conf):
            output = []
            for _ in images:
                box = [*ordered[self.position], 0.005]
                self.position += 1
                output.append([box] if box[4] >= conf else [])
            return output

        def close(self) -> None:
            pass

    monkeypatch.setattr(evaluate_module, "load_detector", lambda *a: LowConfidence())
    report = evaluate_module.evaluate_model(parse_spec("ultralytics:x.pt"), split_dir, config["evaluate"], "cpu")
    assert report["AP50"] == pytest.approx(1.0)
    # 这个模型的问题要体现在固定阈值的召回上，而不是 AP 上。
    assert report["recall"] == 0.0


def test_model_spec_parsing_keeps_windows_paths():
    spec = parse_spec(r"rfdetr:medium:D:\runs\a\best.pth")
    assert (spec.kind, spec.variant, spec.weights) == ("rfdetr", "medium", r"D:\runs\a\best.pth")
    assert parse_spec(r"ultralytics:D:\runs\a\best.pt").weights == r"D:\runs\a\best.pt"
    assert parse_spec("rfdetr:medium").weights is None
    # 两个都叫 best.pt 的权重缓存不能冲突。
    assert parse_spec("ultralytics:a/best.pt").cache_name != parse_spec("ultralytics:b/best.pt").cache_name
    with pytest.raises(PipelineError):
        parse_spec("rfdetr:huge")
    with pytest.raises(PipelineError):
        parse_spec("yolo11m.pt")


def test_config_file_matches_defaults_and_rejects_typos(tmp_path: Path):
    shipped = Path(__file__).resolve().parent.parent / "config.yaml"
    assert load_config(shipped) == DEFAULTS

    typo = tmp_path / "bad.yaml"
    typo.write_text("extract:\n  fsp: 2\n", encoding="utf-8")
    with pytest.raises(PipelineError, match="extract.fsp"):
        load_config(typo)
