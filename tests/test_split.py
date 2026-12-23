from collections import Counter

from personlabel.split import assign_scenes

RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}


def test_three_scenes_fill_every_split():
    result = assign_scenes({"a": 100, "b": 100, "c": 100}, {}, RATIOS, seed=1)
    assert sorted(result.values()) == ["test", "train", "val"]


def test_largest_scene_goes_to_train_and_smallest_to_test():
    result = assign_scenes({"big": 1000, "mid": 100, "small": 10}, {}, RATIOS, seed=1)
    assert result == {"big": "train", "mid": "val", "small": "test"}


def test_too_few_scenes_prefer_train_then_val():
    assert assign_scenes({"a": 5}, {}, RATIOS, seed=1) == {"a": "train"}
    assert sorted(assign_scenes({"a": 5, "b": 5}, {}, RATIOS, seed=1).values()) == ["train", "val"]


def test_existing_assignments_never_move():
    first = assign_scenes({f"s{i}": 100 for i in range(5)}, {}, RATIOS, seed=1)
    grown = {f"s{i}": 100 for i in range(50)}
    second = assign_scenes(grown, first, RATIOS, seed=1)
    assert {scene: second[scene] for scene in first} == first


def test_later_scenes_can_fill_a_split_left_empty():
    first = assign_scenes({"a": 100, "b": 100}, {}, RATIOS, seed=1)
    second = assign_scenes({"a": 100, "b": 100, "c": 50}, first, RATIOS, seed=1)
    assert second["c"] == "test"


def test_many_scenes_approach_the_target_ratio():
    sizes = {f"s{i}": 100 for i in range(100)}
    counts = Counter(assign_scenes(sizes, {}, RATIOS, seed=3).values())
    assert abs(counts["train"] - 70) <= 2
    assert abs(counts["val"] - 20) <= 2
    assert abs(counts["test"] - 10) <= 2


def test_zero_ratio_split_stays_empty():
    result = assign_scenes({f"s{i}": 10 for i in range(10)}, {}, {"train": 0.8, "val": 0.2, "test": 0}, seed=1)
    assert "test" not in result.values()


def test_seed_makes_assignment_reproducible():
    sizes = {f"s{i}": 10 for i in range(20)}
    assert assign_scenes(sizes, {}, RATIOS, seed=5) == assign_scenes(sizes, {}, RATIOS, seed=5)
