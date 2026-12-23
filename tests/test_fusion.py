from personlabel.fusion import box_uncertainty, build_queue, frame_priority, fuse


def test_agreeing_boxes_merge_with_both_sources():
    boxes = fuse({"a": [[0, 0, 100, 200, 0.9]], "b": [[2, 2, 102, 202, 0.7]]}, 0.55)
    assert len(boxes) == 1
    assert boxes[0]["sources"] == {"a": 0.9, "b": 0.7}
    assert boxes[0]["score"] == 0.8
    # 融合坐标按分数加权，应该更靠近高分框。
    assert 0.8 < boxes[0]["bbox"][0] < 1.0


def test_same_model_neighbours_are_never_merged():
    # 两个相邻的人 IoU 很高，来自同一模型时不能融合成一个。
    a = [[0, 0, 100, 200, 0.9], [10, 0, 110, 200, 0.8]]
    boxes = fuse({"a": a, "b": []}, 0.55)
    assert len(boxes) == 2


def test_each_model_matches_its_own_neighbour_in_a_crowd():
    a = [[0, 0, 100, 200, 0.9], [60, 0, 160, 200, 0.85]]
    b = [[1, 0, 101, 200, 0.8], [61, 0, 161, 200, 0.75]]
    boxes = fuse({"a": a, "b": b}, 0.55)
    assert len(boxes) == 2
    assert all(set(box["sources"]) == {"a", "b"} for box in boxes)


def test_single_source_box_scores_low_and_uncertain():
    boxes = fuse({"a": [[0, 0, 100, 200, 0.9]], "b": []}, 0.55)
    assert boxes[0]["score"] == 0.45
    assert boxes[0]["uncertainty"] >= 0.9


def test_confident_agreement_is_low_uncertainty():
    boxes = fuse({"a": [[0, 0, 100, 200, 0.95]], "b": [[0, 0, 100, 200, 0.95]]}, 0.55)
    assert boxes[0]["uncertainty"] <= 0.11


def test_uncertainty_signals():
    # 单模型没有分歧，只看分数是否接近 0.5。
    assert box_uncertainty([0.5], 1, None) == 1.0
    assert round(box_uncertainty([0.95], 1, None), 2) == 0.10
    # 分数都高但定位差得远，也要优先看。
    assert round(box_uncertainty([0.95, 0.95], 2, 0.56), 2) == 0.44


def test_frame_priority_ranks_disagreement_above_agreement():
    agreed = fuse({"a": [[0, 0, 100, 200, 0.95]], "b": [[0, 0, 100, 200, 0.93]]}, 0.55)
    disputed = fuse({"a": [[0, 0, 100, 200, 0.9]], "b": []}, 0.55)
    assert frame_priority(disputed) > frame_priority(agreed)
    assert frame_priority([]) == 0.0


def test_queue_contains_every_frame_once_and_mixes_random_early():
    priorities = {f"f{i:03d}": i / 100 for i in range(100)}
    queue = build_queue(priorities, 0.1, seed=1)
    ids = [frame_id for frame_id, _ in queue]
    assert sorted(ids) == sorted(priorities)
    assert sum(1 for _, reason in queue if reason == "random") == 10
    # 只复核前 30 帧时，也应该已经包含随机帧。
    assert any(reason == "random" for _, reason in queue[:30])
    # 非随机部分严格按优先级从高到低。
    ranked = [priorities[frame_id] for frame_id, reason in queue if reason == "uncertain"]
    assert ranked == sorted(ranked, reverse=True)


def test_queue_is_deterministic_and_handles_zero_fraction():
    priorities = {f"f{i}": i / 10 for i in range(10)}
    assert build_queue(priorities, 0.2, seed=7) == build_queue(priorities, 0.2, seed=7)
    assert all(reason == "uncertain" for _, reason in build_queue(priorities, 0.0, seed=7))
