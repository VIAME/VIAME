# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""The MaxN search objective and the fusion merger's label transfer."""

import pytest


def test_maxn_counts_each_class_at_its_busiest_frame():
    from viame.object_trackers.tracker_param_search import _maxn, _maxn_score

    box = (0, 0, 10, 10)
    # Two snapper on frame 0, one of them and a grouper on frame 1
    truth = {0: [box + (1,), box + (2,)], 1: [box + (1,), box + (3,)]}
    labels = {1: "snapper", 2: "snapper", 3: "grouper"}
    tracks = {0: [box + (0.9, 7, {"snapper": 1.0})], 1: [box + (0.9, 7, {"snapper": 1.0})]}

    # One snapper and the grouper are missed: half and all of each class
    assert _maxn(truth, tracks, labels)[:5] == (2, 3, 1.5, 2, 0)
    # Only the grouper, then everything but it
    assert _maxn(truth, tracks, labels, classes={"grouper"})[:5] == (1, 1, 1.0, 1, 0)
    assert _maxn(truth, tracks, labels, ignore={"grouper"})[:5] == (1, 2, 0.5, 1, 0)
    # As one class the groundtruth peaks at two and the tracks at one
    assert _maxn(truth, tracks)[:2] == (1, 2)

    terms = [(2, 3, 1.5, 2, 0, 1, 2, 1.5, 0.5), (0, 1, 0.0, 1, 1, 1, 1, 1.0, 0.0)]
    assert _maxn_score(terms, True) == pytest.approx(0.5)
    assert _maxn_score(terms, False) == pytest.approx(2 / 3)
    assert _maxn_score(terms, True, 'maxn_rel') == pytest.approx(0.5)
    assert _maxn_score(terms, True, 'maxn_pass') == pytest.approx(1 / 3)
    assert _maxn_score(terms, True, 'maxn_frame') == pytest.approx(2 / 3)
    assert _maxn_score(terms, True, 'maxn_frame_recall') == pytest.approx(2.5 / 3)
    assert _maxn_score(terms, True, 'maxn_frame_dist') == pytest.approx(2.5 / 3)
    assert _maxn_score(terms, True, 'maxn_weighted') == pytest.approx(
        2 / 3 * 2 / 3 + 1 / 3 * 0.5)


def test_maxn_frame_terms_judge_where_a_reviewer_is_sent():
    from viame.object_trackers.tracker_param_search import _maxn

    box = (0, 0, 10, 10)
    # Four fish on frames 10 to 12, three of them still there at frame 30
    truth = {f: [box + (i,) for i in range(4)] for f in (10, 11, 12)}
    truth[30] = [box + (i,) for i in range(3)]

    def sent_to(*frames):
        return {f: [box + (0.9, 7, {"object": 1.0})] for f in frames}

    # hits, groundtruth classes, recall, distance as a fraction of the cap
    assert _maxn(truth, sent_to(14), margin=5, distance_cap=50)[5:] == (1, 1, 1.0, 0.04)
    assert _maxn(truth, sent_to(30), margin=5, distance_cap=50)[5:] == (0, 1, 0.75, 0.36)
    assert _maxn(truth, sent_to(200), margin=5, distance_cap=50)[5:] == (0, 1, 0.0, 1.0)
    # The centre of the longest run at the computed peak is where it sends them
    runs = sent_to(8, 9, 10, 11, 12)
    runs[100] = [box + (0.9, 8, {"object": 1.0})]
    assert _maxn(truth, runs, margin=1)[5] == 1
    # Nothing computed is a miss at the full distance
    assert _maxn(truth, {}, margin=5)[5:] == (0, 1, 0.0, 1.0)


def test_maxn_passes_only_near_the_busiest_frame():
    from viame.object_trackers.tracker_param_search import _maxn

    box = (0, 0, 10, 10)
    truth = {10: [box + (1,), box + (2,)], 50: [box + (1,)]}

    def tracks_at(frame):
        return {frame: [box + (0.9, 7, {"object": 1.0}), box + (0.9, 8, {"object": 1.0})]}

    assert _maxn(truth, tracks_at(12), margin=5)[4] == 1
    # The right count a long way from where the groundtruth peaks
    assert _maxn(truth, tracks_at(50), margin=5)[4] == 0
    # Five where there are four is outside a fifth; five for five is not
    four = {0: [box + (i,) for i in range(4)]}
    five = {0: [box + (0.9, i, {"object": 1.0}) for i in range(5)]}
    assert _maxn(four, five)[4] == 0
    assert _maxn({0: four[0] + [box + (9,)]}, five)[4] == 1


def test_maxn_fills_gaps_and_votes_one_label_per_track():
    from viame.object_trackers.tracker_param_search import _maxn

    box = (0, 0, 10, 10)
    truth = {1: [box + (1,), box + (2,)]}
    labels = {1: "snapper", 2: "snapper"}
    # Track 7 has no state on frame 1 but spans it; its weak state says grouper
    tracks = {
        0: [box + (0.9, 7, {"snapper": 1.0})],
        1: [box + (0.8, 8, {"snapper": 1.0})],
        2: [box + (0.2, 7, {"grouper": 1.0})],
    }

    assert _maxn(truth, tracks, labels)[:2] == (0, 2)
    # A whole distribution is averaged: two weak grouper leanings lose to one
    # sure snapper, and an ignored name never wins while another has a say
    mixed = {
        0: [box + (0.9, 7, {"snapper": 0.9, "grouper": 0.1})],
        1: [box + (0.8, 8, {"snapper": 1.0}),
            box + (0.5, 7, {"grouper": 0.6, "snapper": 0.4})],
        2: [box + (0.5, 7, {"unknown": 0.9, "grouper": 0.1})],
    }
    assert _maxn(truth, mixed, labels)[:2] == (0, 2)
    assert _maxn(truth, mixed, labels, ignore={"unknown"})[:2] == (0, 2)
    # Below the threshold track 7 is only its first state and misses frame 1
    assert _maxn(truth, tracks, labels, confidence_threshold=0.5)[:2] == (1, 2)


def _merger(**settings):
    from viame.classifiers.merge_detections_nms_fusion import MergeDetectionsNMSFusion

    merger = MergeDetectionsNMSFusion()
    cfg = merger.get_configuration()
    base = dict(fusion_type="wbf", iou_thr=0.5, fusion_weights="[1, 1]")
    for key, value in dict(base, **settings).items():
        cfg.set_value(key, str(value))
    merger.set_configuration(cfg)
    return merger


def _detections(*rows):
    from viame.types import (
        BoundingBoxD, DetectedObject, DetectedObjectSet, DetectedObjectType,
    )

    out = DetectedObjectSet()
    for x, name, score in rows:
        out.add(DetectedObject(BoundingBoxD(x, 0, x + 100, 100), score,
                               DetectedObjectType(name, score)))
    return out


def test_label_transfer_names_fused_boxes_from_one_detector():
    pytest.importorskip("ensemble_boxes")

    classifier = _detections((0, "snapper", 0.6), (300, "grouper", 0.5))
    # The other detector says fish, sees the first box and one of its own
    other = _detections((4, "fish", 0.9), (600, "fish", 0.8))

    fused = _merger(label_model=1, label_fallback="unknown").merge(
        [classifier, other])
    names = sorted((round(d.bounding_box.min_x(), -2),
                    d.type.get_most_likely_class()) for d in fused)

    # One box per object, differing labels fused, the lone fish kept
    assert names == [(0, "snapper"), (300, "grouper"), (600, "fish")]


def test_label_transfer_is_rejected_for_proben():
    with pytest.raises(ValueError):
        _merger(label_model=1, fusion_type="proben")
