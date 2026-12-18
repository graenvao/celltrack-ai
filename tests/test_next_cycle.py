"""Regression tests for the 2026-12-19 next-cycle upgrade."""
import numpy as np

from src.diagnostics import _geometry_failures, marker_coverage
from src.segmentation import SegParams, segment_frame
from src.tracking import Track, TrackParams, division_geometry, \
    track_detections


def det(frame, label, y, x, area=300, intensity=0.5, ecc=0.5):
    return {"frame": frame, "label": label, "y": float(y), "x": float(x),
            "area": area, "mean_intensity": intensity, "eccentricity": ecc}


def parent_track(length=5, area=400):
    return Track(track_id=1, points=[
        det(f, 1, 100, 100, area=area) for f in range(length)])


def test_shared_geometry_matches_diagnostics():
    parent = parent_track()
    a, b = det(5, 1, 90, 80), det(5, 2, 110, 125)
    geometry = division_geometry(parent, a, b, TrackParams())
    from src.tracking import Tracker
    assert _geometry_failures(Tracker(), parent, a, b) == \
        geometry["failures"]


def test_single_gate_distance_relaxation_needs_score():
    parent = parent_track()
    # One daughter 48px away (strict gate 45, relaxed 50), other near.
    a, b = det(5, 1, 100, 148, area=260), det(5, 2, 100, 112, area=260)
    geometry = division_geometry(parent, a, b, TrackParams())
    assert geometry["failures"] == ["daughter_1_distance"]
    assert geometry["relaxable"]


def test_two_gate_failures_not_relaxable():
    parent = parent_track()
    a = det(5, 1, 100, 160, area=260)   # distance fails beyond relaxed
    b = det(5, 2, 100, 112, area=260)
    geometry = division_geometry(parent, a, b, TrackParams())
    assert not geometry["relaxable"]


def test_close_daughters_need_small_combined_area():
    parent = parent_track(area=700)
    # Separation ratio ~0.61 with combined ratio 0.59: relaxable.
    a, b = det(5, 1, 100, 91, area=208), det(5, 2, 100, 109, area=205)
    geometry = division_geometry(parent, a, b, TrackParams())
    assert geometry["failures"] == ["daughter_separation"]
    assert geometry["relaxable"]
    # Same separation but full-size daughters: split fragments.
    a2, b2 = det(5, 1, 100, 91, area=500), det(5, 2, 100, 109, area=490)
    geometry2 = division_geometry(parent, a2, b2, TrackParams())
    assert not geometry2["relaxable"]


def test_relaxed_parent_length_one_frame():
    frames = [[det(0, 1, 100, 100, area=400)],
              [det(1, 1, 92, 88, area=260), det(1, 2, 108, 112, area=255)],
              [det(2, 1, 90, 86, area=260), det(2, 2, 110, 114, area=255)],
              [det(3, 1, 88, 84, area=260), det(3, 2, 112, 116, area=255)],
              [det(4, 1, 86, 82, area=260), det(4, 2, 114, 118, area=255)]]
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1


def test_separate_small_object_filter():
    # A small bright blob survives prefilter but is below min_area.
    img = np.zeros((120, 120), dtype=np.uint16)
    img[55:65, 55:65] = 2000
    _, dets = segment_frame(img, SegParams(min_area=70,
                                           small_object_min_area=23))
    assert dets == [] or dets[0]["area"] >= 70
    _, dets2 = segment_frame(img, SegParams(min_area=30,
                                            small_object_min_area=23))
    assert len(dets2) == 1


def test_marker_coverage_counts_gt_cells():
    img = np.zeros((120, 120), dtype=np.uint16)
    img[30:55, 30:55] = 2000
    img[70:95, 70:95] = 2000
    gt = np.zeros((120, 120), dtype=np.int32)
    gt[35:50, 35:50] = 1
    gt[75:90, 75:90] = 2
    result = marker_coverage([img], [gt])
    assert result["gt_cells"] == 2
    assert result["covered"] == 2
    assert result["coverage"] == 1.0
