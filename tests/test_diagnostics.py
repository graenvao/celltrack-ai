import numpy as np
import pytest

from scripts.diagnose_divisions import parse_args
from src.diagnostics import InstrumentedTracker, build_division_funnel


def det(frame, label, y, x, area=400):
    return {"frame": frame, "label": label, "y": float(y), "x": float(x),
            "area": area, "mean_intensity": 0.5, "eccentricity": 0.5}


def test_funnel_classifies_true_division():
    frames = [[det(f, 1, 100, 100)] for f in range(5)]
    for f in range(5, 8):
        frames.append([det(f, 1, 92, 96, area=240),
                       det(f, 2, 108, 105, area=230)])
    tracker = InstrumentedTracker().run(frames)
    pred_labels = []
    gt_labels = []
    for f in range(8):
        pred = np.zeros((160, 160), dtype=np.int32)
        gt = np.zeros((160, 160), dtype=np.int32)
        if f < 5:
            pred[95:106, 95:106] = 1
            gt[95:106, 95:106] = 1
        else:
            pred[87:98, 91:102] = 1
            pred[103:114, 100:111] = 2
            gt[87:98, 91:102] = 2
            gt[103:114, 100:111] = 3
        pred_labels.append(pred)
        gt_labels.append(gt)
    gt_tracks = {
        1: {"start": 0, "end": 4, "parent": 0},
        2: {"start": 5, "end": 7, "parent": 1},
        3: {"start": 5, "end": 7, "parent": 1},
    }
    report = build_division_funnel(
        tracker, frames, pred_labels, gt_labels, gt_tracks)
    assert report["stage_counts"]["evaluation_match"] == 1
    assert report["validation"]["classified_false_negatives"] == 0
    assert report["validation"]["classified_false_positives"] == 0


def test_diagnostic_held_out_requires_opt_in():
    assert parse_args([]).sequence == "01"
    with pytest.raises(SystemExit):
        parse_args(["--sequence", "02"])
    assert parse_args(
        ["--sequence", "02", "--include-held-out"]).sequence == "02"
