import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from src.analysis import (msd_curve, population_over_time, population_summary,
                          step_speeds, summarize_tracks)
from src.evaluation import evaluate, match_frame, prf
from src.io_utils import load_uploaded_files, natural_key


def rows_for(track_id=1, parent_id=0, positions=((0, 0), (3, 4), (6, 8))):
    return [{"track_id": track_id, "parent_id": parent_id, "frame": i,
             "label": 1, "y": float(y), "x": float(x), "area": 300}
            for i, (y, x) in enumerate(positions)]


def test_track_summary_metrics():
    summary = summarize_tracks(rows_for())[0]
    assert summary["duration_frames"] == 3
    assert summary["path_length_px"] == 10.0
    assert summary["displacement_px"] == 10.0
    assert summary["mean_speed_px_per_frame"] == 5.0
    assert summary["straightness"] == 1.0


def test_track_summary_calibration():
    summary = summarize_tracks(rows_for(), pixel_size_um=0.5,
                               frame_interval_min=2.0)[0]
    assert summary["mean_speed_um_per_min"] == 1.25
    assert summary["path_length_um"] == 5.0


def test_population_over_time():
    rows = rows_for() + rows_for(track_id=2)
    counts = population_over_time(rows, 3)
    assert [c["cells"] for c in counts] == [2, 2, 2]


def test_msd_curve_values():
    msd = msd_curve(rows_for(), max_lag=2)
    assert msd[0]["msd_px2"] == 25.0
    assert msd[1]["msd_px2"] == 100.0


def test_step_speeds():
    assert step_speeds(rows_for()) == [5.0, 5.0]


def test_population_summary_counts():
    summary = population_summary(rows_for(), [{"frame": 1}], 3)
    assert summary["n_tracks"] == 1
    assert summary["n_divisions"] == 1
    assert summary["cells_first_frame"] == 1


def png_bytes(value=120, size=32):
    buffer = io.BytesIO()
    Image.fromarray(np.full((size, size), value, dtype=np.uint8)).save(
        buffer, "PNG")
    return buffer.getvalue()


def test_natural_sort_order():
    names = ["frame10.png", "frame2.png", "frame1.png"]
    assert sorted(names, key=natural_key) == \
        ["frame1.png", "frame2.png", "frame10.png"]


def test_load_multiple_png_frames_sorted():
    files = [("f10.png", png_bytes(10)), ("f2.png", png_bytes(2)),
             ("f1.png", png_bytes(1))]
    frames = load_uploaded_files(files)
    assert [int(f[0, 0]) for f in frames] == [1, 2, 10]


def test_load_zip_frames():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("b2.png", png_bytes(2))
        archive.writestr("b1.png", png_bytes(1))
    frames = load_uploaded_files([("seq.zip", buffer.getvalue())])
    assert len(frames) == 2 and int(frames[0][0, 0]) == 1


def test_load_multipage_tiff():
    import tifffile
    buffer = io.BytesIO()
    tifffile.imwrite(buffer, np.zeros((4, 32, 32), dtype=np.uint16))
    frames = load_uploaded_files([("seq.tif", buffer.getvalue())])
    assert len(frames) == 4


def test_single_frame_rejected():
    with pytest.raises(ValueError):
        load_uploaded_files([("f1.png", png_bytes())])


def test_mismatched_sizes_rejected():
    with pytest.raises(ValueError):
        load_uploaded_files([("a.png", png_bytes(size=32)),
                             ("b.png", png_bytes(size=48))])


def test_unsupported_type_rejected():
    with pytest.raises(ValueError):
        load_uploaded_files([("a.txt", b"hello"), ("b.txt", b"world")])


def test_prf_values():
    result = prf(tp=8, fp=2, fn=2)
    assert result["precision"] == 0.8
    assert result["recall"] == 0.8
    assert result["f1"] == 0.8
    assert prf(0, 0, 0)["f1"] == 0.0


def test_match_frame_overlap_one_to_one():
    pred = np.zeros((20, 20), dtype=np.int32)
    pred[2:10, 2:10] = 1
    pred[2:10, 12:18] = 2
    gt = np.zeros((20, 20), dtype=np.int32)
    gt[4:7, 4:7] = 5
    gt[4:7, 13:16] = 6
    assert match_frame(pred, gt) == {1: 5, 2: 6}


def test_evaluate_perfect_tracking():
    label_images = []
    for _ in range(3):
        labels = np.zeros((30, 30), dtype=np.int32)
        labels[5:12, 5:12] = 1
        label_images.append(labels)
    rows = rows_for(positions=((8, 8), (8, 8), (8, 8)))
    gt_tracks = {1: {"start": 0, "end": 2, "parent": 0}}
    result = evaluate(label_images, label_images, rows, [], gt_tracks)
    assert result["detection"]["f1"] == 1.0
    assert result["links"]["f1"] == 1.0
    assert result["mostly_tracked_share"] == 1.0
