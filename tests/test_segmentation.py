import numpy as np
import pytest

from src.segmentation import SegParams, normalize, segment_frame, to_grayscale
from src.synthetic import make_synthetic_sequence


def blob_image(centers, size=160, radius=11):
    yy, xx = np.mgrid[0:size, 0:size]
    image = np.full((size, size), 100.0)
    for y, x in centers:
        image += 3000 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2)
                                / (2 * (radius / 1.7) ** 2))
    return image.astype(np.uint16)


def test_single_blob_detected():
    labels, dets = segment_frame(blob_image([(80, 80)]))
    assert len(dets) == 1
    assert abs(dets[0]["y"] - 80) < 2 and abs(dets[0]["x"] - 80) < 2
    assert dets[0]["area"] > 110


def test_two_separate_blobs():
    _, dets = segment_frame(blob_image([(45, 45), (115, 115)]))
    assert len(dets) == 2


def test_touching_blobs_split_by_watershed():
    _, dets = segment_frame(blob_image([(80, 68), (80, 92)]))
    assert len(dets) == 2


def test_blank_frame_no_detections():
    labels, dets = segment_frame(np.zeros((100, 100), dtype=np.uint16))
    assert dets == [] and labels.max() == 0


def test_min_area_filters_small_objects():
    _, dets = segment_frame(blob_image([(80, 80)], radius=5),
                            SegParams(min_area=400))
    assert dets == []


def test_detection_fields_present():
    _, dets = segment_frame(blob_image([(80, 80)]), frame_index=3)
    det = dets[0]
    for key in ("frame", "label", "y", "x", "area", "mean_intensity",
                "eccentricity", "equivalent_diameter", "bbox_min_row",
                "bbox_max_col"):
        assert key in det
    assert det["frame"] == 3


def test_rgb_input_converted():
    gray = blob_image([(80, 80)])
    rgb = np.stack([gray, gray, gray], axis=-1)
    assert to_grayscale(rgb).shape == gray.shape
    _, dets = segment_frame(rgb)
    assert len(dets) == 1


def test_normalize_range():
    out = normalize(np.array([[0.0, 50.0], [100.0, 1000.0]], dtype=np.float32))
    assert out.min() >= 0 and out.max() <= 1


def test_bad_threshold_method_raises():
    with pytest.raises(ValueError):
        segment_frame(blob_image([(80, 80)]),
                      SegParams(threshold_method="nope"))


def test_percentile_threshold_method():
    _, dets = segment_frame(blob_image([(80, 80)]),
                            SegParams(threshold_method="percentile",
                                      threshold_percentile=97))
    assert len(dets) >= 1


def test_synthetic_sequence_shape_and_determinism():
    a = make_synthetic_sequence()
    b = make_synthetic_sequence()
    assert a.shape == (30, 256, 256)
    assert np.array_equal(a, b)


def test_relabelled_masks_match_detection_areas():
    labels, dets = segment_frame(blob_image([(45, 45), (115, 115)]))
    assert [d["label"] for d in dets] == [1, 2]
    for det in dets:
        assert int((labels == det["label"]).sum()) == det["area"]
    assert sorted(int(v) for v in np.unique(labels)) == [0, 1, 2]


def test_synthetic_demo_pipeline_counts():
    from src.segmentation import segment_sequence
    from src.tracking import track_detections
    dets, _ = segment_sequence(make_synthetic_sequence())
    counts = [len(d) for d in dets]
    assert counts[0] == 8 and counts[-1] == 10
    tracker = track_detections(dets)
    assert len(tracker.divisions) == 2
    assert [d["frame"] for d in tracker.divisions] == [12, 20]
