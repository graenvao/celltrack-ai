"""Classical segmentation of fluorescent nuclei in a single frame.

Pipeline: background subtraction with a wide Gaussian, light smoothing,
thresholding, hole filling, small-object removal, and distance-transform
watershed to split touching nuclei. This is classical computer vision,
not a neural network.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import label as cc_label
from skimage.measure import regionprops
from skimage.morphology import disk, opening
from skimage.segmentation import watershed


@dataclass
class SegParams:
    blur_sigma: float = 1.0
    background_sigma: float = 15.0
    threshold_method: str = "otsu"  # "otsu" or "percentile"
    threshold_percentile: float = 90.0
    # Multiply the Otsu threshold by this factor. Values above 1 keep only
    # brighter cores, which helps when background fluorescence is uneven.
    threshold_factor: float = 0.16
    min_area: int = 70
    # Pre-watershed small-object filter, kept separate from min_area
    # so small bright daughters survive to the watershed while noise
    # specks are removed before marker placement.
    small_object_min_area: int = 23
    max_area: int = 20000
    min_peak_distance: int = 10
    max_eccentricity: float = 0.99
    use_watershed: bool = True


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image array to a 2D float32 grayscale array."""
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            rgb = arr[..., :3].astype(np.float32)
            arr = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        else:
            arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D frame, got shape {arr.shape}")
    return arr.astype(np.float32)


def normalize(image: np.ndarray) -> np.ndarray:
    """Clip to the 1st-99.5th percentile range and scale to 0-1."""
    lo, hi = np.percentile(image, [1.0, 99.5])
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def segment_frame(image: np.ndarray, params: SegParams | None = None,
                  frame_index: int = 0, return_markers: bool = False):
    """Segment one frame. Returns (label image int32, detection dicts).

    With return_markers, also returns the watershed marker coords
    (N x 2 array) used to seed the watershed, for marker-coverage
    diagnostics.
    """
    p = params or SegParams()
    gray = to_grayscale(image)
    norm = normalize(gray)

    if p.background_sigma and p.background_sigma > 0:
        background = gaussian(norm, sigma=p.background_sigma, truncate=2.0,
                              mode="nearest")
        corrected = np.clip(norm - background, 0.0, None)
    else:
        corrected = norm
    smooth = gaussian(corrected, sigma=p.blur_sigma, mode="nearest") \
        if p.blur_sigma > 0 else corrected

    empty = (np.zeros(gray.shape, dtype=np.int32), [])
    if float(smooth.max()) <= 0:
        return empty + (np.zeros((0, 2), dtype=int),) \
            if return_markers else empty

    if p.threshold_method == "percentile":
        thr = float(np.percentile(smooth, p.threshold_percentile))
    elif p.threshold_method == "otsu":
        thr = float(threshold_otsu(smooth)) * p.threshold_factor
    else:
        raise ValueError(f"Unknown threshold method: {p.threshold_method}")
    mask = smooth > thr
    if not mask.any():
        return empty + (np.zeros((0, 2), dtype=int),) \
            if return_markers else empty

    mask = ndi.binary_fill_holes(mask)
    mask = opening(mask, disk(1))
    small = cc_label(mask)
    sizes = np.bincount(small.ravel())
    mask = mask & (sizes[small] >= max(8, p.small_object_min_area))
    if not mask.any():
        return empty + (np.zeros((0, 2), dtype=int),) \
            if return_markers else empty

    coords = np.zeros((0, 2), dtype=int)
    if p.use_watershed:
        distance = ndi.distance_transform_edt(mask)
        coords = peak_local_max(distance, min_distance=p.min_peak_distance,
                                labels=mask, exclude_border=False)
        if len(coords) == 0:
            labels = cc_label(mask)
        else:
            markers = np.zeros(mask.shape, dtype=np.int32)
            markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
            labels = watershed(-distance, markers, mask=mask)
    else:
        labels = cc_label(mask)

    detections: list[dict] = []
    # Relabel through one lookup table. Scanning the full image once
    # per accepted nucleus is O(pixels * nuclei) and dominates dense
    # frames; the lookup preserves labels and detection order exactly.
    lookup = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    next_label = 1
    for region in regionprops(labels, intensity_image=norm):
        if region.area < p.min_area or region.area > p.max_area:
            continue
        if region.eccentricity > p.max_eccentricity:
            continue
        y, x = region.centroid
        minr, minc, maxr, maxc = region.bbox
        try:
            equivalent_diameter = region.equivalent_diameter_area
        except AttributeError:
            equivalent_diameter = region.equivalent_diameter
        detections.append({
            "frame": int(frame_index),
            "label": int(next_label),
            "y": float(y),
            "x": float(x),
            "area": int(region.area),
            "mean_intensity": float(region.intensity_mean),
            "eccentricity": float(region.eccentricity),
            "equivalent_diameter": float(equivalent_diameter),
            "bbox_min_row": int(minr), "bbox_min_col": int(minc),
            "bbox_max_row": int(maxr), "bbox_max_col": int(maxc),
        })
        lookup[region.label] = next_label
        next_label += 1
    if return_markers:
        return lookup[labels], detections, coords
    return lookup[labels], detections


def segment_sequence(frames, params: SegParams | None = None,
                     keep_labels: bool = True):
    """Segment a sequence frame by frame to bound memory use.

    Returns (detections_by_frame, label_images or None).
    """
    detections_by_frame: list[list[dict]] = []
    label_images: list[np.ndarray] | None = [] if keep_labels else None
    for i, frame in enumerate(frames):
        labels, detections = segment_frame(frame, params, frame_index=i)
        detections_by_frame.append(detections)
        if keep_labels:
            label_images.append(labels)
    return detections_by_frame, label_images
