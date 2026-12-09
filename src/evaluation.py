"""Transparent evaluation against Cell Tracking Challenge ground truth.

These are plainly defined detection, link and division scores computed by
this project. They are NOT the official CTC TRA or SEG measures.

Definitions:
- Detection match: in one frame, a predicted mask and a ground-truth
  marker match if the marker overlaps the predicted mask. Matching is
  one-to-one, greedy by overlap pixel count, largest first.
- Detection precision/recall/F1 come from matched, unmatched predicted
  and unmatched ground-truth detections over all frames.
- Link: a pair of detections in consecutive frames belonging to one
  track. A predicted link is correct if both ends match ground-truth
  detections that are linked in the ground truth. Ground-truth links
  whose end detections were both matched count in the denominator of
  recall only through the standard TP/FN count over all GT links.
- Division: a ground-truth division is a parent track whose ID is listed
  as parent of two child tracks. A predicted division matches if the
  parent maps to the same GT track and the two children map to the two
  GT child tracks.
- Fragmentation: for each GT track, how many distinct predicted track
  IDs cover its matched detections. Mostly tracked: share of GT tracks
  where one predicted ID covers at least 80 percent of the GT track's
  frames.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) \
        if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4)}


def match_frame(pred_labels: np.ndarray, gt_labels: np.ndarray) -> dict[int, int]:
    """Return {predicted label: gt label} one-to-one matches for a frame."""
    both = (pred_labels > 0) & (gt_labels > 0)
    if not both.any():
        return {}
    pairs = np.stack([pred_labels[both], gt_labels[both]], axis=1)
    counts = Counter(map(tuple, pairs.tolist()))
    matches: dict[int, int] = {}
    used_gt: set[int] = set()
    for (pred, gt), _ in sorted(counts.items(), key=lambda kv: -kv[1]):
        if pred in matches or gt in used_gt:
            continue
        matches[int(pred)] = int(gt)
        used_gt.add(int(gt))
    return matches


def evaluate(pred_label_images, gt_label_images, pred_rows, divisions,
             gt_tracks: dict[int, dict]) -> dict:
    """gt_tracks: {gt_id: {start, end, parent}} from man_track.txt."""
    n_frames = len(gt_label_images)
    mapping: dict[tuple[int, int], int] = {}   # (frame, pred label) -> gt id
    det_tp = det_fp = det_fn = 0
    for frame in range(n_frames):
        pred = pred_label_images[frame]
        gt = gt_label_images[frame]
        matches = match_frame(pred, gt)
        for pred_label, gt_id in matches.items():
            mapping[(frame, pred_label)] = gt_id
        n_pred = len(np.unique(pred)) - (1 if (pred == 0).any() else 0)
        n_gt = len(np.unique(gt)) - (1 if (gt == 0).any() else 0)
        det_tp += len(matches)
        det_fp += n_pred - len(matches)
        det_fn += n_gt - len(matches)

    # Predicted links between consecutive frames, expressed in GT ids.
    by_track: dict[int, list[dict]] = defaultdict(list)
    for row in pred_rows:
        by_track[row["track_id"]].append(row)
    pred_links_gt: set[tuple[int, int, int]] = set()  # (frame, gt_a, gt_b)
    n_pred_links = 0
    for points in by_track.values():
        points.sort(key=lambda r: r["frame"])
        for a, b in zip(points, points[1:]):
            if b["frame"] - a["frame"] != 1:
                continue
            n_pred_links += 1
            ga = mapping.get((a["frame"], a["label"]))
            gb = mapping.get((b["frame"], b["label"]))
            if ga is not None and gb is not None:
                pred_links_gt.add((a["frame"], ga, gb))

    gt_links: set[tuple[int, int, int]] = set()
    for gt_id, info in gt_tracks.items():
        for frame in range(info["start"], info["end"]):
            gt_links.add((frame, gt_id, gt_id))
    link_tp = len(pred_links_gt & gt_links)
    link_fp = n_pred_links - link_tp
    link_fn = len(gt_links) - link_tp

    # Divisions.
    gt_children: dict[int, list[int]] = defaultdict(list)
    for gt_id, info in gt_tracks.items():
        if info["parent"]:
            gt_children[info["parent"]].append(gt_id)
    gt_divisions = {parent: tuple(sorted(kids))
                    for parent, kids in gt_children.items() if len(kids) >= 2}
    track_first = {tid: min(points, key=lambda r: r["frame"])
                   for tid, points in by_track.items()}
    track_last = {tid: max(points, key=lambda r: r["frame"])
                  for tid, points in by_track.items()}
    div_tp = 0
    matched_gt_parents: set[int] = set()
    for division in divisions:
        parent_row = track_last.get(division["parent_id"])
        if parent_row is None:
            continue
        gt_parent = mapping.get((parent_row["frame"], parent_row["label"]))
        gt_kids = []
        for child_id in division["child_ids"]:
            row = track_first.get(child_id)
            gt_kids.append(mapping.get((row["frame"], row["label"]))
                           if row else None)
        if gt_parent in gt_divisions and \
                tuple(sorted(k for k in gt_kids if k is not None)) \
                == gt_divisions[gt_parent] and \
                gt_parent not in matched_gt_parents:
            div_tp += 1
            matched_gt_parents.add(gt_parent)

    # Fragmentation and mostly-tracked share.
    coverage: dict[int, Counter] = defaultdict(Counter)
    for row in pred_rows:
        gt_id = mapping.get((row["frame"], row["label"]))
        if gt_id is not None:
            coverage[gt_id][row["track_id"]] += 1
    fragments = []
    mostly = 0
    for gt_id, info in gt_tracks.items():
        length = info["end"] - info["start"] + 1
        counter = coverage.get(gt_id, Counter())
        fragments.append(len(counter))
        if counter and max(counter.values()) >= 0.8 * length:
            mostly += 1

    return {
        "frames": n_frames,
        "detection": prf(det_tp, det_fp, det_fn),
        "links": prf(link_tp, link_fp, link_fn),
        "divisions": prf(div_tp, len(divisions) - div_tp,
                         len(gt_divisions) - div_tp),
        "gt_tracks": len(gt_tracks),
        "mean_fragments_per_gt_track": round(float(np.mean(fragments)), 3)
        if fragments else 0.0,
        "mostly_tracked_share": round(mostly / len(gt_tracks), 4)
        if gt_tracks else 0.0,
    }
