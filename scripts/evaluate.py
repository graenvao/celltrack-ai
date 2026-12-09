"""Evaluate CellTrack AI on the Cell Tracking Challenge Fluo-N2DL-HeLa
training data.

Defaults were tuned on sequence 01 only. Sequence 02 is reported with the
same defaults and is held out from tuning, although it has been
evaluated in earlier passes. Scores use the plain definitions
in src/evaluation.py. They are not official CTC TRA or SEG scores.

Usage: python scripts/evaluate.py [path-to-Fluo-N2DL-HeLa]
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import evaluate
from src.segmentation import SegParams, segment_sequence
from src.tracking import TrackParams, track_detections


def load_sequence(root: Path, sequence: str):
    frame_dir = root / sequence
    gt_dir = root / f"{sequence}_GT" / "TRA"
    frames = [tifffile.imread(p) for p in sorted(frame_dir.glob("t*.tif"))]
    gt_labels = [tifffile.imread(p)
                 for p in sorted(gt_dir.glob("man_track*.tif"))]
    gt_tracks = {}
    for line in (gt_dir / "man_track.txt").read_text().splitlines():
        if not line.strip():
            continue
        track_id, start, end, parent = (int(v) for v in line.split())
        gt_tracks[track_id] = {"start": start, "end": end, "parent": parent}
    assert len(frames) == len(gt_labels), (len(frames), len(gt_labels))
    return frames, gt_labels, gt_tracks


def run(root: Path) -> dict:
    seg_params, track_params = SegParams(), TrackParams()
    results = {
        "dataset": "Cell Tracking Challenge Fluo-N2DL-HeLa training data",
        "segmentation_params": asdict(seg_params),
        "tracking_params": asdict(track_params),
        "note": "Defaults tuned on sequence 01 only. Sequence 02 uses the "
                "same defaults and is held out from tuning, although it "
                "has been evaluated in earlier passes. Scores are "
                "the plain definitions in src/evaluation.py, not official "
                "CTC TRA or SEG scores.",
        "sequences": {},
    }
    for sequence, role in (("01", "tuning"), ("02", "held_out")):
        frames, gt_labels, gt_tracks = load_sequence(root, sequence)
        start = time.time()
        detections, label_images = segment_sequence(frames, seg_params)
        tracker = track_detections(detections, track_params)
        runtime = time.time() - start
        metrics = evaluate(label_images, gt_labels, tracker.rows(),
                           tracker.divisions, gt_tracks)
        metrics.update({
            "role": role,
            "image_shape": list(frames[0].shape),
            "predicted_tracks": len(tracker.tracks),
            "predicted_divisions": len(tracker.divisions),
            "runtime_seconds": round(runtime, 1),
        })
        results["sequences"][sequence] = metrics
        print(sequence, role, json.dumps(metrics))
    return results


def write_markdown(results: dict, path: Path) -> None:
    lines = [
        "# Evaluation results",
        "",
        "Dataset: Cell Tracking Challenge Fluo-N2DL-HeLa training data.",
        "Defaults were tuned on sequence 01 only. Sequence 02 uses the same",
        "defaults and is held out from tuning, although it has been",
        "evaluated in earlier passes. Scores use the plain",
        "definitions in `src/evaluation.py`. They are not official CTC",
        "TRA or SEG scores.",
        "",
        "| Sequence | Role | Frames | Detection F1 | Link F1 | Division F1 |"
        " Mostly tracked | Runtime (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sequence, m in results["sequences"].items():
        lines.append(
            f"| {sequence} | {m['role']} | {m['frames']} | "
            f"{m['detection']['f1']} | {m['links']['f1']} | "
            f"{m['divisions']['f1']} | {m['mostly_tracked_share']} | "
            f"{m['runtime_seconds']} |")
    lines += ["", "Full precision, recall and counts are in "
              "`evaluation.json` in this folder.", ""]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path("data/raw/Fluo-N2DL-HeLa")
    if not root.exists():
        raise SystemExit(f"Dataset not found at {root}. Download it from "
                         "https://data.celltrackingchallenge.net/"
                         "training-datasets/Fluo-N2DL-HeLa.zip")
    results = run(root)
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "evaluation.json").write_text(json.dumps(results, indent=2))
    write_markdown(results, out_dir / "evaluation.md")
    print("Wrote", out_dir / "evaluation.json")
