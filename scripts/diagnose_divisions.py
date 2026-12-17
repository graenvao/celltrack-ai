"""Build a division failure funnel for one CTC sequence.

Sequence 01 is the default. Sequence 02 requires the same explicit
held-out opt-in as scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate import load_sequence
from src.diagnostics import InstrumentedTracker, build_division_funnel
from src.segmentation import SegParams, segment_sequence
from src.tracking import TrackParams


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose CellTrack division failures.")
    parser.add_argument(
        "root", nargs="?", type=Path,
        default=Path("data/raw/Fluo-N2DL-HeLa"),
        help="path to the extracted Fluo-N2DL-HeLa dataset")
    parser.add_argument(
        "--sequence", choices=("01", "02"), default="01",
        help="sequence to diagnose (default: 01)")
    parser.add_argument(
        "--include-held-out", action="store_true",
        help="required explicit opt-in before diagnosing sequence 02")
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="result directory (default: project results folder)")
    args = parser.parse_args(argv)
    if args.sequence == "02" and not args.include_held_out:
        parser.error(
            "sequence 02 is held out; pass --include-held-out only for "
            "a frozen candidate")
    return args


def write_markdown(report: dict, sequence: str, path: Path) -> None:
    metrics = report["metrics"]["divisions"]
    lines = [
        f"# Division failure funnel — sequence {sequence}",
        "",
        f"Division TP/FP/FN: {metrics['tp']}/{metrics['fp']}/"
        f"{metrics['fn']} (F1 {metrics['f1']}).",
        "",
        "## Funnel",
        "",
    ]
    for stage, count in report["stage_counts"].items():
        lines.append(f"- {stage}: {count}")
    lines += ["", "## Failure stages", ""]
    for stage, count in sorted(report["failure_stage_counts"].items()):
        lines.append(f"- {stage}: {count}")
    lines += ["", "## Failure reasons", ""]
    for reason, count in sorted(report["failure_reason_counts"].items()):
        lines.append(f"- {reason}: {count}")
    lines += ["", "## False positives", ""]
    for classification, count in sorted(
            report["false_positive_classification_counts"].items()):
        lines.append(f"- {classification}: {count}")
    lines += [
        "",
        "Event-level evidence is in the companion JSON file.",
        "",
    ]
    path.write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.root.exists():
        raise SystemExit(f"Dataset not found at {args.root}")
    frames, gt_labels, gt_tracks = load_sequence(args.root, args.sequence)
    detections, label_images = segment_sequence(frames, SegParams())
    tracker = InstrumentedTracker(TrackParams()).run(detections)
    report = build_division_funnel(
        tracker, detections, label_images, gt_labels, gt_tracks)
    report["sequence"] = args.sequence
    out_dir = args.output_dir or \
        Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"division-funnel-{args.sequence}.json"
    markdown_path = out_dir / f"division-funnel-{args.sequence}.md"
    json_path.write_text(json.dumps(report, indent=2))
    write_markdown(report, args.sequence, markdown_path)
    print(json.dumps({
        "stage_counts": report["stage_counts"],
        "failure_stage_counts": report["failure_stage_counts"],
        "failure_reason_counts": report["failure_reason_counts"],
        "false_positive_classification_counts":
            report["false_positive_classification_counts"],
        "validation": report["validation"],
    }, indent=2))
    print("Wrote", json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
