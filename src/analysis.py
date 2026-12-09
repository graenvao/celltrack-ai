"""Motility and population analysis from track rows.

Definitions:
- duration_frames: last frame minus first frame plus one.
- path_length_px: sum of step lengths between consecutive observations.
- displacement_px: straight-line distance from first to last position.
- mean_speed_px_per_frame: path length divided by elapsed frames
  (last minus first), so gaps do not inflate speed.
- max_step_speed: largest single step length divided by its frame gap.
- straightness: displacement divided by path length, 0 to 1.
- area_change_pct: (mean area of last 3 points - mean area of first 3
  points) / mean area of first 3 points, in percent.
- MSD at lag L: mean squared displacement between positions L frames
  apart, averaged over all tracks and start frames with both points.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def group_tracks(rows: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["track_id"]].append(row)
    for points in grouped.values():
        points.sort(key=lambda r: r["frame"])
    return dict(grouped)


def summarize_tracks(rows: list[dict], pixel_size_um: float | None = None,
                     frame_interval_min: float | None = None) -> list[dict]:
    summaries = []
    for track_id, points in sorted(group_tracks(rows).items()):
        first, last = points[0], points[-1]
        elapsed = max(0, last["frame"] - first["frame"])
        steps, step_speeds = [], []
        for a, b in zip(points, points[1:]):
            d = math.hypot(b["y"] - a["y"], b["x"] - a["x"])
            steps.append(d)
            step_speeds.append(d / max(1, b["frame"] - a["frame"]))
        path = float(sum(steps))
        displacement = math.hypot(last["y"] - first["y"],
                                  last["x"] - first["x"])
        head = points[:3]
        tail = points[-3:]
        area_start = float(np.mean([p["area"] for p in head]))
        area_end = float(np.mean([p["area"] for p in tail]))
        summary = {
            "track_id": track_id,
            "parent_id": first.get("parent_id", 0),
            "start_frame": first["frame"],
            "end_frame": last["frame"],
            "duration_frames": elapsed + 1,
            "n_points": len(points),
            "path_length_px": round(path, 2),
            "displacement_px": round(displacement, 2),
            "mean_speed_px_per_frame": round(path / elapsed, 3) if elapsed else 0.0,
            "max_speed_px_per_frame": round(max(step_speeds), 3) if step_speeds else 0.0,
            "straightness": round(displacement / path, 3) if path > 0 else 0.0,
            "mean_area_px": round(float(np.mean([p["area"] for p in points])), 1),
            "area_change_pct": round(100.0 * (area_end - area_start) / area_start, 1)
            if area_start else 0.0,
        }
        if pixel_size_um and frame_interval_min:
            summary["mean_speed_um_per_min"] = round(
                summary["mean_speed_px_per_frame"] * pixel_size_um
                / frame_interval_min, 3)
            summary["path_length_um"] = round(path * pixel_size_um, 2)
        summaries.append(summary)
    return summaries


def population_over_time(rows: list[dict], n_frames: int) -> list[dict]:
    counts = [0] * n_frames
    for row in rows:
        if 0 <= row["frame"] < n_frames:
            counts[row["frame"]] += 1
    return [{"frame": i, "cells": c} for i, c in enumerate(counts)]


def msd_curve(rows: list[dict], max_lag: int = 20) -> list[dict]:
    by_track = group_tracks(rows)
    out = []
    for lag in range(1, max_lag + 1):
        values = []
        for points in by_track.values():
            by_frame = {p["frame"]: p for p in points}
            for frame, point in by_frame.items():
                other = by_frame.get(frame + lag)
                if other is not None:
                    values.append((other["y"] - point["y"]) ** 2
                                  + (other["x"] - point["x"]) ** 2)
        if values:
            out.append({"lag_frames": lag,
                        "msd_px2": round(float(np.mean(values)), 2),
                        "n_pairs": len(values)})
    return out


def step_speeds(rows: list[dict]) -> list[float]:
    speeds = []
    for points in group_tracks(rows).values():
        for a, b in zip(points, points[1:]):
            speeds.append(math.hypot(b["y"] - a["y"], b["x"] - a["x"])
                          / max(1, b["frame"] - a["frame"]))
    return speeds


def population_summary(rows: list[dict], divisions: list[dict],
                       n_frames: int) -> dict:
    summaries = summarize_tracks(rows)
    speeds = [s["mean_speed_px_per_frame"] for s in summaries
              if s["duration_frames"] > 1]
    counts = population_over_time(rows, n_frames)
    return {
        "n_frames": n_frames,
        "n_tracks": len(summaries),
        "n_detections": len(rows),
        "n_divisions": len(divisions),
        "divisions_per_100_cell_frames": round(
            100.0 * len(divisions) / max(1, len(rows)), 3),
        "cells_first_frame": counts[0]["cells"] if counts else 0,
        "cells_last_frame": counts[-1]["cells"] if counts else 0,
        "median_track_duration_frames": float(np.median(
            [s["duration_frames"] for s in summaries])) if summaries else 0.0,
        "median_mean_speed_px_per_frame": round(float(np.median(speeds)), 3)
        if speeds else 0.0,
    }
