"""Frame-to-frame tracking with global assignment, gap closing and
division detection.

Each frame, active tracks are matched to new detections with the Hungarian
algorithm on a gated cost that combines predicted distance with area,
intensity and shape change. Tracks may survive a small number of missing
frames (gap closing, using a constant-velocity prediction). A division is
recorded when one track from the previous frame best explains two
detections in the current frame: the parent segment ends and two child
segments start with parent_id set. A divided parent is retired and is
never matched again. After the sequence, a division is confirmed only
if both children persist for a few frames (unless the sequence ends or
a child itself divides) and the division score passes: a dividing
nucleus tends to look smaller and brighter in its final frame than in
its recent history (condensed chromatin), its daughters have similar
areas, their combined area is not excessive, and their midpoint stays
near the predicted parent position. A division that fails either check
is undone, merging the parent with the child that best continues it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackParams:
    max_distance: float = 30.0        # pixels, per frame step
    max_gap: int = 2                  # missing frames a track may survive
    # Assignment uncertainty added per missing frame. Without it, the
    # widening distance gate makes stale tracks artificially cheap and
    # lets them claim newborn daughters from fresher explanations.
    gap_penalty: float = 0.6
    # Wide candidate gate: daughters can land well away from the
    # predicted parent position. The confirmation score below, not
    # this gate, is what rejects most false divisions.
    division_max_distance: float = 45.0
    weight_area: float = 0.35
    weight_intensity: float = 0.20
    weight_shape: float = 0.20
    max_cost: float = 1.6
    # Children together should not be wildly larger than the parent.
    division_max_area_ratio: float = 2.6
    division_min_area_ratio: float = 0.35
    division_min_parent_length: int = 2
    division_max_child_area_ratio: float = 1.6
    # Daughter centres must be well separated relative to the parent size.
    # Split fragments of one nucleus sit much closer together than real
    # daughters, so this rejects most split-detection false divisions.
    division_min_separation_ratio: float = 0.75
    # A single daughter may be somewhat larger than the parent mask when
    # the parent was partly merged with a neighbour before dividing.
    division_max_child_parent_area_ratio: float = 1.45
    # Both daughters must be observed for at least this many frames for
    # a division to stand, unless the sequence ends first.
    division_min_child_persistence: int = 3
    # Minimum confirmation score (see division_score). The score is a
    # log-ratio sum, so 0 means the evidence is neutral; real divisions
    # usually score well above this floor and false ones below it.
    division_min_score: float = -0.9
    # Conditional single-gate relaxation: a candidate failing exactly
    # one geometry gate, within the relaxed bound below, is still
    # proposed when its evidence score is at least
    # division_relax_min_score. Confirmation (persistence + score
    # floor) still applies, so relaxation only rescues candidates
    # whose other evidence is already strong. Bounds chosen by
    # sequence-01 leave-one-gate-out ablations (2026-12-19).
    division_relax_min_score: float = -0.7
    division_relaxed_max_distance: float = 50.0
    division_relaxed_max_child_area_ratio: float = 1.6
    division_relaxed_min_separation_ratio: float = 0.6
    division_relaxed_min_parent_length: int = 1
    # Continuation evidence: a division scoring below the floor but
    # at least this relaxed floor stands if both children are each
    # observed at least this many times. Defaults disable it.
    division_relaxed_min_score: float = -0.9
    division_relaxed_min_persistence: int = 10 ** 9


@dataclass(eq=False)
class Track:
    track_id: int
    parent_id: int = 0
    points: list[dict] = field(default_factory=list)

    @property
    def last(self) -> dict:
        return self.points[-1]

    def velocity(self) -> tuple[float, float]:
        if len(self.points) < 2:
            return 0.0, 0.0
        a, b = self.points[-2], self.points[-1]
        dt = max(1, b["frame"] - a["frame"])
        return (b["y"] - a["y"]) / dt, (b["x"] - a["x"]) / dt

    def predict(self, frame: int) -> tuple[float, float]:
        vy, vx = self.velocity()
        dt = frame - self.last["frame"]
        return self.last["y"] + vy * dt, self.last["x"] + vx * dt


def _log_ratio(a: float, b: float) -> float:
    return abs(math.log(max(a, 1e-6) / max(b, 1e-6)))


def pair_cost(track: Track, det: dict, params: TrackParams) -> float | None:
    """Gated matching cost, or None if the pair is not allowed."""
    dt = det["frame"] - track.last["frame"]
    if dt < 1 or dt > params.max_gap + 1:
        return None
    py, px = track.predict(det["frame"])
    dist = math.hypot(det["y"] - py, det["x"] - px)
    gate = params.max_distance * math.sqrt(dt)
    if dist > gate:
        return None
    last = track.last
    cost = dist / gate
    cost += params.gap_penalty * max(0, dt - 1)
    cost += params.weight_area * _log_ratio(det["area"], last["area"])
    cost += params.weight_intensity * _log_ratio(
        det.get("mean_intensity", 0.1), last.get("mean_intensity", 0.1))
    cost += params.weight_shape * abs(
        det.get("eccentricity", 0.0) - last.get("eccentricity", 0.0))
    return cost


def _division_score_points(parent: Track, a: dict, b: dict) -> float:
    """Evidence score for a candidate division; higher is more plausible.

    Terms, all log ratios so they combine additively:
    - Mitotic appearance: the parent's final frame against the median
      of its previous few observations. A dividing nucleus condenses,
      so it tends to be smaller and brighter than its recent history:
      log(intensity trend) - log(area trend).
    - Daughter similarity: real daughters have similar areas, so
      penalise 2 * log(larger / smaller child area).
    - Combined area: penalise only the excess above 1.4 times the
      parent area, since two full-size cells are usually a continuing
      cell plus an unrelated neighbour, not two daughters.
    - Midpoint continuity: penalise the distance from the predicted
      parent position to the daughters' midpoint, scaled by 30 pixels.
    """
    last = parent.points[-1]
    history = parent.points[-6:-1]
    if history:
        area_trend = last["area"] / max(
            float(np.median([p["area"] for p in history])), 1e-6)
        last_intensity = last.get("mean_intensity", 0.0)
        history_intensity = float(np.median(
            [p.get("mean_intensity", last_intensity) for p in history]))
        intensity_trend = last_intensity / max(history_intensity, 1e-6) \
            if last_intensity > 0 and history_intensity > 0 else 1.0
    else:
        area_trend = intensity_trend = 1.0
    score = math.log(max(intensity_trend, 1e-6)) \
        - math.log(max(area_trend, 1e-6))
    child_ratio = max(a["area"], b["area"]) / max(1, min(a["area"], b["area"]))
    score -= 2.0 * math.log(child_ratio)
    area_sum_ratio = (a["area"] + b["area"]) / max(last["area"], 1)
    score -= 0.7 * max(0.0, math.log(area_sum_ratio / 1.4))
    py, px = parent.predict(a["frame"])
    midpoint_distance = math.hypot((a["y"] + b["y"]) / 2 - py,
                                   (a["x"] + b["x"]) / 2 - px)
    score -= midpoint_distance / 30.0
    return score


def division_score(parent: Track, child_a: Track, child_b: Track) -> float:
    """Confirmation score for two child tracks' first observations."""
    return _division_score_points(parent, child_a.points[0],
                                  child_b.points[0])


def division_geometry(parent: Track, child_a: dict, child_b: dict,
                      params: TrackParams) -> dict:
    """Shared division geometry: evidence plus strict/relaxed failures.

    Tracker and diagnostics both use this so failure attribution can
    never drift from the gates the tracker actually applied.
    ``failures`` are strict-gate failures; ``relaxable`` is True when
    exactly one gate fails and it is within its relaxed bound.
    """
    p = params
    py, px = parent.predict(child_a["frame"])
    distances = [math.hypot(c["y"] - py, c["x"] - px)
                 for c in (child_a, child_b)]
    parent_area = max(parent.last["area"], 1)
    parent_diameter = 2.0 * math.sqrt(parent_area / math.pi)
    separation = math.hypot(child_a["y"] - child_b["y"],
                            child_a["x"] - child_b["x"])
    separation_ratio = separation / parent_diameter
    child_ratio = max(child_a["area"], child_b["area"]) / \
        max(1, min(child_a["area"], child_b["area"]))
    combined_ratio = (child_a["area"] + child_b["area"]) / parent_area
    failures: list[str] = []
    relaxable_flags: list[bool] = []
    for index, (child, dist) in enumerate(
            zip((child_a, child_b), distances), start=1):
        if dist > p.division_max_distance:
            failures.append(f"daughter_{index}_distance")
            relaxable_flags.append(
                dist <= p.division_relaxed_max_distance)
        if child["area"] > p.division_max_child_parent_area_ratio \
                * parent_area:
            failures.append(f"daughter_{index}_parent_area_ratio")
            relaxable_flags.append(False)
    if len(parent.points) < p.division_min_parent_length:
        failures.append("parent_too_short")
        relaxable_flags.append(
            len(parent.points) >= p.division_relaxed_min_parent_length)
    if separation_ratio < p.division_min_separation_ratio:
        failures.append("daughter_separation")
        # Close daughters are only plausible when their combined
        # area is well below the parent (a merged parent mask);
        # otherwise they are usually a split fragment pair.
        relaxable_flags.append(
            separation_ratio >= p.division_relaxed_min_separation_ratio
            and combined_ratio <= 0.75)
    if child_ratio > p.division_max_child_area_ratio:
        failures.append("daughter_area_ratio")
        relaxable_flags.append(
            child_ratio <= p.division_relaxed_max_child_area_ratio)
    if combined_ratio < p.division_min_area_ratio:
        failures.append("combined_area_too_small")
        relaxable_flags.append(False)
    if combined_ratio > p.division_max_area_ratio:
        failures.append("combined_area_too_large")
        relaxable_flags.append(False)
    return {
        "daughter_distances": distances,
        "daughter_parent_area_ratios": [
            c["area"] / parent_area for c in (child_a, child_b)],
        "daughter_separation": separation,
        "daughter_separation_ratio": separation_ratio,
        "daughter_area_ratio": child_ratio,
        "combined_area_ratio": combined_ratio,
        "failures": failures,
        "relaxable": len(failures) == 1 and relaxable_flags[0],
    }


class Tracker:
    def __init__(self, params: TrackParams | None = None):
        self.params = params or TrackParams()
        self.tracks: list[Track] = []
        self.divisions: list[dict] = []
        self._next_id = 1
        # Case A divisions remember which child was the Hungarian
        # continuation, so rollback can restore that exact link.
        self._division_continuations: dict[tuple[int, int], int] = {}

    def _new_track(self, det: dict, parent_id: int = 0) -> Track:
        track = Track(track_id=self._next_id, parent_id=parent_id,
                      points=[dict(det)])
        self._next_id += 1
        self.tracks.append(track)
        return track

    def run(self, detections_by_frame: list[list[dict]]) -> "Tracker":
        active: list[Track] = []
        for frame_index, detections in enumerate(detections_by_frame):
            for det in detections:
                det.setdefault("frame", frame_index)
            active = [t for t in active
                      if frame_index - t.last["frame"] <= self.params.max_gap + 1]
            matched_tracks, matched_dets = self._assign(active, detections)
            divided_parents = self._handle_divisions(
                active, detections, matched_tracks, matched_dets, frame_index)
            # Births: any detection still unmatched starts a new track.
            new_active = []
            for track, det in matched_tracks.items():
                if det is not None and track.last is not det \
                        and track.last["frame"] != frame_index:
                    track.points.append(dict(det))
            for det in detections:
                if id(det) not in matched_dets:
                    track = self._new_track(det)
                    matched_tracks[track] = det
                    matched_dets.add(id(det))
            for track in matched_tracks:
                if track.last["frame"] == frame_index:
                    new_active.append(track)
            # Keep unmatched tracks alive for possible gap closing. A track
            # that just divided is finished: it must not be matched again.
            for track in active:
                if track not in matched_tracks and \
                        track.track_id not in divided_parents and \
                        frame_index - track.last["frame"] <= self.params.max_gap:
                    new_active.append(track)
            active = new_active
        self._confirm_divisions(len(detections_by_frame))
        return self

    def _assign(self, active, detections):
        matched_tracks: dict[Track, dict | None] = {}
        matched_dets: set[int] = set()
        if not active or not detections:
            return matched_tracks, matched_dets
        big = 1e6
        cost = np.full((len(active), len(detections)), big)
        for i, track in enumerate(active):
            for j, det in enumerate(detections):
                c = pair_cost(track, det, self.params)
                if c is not None and c <= self.params.max_cost:
                    cost[i, j] = c
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if cost[i, j] < big:
                matched_tracks[active[i]] = detections[j]
                matched_dets.add(id(detections[j]))
        return matched_tracks, matched_dets

    def _division_ok(self, parent: Track, child_a: dict, child_b: dict) -> bool:
        geometry = division_geometry(parent, child_a, child_b, self.params)
        if not geometry["failures"]:
            return True
        if not geometry["relaxable"]:
            return False
        return _division_score_points(parent, child_a, child_b) \
            >= self.params.division_relax_min_score

    def _handle_divisions(self, active, detections, matched_tracks,
                          matched_dets, frame_index):
        """Turn one-to-two explanations into parent + two child segments."""
        unmatched = [d for d in detections if id(d) not in matched_dets]
        used_parents: set[int] = set()
        if not unmatched:
            return used_parents
        consumed: set[int] = set()
        # Case A: parent already matched to one child, an unmatched
        # detection nearby is the second child.
        candidates = []
        for det in unmatched:
            for track, matched_det in list(matched_tracks.items()):
                if matched_det is None or track.track_id in used_parents:
                    continue
                if track.last["frame"] != frame_index - 1:
                    continue
                if self._division_ok(track, matched_det, det):
                    py, px = track.predict(frame_index)
                    # Rank by the same evidence used later for
                    # confirmation. Midpoint distance is only a
                    # tie-break; ranking by midpoint alone lets a weak
                    # candidate consume a daughter and then fail.
                    score = _division_score_points(track, matched_det, det)
                    dist = math.hypot(
                        (matched_det["y"] + det["y"]) / 2 - py,
                        (matched_det["x"] + det["x"]) / 2 - px)
                    candidates.append((score, dist, track, matched_det, det))
        for score, dist, track, matched_det, det in sorted(
                candidates, key=lambda c: (-c[0], c[1])):
            if track.track_id in used_parents or id(det) in consumed:
                continue
            used_parents.add(track.track_id)
            consumed.add(id(det))
            # Parent ends last frame; both children start this frame.
            del matched_tracks[track]
            child_a = self._new_track(matched_det, parent_id=track.track_id)
            child_b = self._new_track(det, parent_id=track.track_id)
            matched_tracks[child_a] = matched_det
            matched_tracks[child_b] = det
            matched_dets.add(id(det))
            self.divisions.append({
                "frame": frame_index, "parent_id": track.track_id,
                "child_ids": [child_a.track_id, child_b.track_id]})
            key = tuple(sorted((child_a.track_id, child_b.track_id)))
            self._division_continuations[key] = child_a.track_id
        # Case B: parent unmatched, two unmatched detections near it.
        remaining = [d for d in detections if id(d) not in matched_dets]
        if len(remaining) < 2:
            return used_parents
        # Score every parent and child pair, then accept in score order
        # so one detection cannot support two divisions and the best
        # explanation wins each conflict.
        pair_candidates = []
        for track in active:
            if track in matched_tracks or track.track_id in used_parents:
                continue
            if track.last["frame"] != frame_index - 1:
                continue
            py, px = track.predict(frame_index)
            near = [d for d in remaining
                    if math.hypot(d["y"] - py, d["x"] - px)
                    <= max(self.params.division_max_distance,
                           self.params.division_relaxed_max_distance)]
            for i in range(len(near)):
                for j in range(i + 1, len(near)):
                    if self._division_ok(track, near[i], near[j]):
                        score = _division_score_points(
                            track, near[i], near[j])
                        dist = math.hypot(
                            (near[i]["y"] + near[j]["y"]) / 2 - py,
                            (near[i]["x"] + near[j]["x"]) / 2 - px)
                        pair_candidates.append(
                            (score, dist, track, near[i], near[j]))
        for score, dist, track, det_a, det_b in sorted(
                pair_candidates, key=lambda c: (-c[0], c[1])):
            if track.track_id in used_parents:
                continue
            if id(det_a) in matched_dets or id(det_b) in matched_dets:
                continue
            child_a = self._new_track(det_a, parent_id=track.track_id)
            child_b = self._new_track(det_b, parent_id=track.track_id)
            matched_tracks[child_a] = det_a
            matched_tracks[child_b] = det_b
            matched_dets.add(id(det_a))
            matched_dets.add(id(det_b))
            used_parents.add(track.track_id)
            self.divisions.append({
                "frame": frame_index, "parent_id": track.track_id,
                "child_ids": [child_a.track_id, child_b.track_id]})
        return used_parents

    def _confirm_divisions(self, n_frames: int) -> None:
        """Undo divisions that fail persistence or score confirmation.

        A real daughter keeps being detected. A split fragment or a
        passing neighbour often vanishes within a frame or two. A
        division also has to pass the division_score floor, which
        rejects most cases of a continuing cell paired with a nearby
        unrelated cell. When a division is undone, merge the parent
        with the child that best continues it and make the other child
        an independent track.
        """
        minimum = self.params.division_min_child_persistence
        changed = True
        while changed:
            changed = False
            by_id = {t.track_id: t for t in self.tracks}
            dividing = {d["parent_id"] for d in self.divisions}
            for division in list(self.divisions):
                parent = by_id.get(division["parent_id"])
                kids = [by_id[c] for c in division["child_ids"]
                        if c in by_id]
                if parent is None or len(kids) != 2:
                    continue
                score = division_score(parent, kids[0], kids[1])
                weak = score < self.params.division_min_score
                if weak and score >= self.params.division_relaxed_min_score \
                        and all(len(kid.points) >=
                                self.params.division_relaxed_min_persistence
                                for kid in kids):
                    # Continuation evidence: both daughters kept
                    # being observed, which a neighbour/fragment
                    # pairing rarely does.
                    weak = False
                for kid in kids:
                    # Persistence means actual observations, not the
                    # elapsed span. Two sightings three frames apart
                    # are still only two sightings.
                    censored = kid.points[-1]["frame"] >= n_frames - 1 \
                        or kid.track_id in dividing
                    if len(kid.points) < minimum and not censored:
                        weak = True
                if not weak:
                    continue
                key = tuple(sorted(division["child_ids"]))
                continuation_id = self._division_continuations.pop(key, None)
                feasible = []
                for kid in kids:
                    cost = pair_cost(parent, kid.points[0], self.params)
                    if cost is not None and cost <= self.params.max_cost:
                        feasible.append((cost, kid))
                merge = None
                if continuation_id is not None:
                    merge = next((kid for _, kid in feasible
                                  if kid.track_id == continuation_id), None)
                if merge is None and feasible:
                    merge = min(feasible, key=lambda item: item[0])[1]
                if merge is None:
                    # Neither child is a legal continuation. End the
                    # parent and detach both children rather than
                    # inventing a link the assignment gate forbids.
                    for kid in kids:
                        kid.parent_id = 0
                    self.divisions.remove(division)
                    changed = True
                    break
                other = [k for k in kids if k is not merge][0]
                parent.points.extend(merge.points)
                parent.points.sort(key=lambda point: point["frame"])
                other.parent_id = 0
                for track in self.tracks:
                    if track.parent_id == merge.track_id:
                        track.parent_id = parent.track_id
                for other_division in self.divisions:
                    if other_division["parent_id"] == merge.track_id:
                        other_division["parent_id"] = parent.track_id
                self.tracks.remove(merge)
                self.divisions.remove(division)
                changed = True
                break
        self.divisions.sort(key=lambda d: d["frame"])

    def rows(self) -> list[dict]:
        out = []
        for track in self.tracks:
            for point in track.points:
                row = dict(point)
                row["track_id"] = track.track_id
                row["parent_id"] = track.parent_id
                out.append(row)
        return sorted(out, key=lambda r: (r["frame"], r["track_id"]))


def track_detections(detections_by_frame, params: TrackParams | None = None):
    tracker = Tracker(params).run(detections_by_frame)
    return tracker
