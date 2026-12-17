"""Division failure-funnel diagnostics.

The instrumented tracker records assignment, provisional division and
confirmation state without changing tracking decisions. Ground truth is
used only after prediction to classify where each true division first
left the pipeline and why each false division survived.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .evaluation import evaluate, match_frame
from .tracking import Track, Tracker, _division_score_points


class InstrumentedTracker(Tracker):
    """Tracker with read-only snapshots for failure analysis."""

    def __init__(self, params=None):
        super().__init__(params)
        self.frame_records: list[dict] = []
        self._frame_index = 0
        self.provisional_divisions: list[dict] = []
        self.confirmation_snapshot: list[dict] = []

    @staticmethod
    def _track_snapshot(track: Track) -> dict:
        return {
            "track_id": track.track_id,
            "parent_id": track.parent_id,
            "points": [dict(point) for point in track.points],
        }

    def _division_snapshot(self, division: dict) -> dict:
        by_id = {track.track_id: track for track in self.tracks}
        parent = by_id.get(division["parent_id"])
        kids = [by_id[child_id] for child_id in division["child_ids"]
                if child_id in by_id]
        snapshot = {
            "frame": division["frame"],
            "parent_id": division["parent_id"],
            "child_ids": list(division["child_ids"]),
            "parent_last_frame": parent.points[-1]["frame"] if parent else None,
            "parent_last_label": parent.points[-1].get("label") if parent else None,
            "child_first_labels": [kid.points[0].get("label") for kid in kids],
            "child_observations": [len(kid.points) for kid in kids],
        }
        if parent is not None and len(kids) == 2:
            snapshot["score"] = _division_score_points(
                parent, kids[0].points[0], kids[1].points[0])
        return snapshot

    def _assign(self, active, detections):
        record = {
            "frame": self._frame_index,
            "active_tracks": [self._track_snapshot(track) for track in active],
            "detection_labels": [det.get("label") for det in detections],
        }
        matched_tracks, matched_dets = super()._assign(active, detections)
        record["assignments"] = {
            track.track_id: det.get("label")
            for track, det in matched_tracks.items() if det is not None
        }
        record["matched_detection_labels"] = sorted(
            det.get("label") for det in detections
            if id(det) in matched_dets)
        record["created_divisions"] = []
        self.frame_records.append(record)
        self._frame_index += 1
        return matched_tracks, matched_dets

    def _handle_divisions(self, active, detections, matched_tracks,
                          matched_dets, frame_index):
        before = len(self.divisions)
        result = super()._handle_divisions(
            active, detections, matched_tracks, matched_dets, frame_index)
        created = [self._division_snapshot(division)
                   for division in self.divisions[before:]]
        if self.frame_records and \
                self.frame_records[-1]["frame"] == frame_index:
            self.frame_records[-1]["created_divisions"] = created
        return result

    def _confirm_divisions(self, n_frames: int) -> None:
        self.provisional_divisions = [
            self._division_snapshot(division) for division in self.divisions]
        dividing = {division["parent_id"] for division in self.divisions}
        by_id = {track.track_id: track for track in self.tracks}
        for snapshot in self.provisional_divisions:
            censored = []
            for child_id in snapshot["child_ids"]:
                kid = by_id.get(child_id)
                censored.append(bool(kid) and (
                    kid.points[-1]["frame"] >= n_frames - 1
                    or kid.track_id in dividing))
            snapshot["child_censored"] = censored
            snapshot["score_passes"] = snapshot.get("score", -math.inf) >= \
                self.params.division_min_score
            snapshot["persistence_passes"] = all(
                observations >= self.params.division_min_child_persistence
                or is_censored
                for observations, is_censored in zip(
                    snapshot["child_observations"], censored))
        self.confirmation_snapshot = list(self.provisional_divisions)
        super()._confirm_divisions(n_frames)

    @property
    def final_division_snapshots(self) -> list[dict]:
        return [self._division_snapshot(division)
                for division in self.divisions]


def _geometry_failures(tracker: Tracker, parent: Track,
                       child_a: dict, child_b: dict) -> list[str]:
    p = tracker.params
    failures = []
    py, px = parent.predict(child_a["frame"])
    for index, child in enumerate((child_a, child_b), start=1):
        if math.hypot(child["y"] - py, child["x"] - px) > \
                p.division_max_distance:
            failures.append(f"daughter_{index}_distance")
        if child["area"] > p.division_max_child_parent_area_ratio * \
                parent.last["area"]:
            failures.append(f"daughter_{index}_parent_area_ratio")
    if len(parent.points) < p.division_min_parent_length:
        failures.append("parent_too_short")
    separation = math.hypot(child_a["y"] - child_b["y"],
                            child_a["x"] - child_b["x"])
    parent_diameter = 2.0 * math.sqrt(max(parent.last["area"], 1) / math.pi)
    if separation < p.division_min_separation_ratio * parent_diameter:
        failures.append("daughter_separation")
    child_ratio = max(child_a["area"], child_b["area"]) / max(
        1, min(child_a["area"], child_b["area"]))
    if child_ratio > p.division_max_child_area_ratio:
        failures.append("daughter_area_ratio")
    combined_ratio = (child_a["area"] + child_b["area"]) / max(
        parent.last["area"], 1)
    if combined_ratio < p.division_min_area_ratio:
        failures.append("combined_area_too_small")
    if combined_ratio > p.division_max_area_ratio:
        failures.append("combined_area_too_large")
    return failures


def _endpoint_evidence(frame: int, gt_id: int, detections: list[dict],
                       pred_labels, gt_labels) -> dict:
    """Overlap and nearest-detection evidence for one GT endpoint."""
    gt_mask = gt_labels == gt_id
    area = int(gt_mask.sum())
    if area:
        rows, cols = gt_mask.nonzero()
        centroid = (float(rows.mean()), float(cols.mean()))
        overlaps = Counter(
            int(label) for label in pred_labels[gt_mask] if label > 0)
    else:
        centroid = None
        overlaps = Counter()
    by_label = {det.get("label"): det for det in detections}
    overlap_items = []
    for label, pixels in overlaps.most_common(5):
        det = by_label.get(label)
        overlap_items.append({
            "pred_label": label,
            "overlap_pixels": pixels,
            "detection_area": det.get("area") if det else None,
        })
    nearest = []
    if centroid is not None:
        for det in detections:
            distance = math.hypot(det["y"] - centroid[0],
                                  det["x"] - centroid[1])
            nearest.append({
                "pred_label": det.get("label"),
                "distance": distance,
                "area": det.get("area"),
            })
        nearest.sort(key=lambda item: item["distance"])
    return {
        "frame": frame,
        "gt_id": gt_id,
        "gt_marker_area": area,
        "gt_centroid": list(centroid) if centroid else None,
        "overlaps": overlap_items,
        "nearest_detections": nearest[:3],
    }


def _geometry_evidence(parent: Track, child_a: dict, child_b: dict) -> dict:
    py, px = parent.predict(child_a["frame"])
    parent_diameter = 2.0 * math.sqrt(max(parent.last["area"], 1) / math.pi)
    separation = math.hypot(child_a["y"] - child_b["y"],
                            child_a["x"] - child_b["x"])
    return {
        "daughter_distances": [
            math.hypot(child["y"] - py, child["x"] - px)
            for child in (child_a, child_b)
        ],
        "daughter_parent_area_ratios": [
            child["area"] / max(parent.last["area"], 1)
            for child in (child_a, child_b)
        ],
        "daughter_separation": separation,
        "daughter_separation_ratio": separation / parent_diameter,
        "daughter_area_ratio": max(child_a["area"], child_b["area"]) / max(
            1, min(child_a["area"], child_b["area"])),
        "combined_area_ratio": (child_a["area"] + child_b["area"]) / max(
            parent.last["area"], 1),
    }


def _ownership_pattern(parent_track_id: int | None,
                       daughter_labels: list[int | None],
                       assignments: dict[int, int]) -> tuple[str, list[str]]:
    owner_by_label = {label: track_id
                      for track_id, label in assignments.items()}
    owners = []
    for label in daughter_labels:
        if label is None:
            owners.append("missing_detection")
        elif label not in owner_by_label:
            owners.append("unmatched")
        elif owner_by_label[label] == parent_track_id:
            owners.append("parent")
        else:
            owners.append(f"other_track_{owner_by_label[label]}")
    parent_assignment = assignments.get(parent_track_id) \
        if parent_track_id is not None else None
    if sorted(owners) == ["parent", "unmatched"]:
        pattern = "case_a"
    elif owners == ["unmatched", "unmatched"] and parent_assignment is None:
        pattern = "case_b"
    elif owners == ["unmatched", "unmatched"]:
        pattern = "parent_matched_to_other_detection"
    elif "missing_detection" in owners:
        pattern = "missing_daughter_detection"
    else:
        pattern = "daughter_claimed_by_other_track"
    return pattern, owners


def _candidate_rank(tracker: InstrumentedTracker, record: dict,
                    detections: list[dict], parent_track_id: int,
                    daughter_labels: list[int]) -> dict | None:
    """Rank the exact candidate among candidates in its Case A/B phase."""
    active = {
        snapshot["track_id"]: Track(
            track_id=snapshot["track_id"],
            parent_id=snapshot["parent_id"],
            points=[dict(point) for point in snapshot["points"]])
        for snapshot in record["active_tracks"]
    }
    by_label = {det.get("label"): det for det in detections}
    assignments = record["assignments"]
    matched_labels = set(record["matched_detection_labels"])
    unmatched = [det for det in detections
                 if det.get("label") not in matched_labels]
    frame = record["frame"]
    candidates = []

    parent = active.get(parent_track_id)
    if parent is None:
        return None
    parent_label = assignments.get(parent_track_id)
    exact_labels = tuple(sorted(daughter_labels))

    if parent_label in daughter_labels:
        phase = "case_a"
        for det in unmatched:
            for track_id, matched_label in assignments.items():
                track = active.get(track_id)
                matched_det = by_label.get(matched_label)
                if track is None or matched_det is None:
                    continue
                if track.last["frame"] != frame - 1:
                    continue
                if tracker._division_ok(track, matched_det, det):
                    score = _division_score_points(track, matched_det, det)
                    py, px = track.predict(frame)
                    distance = math.hypot(
                        (matched_det["y"] + det["y"]) / 2 - py,
                        (matched_det["x"] + det["x"]) / 2 - px)
                    candidates.append({
                        "score": score,
                        "midpoint_distance": distance,
                        "parent_id": track_id,
                        "child_labels": tuple(sorted(
                            (matched_label, det.get("label")))),
                    })
    elif parent_label is None and all(
            label not in matched_labels for label in daughter_labels):
        phase = "case_b"
        remaining = unmatched
        for track_id, track in active.items():
            if track_id in assignments or track.last["frame"] != frame - 1:
                continue
            py, px = track.predict(frame)
            near = [det for det in remaining
                    if math.hypot(det["y"] - py, det["x"] - px)
                    <= tracker.params.division_max_distance]
            for i in range(len(near)):
                for j in range(i + 1, len(near)):
                    if tracker._division_ok(track, near[i], near[j]):
                        score = _division_score_points(track, near[i], near[j])
                        distance = math.hypot(
                            (near[i]["y"] + near[j]["y"]) / 2 - py,
                            (near[i]["x"] + near[j]["x"]) / 2 - px)
                        candidates.append({
                            "score": score,
                            "midpoint_distance": distance,
                            "parent_id": track_id,
                            "child_labels": tuple(sorted(
                                (near[i].get("label"),
                                 near[j].get("label")))),
                        })
    else:
        return None

    candidates.sort(key=lambda item: (-item["score"],
                                      item["midpoint_distance"]))
    for index, candidate in enumerate(candidates, start=1):
        if candidate["parent_id"] == parent_track_id and \
                candidate["child_labels"] == exact_labels:
            return {
                "phase": phase,
                "rank": index,
                "candidate_count": len(candidates),
                "score": candidate["score"],
                "midpoint_distance": candidate["midpoint_distance"],
                "higher_ranked": candidates[:index - 1],
            }
    return {
        "phase": phase,
        "rank": None,
        "candidate_count": len(candidates),
        "score": _division_score_points(
            parent, by_label[daughter_labels[0]],
            by_label[daughter_labels[1]]),
    }


def build_division_funnel(tracker: InstrumentedTracker,
                          detections_by_frame: list[list[dict]],
                          pred_label_images, gt_label_images,
                          gt_tracks: dict[int, dict]) -> dict:
    """Classify every GT division and every final false division."""
    mapping: dict[tuple[int, int], int] = {}
    inverse: dict[tuple[int, int], int] = {}
    for frame, (pred, gt) in enumerate(zip(pred_label_images,
                                           gt_label_images)):
        for pred_label, gt_id in match_frame(pred, gt).items():
            mapping[(frame, pred_label)] = gt_id
            inverse[(frame, gt_id)] = pred_label

    gt_children: dict[int, list[int]] = defaultdict(list)
    for gt_id, info in gt_tracks.items():
        if info["parent"]:
            gt_children[info["parent"]].append(gt_id)
    gt_divisions = {
        parent: tuple(sorted(kids))
        for parent, kids in gt_children.items() if len(kids) >= 2
    }

    records = {record["frame"]: record
               for record in tracker.frame_records}
    provisional_by_event = {
        (item["frame"], tuple(sorted(item["child_first_labels"]))): item
        for item in tracker.provisional_divisions
    }
    final_by_event = {
        (item["frame"], tuple(sorted(item["child_first_labels"]))): item
        for item in tracker.final_division_snapshots
    }

    stage_names = [
        "gt_divisions",
        "detections_complete",
        "parent_track_ready",
        "ownership_compatible",
        "geometry_passes",
        "candidate_generated",
        "selected_provisional",
        "survives_confirmation",
        "evaluation_match",
    ]
    stage_counts = Counter()
    events = []

    for gt_parent, gt_kids in sorted(gt_divisions.items()):
        parent_info = gt_tracks[gt_parent]
        event_frame = min(gt_tracks[kid]["start"] for kid in gt_kids)
        parent_label = inverse.get((parent_info["end"], gt_parent))
        daughter_labels = [
            inverse.get((gt_tracks[kid]["start"], kid)) for kid in gt_kids
        ]
        event = {
            "gt_parent": gt_parent,
            "gt_children": list(gt_kids),
            "parent_end_frame": parent_info["end"],
            "event_frame": event_frame,
            "parent_detection_label": parent_label,
            "daughter_detection_labels": daughter_labels,
            "endpoint_evidence": {
                "parent": _endpoint_evidence(
                    parent_info["end"], gt_parent,
                    detections_by_frame[parent_info["end"]],
                    pred_label_images[parent_info["end"]],
                    gt_label_images[parent_info["end"]]),
                "daughters": [
                    _endpoint_evidence(
                        gt_tracks[kid]["start"], kid,
                        detections_by_frame[gt_tracks[kid]["start"]],
                        pred_label_images[gt_tracks[kid]["start"]],
                        gt_label_images[gt_tracks[kid]["start"]])
                    for kid in gt_kids
                ],
            },
            "stages": {},
        }
        stage_counts["gt_divisions"] += 1

        detections_complete = parent_label is not None and all(
            label is not None for label in daughter_labels)
        event["stages"]["detections_complete"] = detections_complete
        if not detections_complete:
            missing = []
            if parent_label is None:
                missing.append("parent")
            missing.extend(
                f"daughter_{index + 1}"
                for index, label in enumerate(daughter_labels)
                if label is None)
            event["failure_stage"] = "detection"
            event["failure_reason"] = "missing_" + "_and_".join(missing)
            events.append(event)
            continue
        stage_counts["detections_complete"] += 1

        record = records.get(event_frame)
        parent_snapshot = None
        if record is not None:
            for snapshot in record["active_tracks"]:
                last = snapshot["points"][-1]
                if last["frame"] == event_frame - 1 and \
                        last.get("label") == parent_label:
                    parent_snapshot = snapshot
                    break
        parent_track = None
        if parent_snapshot is not None:
            parent_track = Track(
                track_id=parent_snapshot["track_id"],
                parent_id=parent_snapshot["parent_id"],
                points=[dict(point)
                        for point in parent_snapshot["points"]])
            event["predicted_parent_track_id"] = parent_track.track_id
            event["predicted_parent_length"] = len(parent_track.points)
            event["predicted_parent_start_frame"] = \
                parent_track.points[0]["frame"]
            event["gt_parent_start_frame"] = parent_info["start"]
            by_label = {
                det.get("label"): det
                for det in detections_by_frame[event_frame]
            }
            daughter_dets = [by_label[label] for label in daughter_labels]
            event["geometry_failures"] = _geometry_failures(
                tracker, parent_track, daughter_dets[0], daughter_dets[1])
            event["geometry_evidence"] = _geometry_evidence(
                parent_track, daughter_dets[0], daughter_dets[1])
            event["candidate_score"] = _division_score_points(
                parent_track, daughter_dets[0], daughter_dets[1])
        parent_ready = parent_track is not None and \
            len(parent_track.points) >= \
            tracker.params.division_min_parent_length
        event["stages"]["parent_track_ready"] = parent_ready
        if not parent_ready:
            event["failure_stage"] = "parent_track"
            event["failure_reason"] = (
                "parent_track_too_short" if parent_track is not None
                else "parent_detection_not_active_track_end")
            events.append(event)
            continue
        stage_counts["parent_track_ready"] += 1

        pattern, owners = _ownership_pattern(
            parent_track.track_id, daughter_labels, record["assignments"])
        event["ownership_pattern"] = pattern
        event["daughter_owners"] = owners
        active_by_id = {
            snapshot["track_id"]: snapshot
            for snapshot in record["active_tracks"]
        }
        owner_by_label = {
            label: track_id
            for track_id, label in record["assignments"].items()
        }
        event["daughter_owner_details"] = []
        for label in daughter_labels:
            owner_id = owner_by_label.get(label)
            snapshot = active_by_id.get(owner_id)
            event["daughter_owner_details"].append({
                "owner_track_id": owner_id,
                "owner_last_frame": snapshot["points"][-1]["frame"]
                if snapshot else None,
                "owner_last_label": snapshot["points"][-1].get("label")
                if snapshot else None,
                "owner_length": len(snapshot["points"])
                if snapshot else None,
            })
        ownership_compatible = pattern in ("case_a", "case_b")
        event["stages"]["ownership_compatible"] = ownership_compatible
        if not ownership_compatible:
            event["failure_stage"] = "ownership"
            event["failure_reason"] = pattern
            events.append(event)
            continue
        stage_counts["ownership_compatible"] += 1

        detections = detections_by_frame[event_frame]
        geometry_failures = event["geometry_failures"]
        geometry_passes = not geometry_failures
        event["stages"]["geometry_passes"] = geometry_passes
        if not geometry_passes:
            event["failure_stage"] = "geometry"
            event["failure_reason"] = "+".join(geometry_failures)
            events.append(event)
            continue
        stage_counts["geometry_passes"] += 1

        rank = _candidate_rank(
            tracker, record, detections, parent_track.track_id,
            daughter_labels)
        event["candidate_rank"] = rank
        candidate_generated = rank is not None and rank["rank"] is not None
        event["stages"]["candidate_generated"] = candidate_generated
        if not candidate_generated:
            event["failure_stage"] = "candidate_generation"
            event["failure_reason"] = "exact_candidate_not_generated"
            events.append(event)
            continue
        stage_counts["candidate_generated"] += 1

        event_key = (event_frame, tuple(sorted(daughter_labels)))
        provisional = provisional_by_event.get(event_key)
        selected = provisional is not None and \
            provisional["parent_id"] == parent_track.track_id
        event["stages"]["selected_provisional"] = selected
        if not selected:
            blockers = [
                item for item in record["created_divisions"]
                if item["parent_id"] == parent_track.track_id or
                set(item["child_first_labels"]) & set(daughter_labels)
            ]
            event["blocking_divisions"] = blockers
            event["failure_stage"] = "selection"
            event["failure_reason"] = "lost_candidate_competition"
            events.append(event)
            continue
        stage_counts["selected_provisional"] += 1
        event["provisional"] = provisional

        final = final_by_event.get(event_key)
        survives = final is not None
        event["stages"]["survives_confirmation"] = survives
        if not survives:
            reasons = []
            if not provisional.get("score_passes", True):
                reasons.append("score_below_floor")
            if not provisional.get("persistence_passes", True):
                reasons.append("child_persistence")
            event["failure_stage"] = "confirmation"
            event["failure_reason"] = "+".join(reasons) or \
                "confirmation_cascade"
            events.append(event)
            continue
        stage_counts["survives_confirmation"] += 1
        event["final"] = final

        gt_parent_mapped = mapping.get(
            (final["parent_last_frame"], final["parent_last_label"]))
        gt_kids_mapped = [
            mapping.get((event_frame, label))
            for label in final["child_first_labels"]
        ]
        evaluation_match = gt_parent_mapped == gt_parent and \
            tuple(sorted(kid for kid in gt_kids_mapped
                         if kid is not None)) == gt_kids
        event["stages"]["evaluation_match"] = evaluation_match
        if not evaluation_match:
            event["failure_stage"] = "evaluation_mapping"
            event["failure_reason"] = "final_event_maps_to_other_gt_ids"
            event["mapped_gt_parent"] = gt_parent_mapped
            event["mapped_gt_children"] = gt_kids_mapped
            events.append(event)
            continue
        stage_counts["evaluation_match"] += 1
        event["failure_stage"] = None
        event["failure_reason"] = None
        events.append(event)

    false_positives = []
    matched_gt_parents = {
        event["gt_parent"] for event in events
        if event["stages"].get("evaluation_match")
    }
    for final in tracker.final_division_snapshots:
        gt_parent = mapping.get(
            (final["parent_last_frame"], final["parent_last_label"]))
        gt_kids = [
            mapping.get((final["frame"], label))
            for label in final["child_first_labels"]
        ]
        is_tp = gt_parent in gt_divisions and \
            tuple(sorted(kid for kid in gt_kids if kid is not None)) == \
            gt_divisions.get(gt_parent) and \
            gt_parent in matched_gt_parents
        if is_tp:
            continue
        expected_kids = gt_divisions.get(gt_parent)
        if gt_parent is None or any(kid is None for kid in gt_kids):
            classification = "unmatched_endpoint"
        elif expected_kids is not None and \
                len(set(gt_kids) & set(expected_kids)) == 1:
            classification = "correct_parent_one_wrong_daughter"
        elif expected_kids is not None:
            classification = "correct_parent_both_daughters_wrong"
        elif gt_parent in gt_kids:
            classification = "continuation_plus_neighbour"
        elif len(set(gt_kids)) == 1:
            classification = "split_or_duplicate_daughter"
        else:
            classification = "wrong_parent"
        false_positives.append({
            **final,
            "mapped_gt_parent": gt_parent,
            "mapped_gt_children": gt_kids,
            "expected_gt_children": list(expected_kids)
            if expected_kids else None,
            "classification": classification,
        })

    metrics = evaluate(
        pred_label_images, gt_label_images, tracker.rows(),
        tracker.divisions, gt_tracks)
    failures = [event for event in events if event["failure_stage"]]
    return {
        "metrics": metrics,
        "stage_counts": {
            stage: stage_counts[stage] for stage in stage_names
        },
        "failure_stage_counts": dict(Counter(
            event["failure_stage"] for event in failures)),
        "failure_reason_counts": dict(Counter(
            event["failure_reason"] for event in failures)),
        "ownership_pattern_counts": dict(Counter(
            event.get("ownership_pattern", "not_reached")
            for event in events)),
        "false_positive_classification_counts": dict(Counter(
            item["classification"] for item in false_positives)),
        "events": events,
        "false_positives": false_positives,
        "validation": {
            "gt_divisions": len(gt_divisions),
            "evaluation_tp": metrics["divisions"]["tp"],
            "funnel_evaluation_matches": stage_counts["evaluation_match"],
            "evaluation_fp": metrics["divisions"]["fp"],
            "classified_false_positives": len(false_positives),
            "evaluation_fn": metrics["divisions"]["fn"],
            "classified_false_negatives": len(failures),
        },
    }
