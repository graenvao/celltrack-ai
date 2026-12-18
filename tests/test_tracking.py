from src.tracking import (TrackParams, division_score, pair_cost,
                          track_detections, Track)


def det(frame, label, y, x, area=300, intensity=0.5, ecc=0.5):
    return {"frame": frame, "label": label, "y": float(y), "x": float(x),
            "area": area, "mean_intensity": intensity, "eccentricity": ecc}


def test_simple_motion_keeps_identity():
    frames = [[det(f, 1, 50 + f * 2, 50)] for f in range(6)]
    tracker = track_detections(frames)
    assert len(tracker.tracks) == 1
    assert len(tracker.tracks[0].points) == 6


def test_two_cells_do_not_swap():
    frames = [[det(f, 1, 40 + f * 3, 40), det(f, 2, 120 - f * 3, 120)]
              for f in range(8)]
    tracker = track_detections(frames)
    assert len(tracker.tracks) == 2
    for track in tracker.tracks:
        assert len(track.points) == 8


def test_birth_and_death():
    frames = [[det(0, 1, 50, 50)], [det(1, 1, 52, 50), det(1, 2, 150, 150)],
              [det(2, 1, 54, 50)]]
    tracker = track_detections(frames, TrackParams(max_gap=0))
    assert len(tracker.tracks) == 2


def test_gap_closing_relinks():
    frames = [[det(0, 1, 50, 50)], [det(1, 1, 53, 50)], [],
              [det(3, 1, 59, 50)], [det(4, 1, 62, 50)]]
    tracker = track_detections(frames, TrackParams(max_gap=2))
    assert len(tracker.tracks) == 1
    assert len(tracker.tracks[0].points) == 4


def test_gap_too_long_starts_new_track():
    frames = [[det(0, 1, 50, 50)], [], [], [], [det(4, 1, 55, 50)]]
    tracker = track_detections(frames, TrackParams(max_gap=1))
    assert len(tracker.tracks) == 2


def test_far_jump_not_linked():
    frames = [[det(0, 1, 20, 20)], [det(1, 1, 200, 200)]]
    tracker = track_detections(frames)
    assert len(tracker.tracks) == 2


def test_division_creates_children_with_parent():
    frames = []
    for f in range(5):
        frames.append([det(f, 1, 100, 100, area=400)])
    frames.append([det(5, 1, 92, 96, area=240), det(5, 2, 108, 105, area=230)])
    frames.append([det(6, 1, 88, 94, area=250), det(6, 2, 112, 108, area=240)])
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1
    division = tracker.divisions[0]
    assert division["frame"] == 5
    children = [t for t in tracker.tracks if t.parent_id == division["parent_id"]]
    assert len(children) == 2
    parent = [t for t in tracker.tracks
              if t.track_id == division["parent_id"]][0]
    assert parent.points[-1]["frame"] == 4


def test_divided_parent_is_not_matched_again():
    # After a division the parent segment is finished. It must not be
    # kept alive for gap closing and matched to a later detection.
    frames = [[det(f, 1, 100, 100, area=400)] for f in range(5)]
    frames.append([det(5, 1, 92, 96, area=240), det(5, 2, 108, 105, area=230)])
    frames.append([det(6, 1, 88, 94, area=250), det(6, 2, 112, 108, area=240),
                   det(6, 3, 100, 100, area=390)])
    frames.append([det(7, 1, 84, 92, area=250), det(7, 2, 116, 110, area=240),
                   det(7, 3, 100, 100, area=390)])
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1
    parent = [t for t in tracker.tracks
              if t.track_id == tracker.divisions[0]["parent_id"]][0]
    assert parent.points[-1]["frame"] == 4


def test_no_division_for_close_split_detection():
    # Two fragments of one nucleus sit close together relative to the
    # parent size. That is a split detection, not a division.
    frames = [[det(f, 1, 100, 100, area=600)] for f in range(5)]
    frames.append([det(5, 1, 96, 100, area=320), det(5, 2, 105, 100, area=300)])
    frames.append([det(6, 1, 95, 100, area=330), det(6, 2, 106, 100, area=310)])
    tracker = track_detections(frames)
    assert tracker.divisions == []


def test_short_lived_child_division_is_undone():
    # One child vanishes after a single frame: a split fragment, not a
    # daughter. The parent rejoins the surviving child.
    frames = [[det(f, 1, 100, 100, area=400)] for f in range(5)]
    frames.append([det(5, 1, 92, 96, area=240), det(5, 2, 108, 105, area=230)])
    frames.append([det(6, 1, 90, 95, area=250)])
    frames.append([det(7, 1, 88, 94, area=250)])
    tracker = track_detections(frames)
    assert tracker.divisions == []
    longest = max(tracker.tracks, key=lambda t: len(t.points))
    assert longest.points[0]["frame"] == 0
    assert longest.points[-1]["frame"] == 7
    assert all(t.parent_id == 0 for t in tracker.tracks)


def test_division_in_final_frame_is_kept():
    # Children cannot persist past the end of the sequence, so a
    # division in the last frame is not undone for short persistence.
    frames = [[det(f, 1, 100, 100, area=400)] for f in range(5)]
    frames.append([det(5, 1, 92, 96, area=240), det(5, 2, 108, 105, area=230)])
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1
    assert tracker.divisions[0]["frame"] == 5


def test_division_conflict_best_parent_wins():
    # Two parents could claim the same unmatched detection as a second
    # child. Only the better explanation (child midpoint closer to the
    # predicted parent) becomes a division.
    frames = []
    for f in range(5):
        frames.append([det(f, 1, 100, 100, area=400),
                       det(f, 2, 100, 140, area=400)])
    frames.append([det(5, 1, 92, 96, area=240), det(5, 2, 108, 136, area=240),
                   det(5, 3, 100, 120, area=230)])
    frames.append([det(6, 1, 88, 94, area=250), det(6, 2, 110, 134, area=250),
                   det(6, 3, 100, 122, area=240)])
    frames.append([det(7, 1, 84, 92, area=250), det(7, 2, 112, 132, area=250),
                   det(7, 3, 100, 124, area=240)])
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1
    parent = [t for t in tracker.tracks
              if t.track_id == tracker.divisions[0]["parent_id"]][0]
    assert parent.points[-1]["x"] == 100  # the left parent wins


def test_division_when_parent_matches_neither_child():
    # Parent is unmatched (both children look too different to link as
    # a continuation) but two nearby births explain it as a division.
    frames = [[det(f, 1, 100, 100, area=400, intensity=0.5)]
              for f in range(5)]
    frames.append([det(5, 1, 75, 100, area=120, intensity=0.05),
                   det(5, 2, 125, 100, area=120, intensity=0.05)])
    frames.append([det(6, 1, 72, 100, area=130, intensity=0.06),
                   det(6, 2, 128, 100, area=130, intensity=0.06)])
    frames.append([det(7, 1, 69, 100, area=140, intensity=0.06),
                   det(7, 2, 131, 100, area=140, intensity=0.06)])
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1
    assert tracker.divisions[0]["frame"] == 5


def test_division_score_rewards_mitotic_appearance():
    # A dividing nucleus condenses: smaller and brighter in its final
    # frame than in its recent history. That parent should score far
    # above an otherwise identical parent that grew and dimmed.
    kids = [Track(track_id=2, points=[det(6, 1, 92, 96, area=240)]),
            Track(track_id=3, points=[det(6, 2, 108, 105, area=230)])]
    mitotic = Track(track_id=1, points=[
        det(f, 1, 100, 100, area=600, intensity=0.4) for f in range(5)]
        + [det(5, 1, 100, 100, area=400, intensity=0.65)])
    plain = Track(track_id=1, points=[
        det(f, 1, 100, 100, area=300, intensity=0.5) for f in range(5)]
        + [det(5, 1, 100, 100, area=500, intensity=0.3)])
    assert division_score(mitotic, *kids) > 0
    assert division_score(plain, *kids) < TrackParams().division_min_score


def test_false_division_rejected_by_score():
    # A continuing cell paired with a nearby unrelated cell: the
    # parent grew and dimmed instead of condensing, and the two
    # detections have unequal areas. The candidate passes the geometry
    # gates but must be undone by the confirmation score, with the
    # parent rejoining the nearer detection.
    frames = [[det(f, 1, 100, 100, area=300, intensity=0.5)]
              for f in range(5)]
    frames.append([det(5, 1, 100, 100, area=450, intensity=0.35)])
    for f in range(6, 9):
        frames.append([det(f, 1, 88, 90, area=380),
                       det(f, 2, 112, 118, area=260)])
    tracker = track_detections(frames)
    assert tracker.divisions == []
    assert all(t.parent_id == 0 for t in tracker.tracks)
    longest = max(tracker.tracks, key=lambda t: len(t.points))
    assert longest.points[0]["frame"] == 0
    assert longest.points[-1]["frame"] == 8


def test_division_with_far_daughter_is_kept():
    # Daughters can land well away from the predicted parent position.
    # The wide candidate gate plus a passing score keeps this division
    # even though one daughter is about 40 pixels from the parent.
    frames = [[det(f, 1, 100, 100, area=400)] for f in range(5)]
    frames.append([det(5, 1, 62, 100, area=240),
                   det(5, 2, 110, 100, area=230)])
    frames.append([det(6, 1, 58, 100, area=250),
                   det(6, 2, 114, 100, area=240)])
    frames.append([det(7, 1, 54, 100, area=250),
                   det(7, 2, 118, 100, area=240)])
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1
    assert tracker.divisions[0]["frame"] == 5


def test_no_division_for_distant_birth():
    frames = [[det(f, 1, 50, 50, area=300)] for f in range(5)]
    frames.append([det(5, 1, 52, 50, area=300), det(5, 2, 180, 180, area=280)])
    tracker = track_detections(frames)
    assert tracker.divisions == []


def test_pair_cost_gate():
    track = Track(track_id=1, points=[det(0, 1, 50, 50)])
    assert pair_cost(track, det(1, 1, 55, 50), TrackParams()) is not None
    assert pair_cost(track, det(1, 1, 250, 250), TrackParams()) is None


def test_empty_frames_do_not_crash():
    tracker = track_detections([[], [], []])
    assert tracker.tracks == [] and tracker.rows() == []


def test_rows_have_track_and_parent_ids():
    frames = [[det(f, 1, 50 + f, 50)] for f in range(3)]
    rows = track_detections(frames).rows()
    assert all("track_id" in r and "parent_id" in r for r in rows)
    assert [r["frame"] for r in rows] == [0, 1, 2]


def test_weaker_midpoint_winner_does_not_block_stronger_parent():
    # The left parent's midpoint is slightly closer, but its candidate
    # fails confirmation. Score-aware ranking must let the right
    # parent claim the shared daughter instead of losing both events.
    frames = [[det(f, 1, 100, 100, area=400),
               det(f, 2, 100, 140, area=400)] for f in range(5)]
    for f in range(5, 8):
        frames.append([det(f, 1, 100, 90, area=380),
                       det(f, 2, 100, 120, area=240),
                       det(f, 3, 100, 145, area=240)])
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1
    division = tracker.divisions[0]
    parent = next(t for t in tracker.tracks
                  if t.track_id == division["parent_id"])
    assert parent.points[-1]["x"] == 140
    children = [t for t in tracker.tracks
                if t.parent_id == division["parent_id"]]
    assert sorted(t.points[0]["x"] for t in children) == [120, 145]
    left = next(t for t in tracker.tracks
                if t.points[0]["x"] == 100 and t.parent_id == 0)
    assert left.points[-1]["x"] == 90


def test_two_observations_over_three_frames_are_insufficient():
    frames = [[det(f, 1, 100, 100, area=400)] for f in range(5)]
    frames.append([det(5, 1, 100, 85, area=240),
                   det(5, 2, 100, 115, area=240)])
    frames.append([det(6, 1, 100, 85, area=240)])
    frames.append([det(7, 1, 100, 85, area=240),
                   det(7, 2, 100, 115, area=240)])
    frames.append([det(8, 1, 100, 85, area=240)])
    frames.append([det(9, 1, 100, 85, area=240)])
    tracker = track_detections(frames)
    assert tracker.divisions == []


def test_three_actual_observations_with_gap_are_sufficient():
    frames = [[det(f, 1, 100, 100, area=400)] for f in range(5)]
    frames.append([det(5, 1, 100, 85, area=240),
                   det(5, 2, 100, 115, area=240)])
    frames.append([det(6, 1, 100, 85, area=240)])
    frames.append([det(7, 1, 100, 85, area=240),
                   det(7, 2, 100, 115, area=240)])
    frames.append([det(8, 1, 100, 85, area=240),
                   det(8, 2, 100, 115, area=240)])
    frames.append([det(9, 1, 100, 85, area=240)])
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1


def test_rejected_case_b_does_not_create_forbidden_link():
    frames = [[det(f, 1, 100, 100, area=400)] for f in range(5)]
    frames.append([det(5, 1, 100, 65, area=240),
                   det(5, 2, 100, 135, area=240)])
    frames.append([])
    tracker = track_detections(frames)
    assert tracker.divisions == []
    parent = next(t for t in tracker.tracks if t.points[0]["frame"] == 0)
    assert parent.points[-1]["frame"] == 4
    assert all(t.parent_id == 0 for t in tracker.tracks)


def test_stale_track_does_not_beat_fresher_track_by_default():
    # The stale track predicts the detection exactly, but it has been
    # missing for two frames. Gap uncertainty must let the fresher
    # nearby track win instead of the stale track claiming the cell.
    frames = [
        [det(0, 1, 100, 100), det(0, 2, 100, 70)],
        [det(1, 1, 100, 78)],
        [det(2, 1, 100, 85)],
        [det(3, 1, 100, 100)],
    ]
    tracker = track_detections(frames)
    winner = next(t for t in tracker.tracks
                  if t.points[-1]["frame"] == 3)
    assert winner.points[0]["x"] == 70
    stale = next(t for t in tracker.tracks
                 if t.points[0]["x"] == 100)
    assert stale.points[-1]["frame"] == 0


def test_legitimate_gap_still_relinks_with_penalty():
    frames = [[det(0, 1, 100, 100)], [det(1, 1, 100, 103)], [],
              [det(3, 1, 100, 109)], [det(4, 1, 100, 112)]]
    tracker = track_detections(frames)
    assert len(tracker.tracks) == 1
    assert [point["frame"] for point in tracker.tracks[0].points] == \
        [0, 1, 3, 4]


def test_two_frame_parent_can_divide():
    frames = [[det(f, 1, 100, 100, area=400)] for f in range(2)]
    for f in range(2, 5):
        frames.append([det(f, 1, 92, 96, area=240),
                       det(f, 2, 108, 105, area=230)])
    tracker = track_detections(frames)
    assert len(tracker.divisions) == 1
    assert tracker.divisions[0]["frame"] == 2


def test_one_frame_parent_cannot_divide_without_relaxation():
    # With conditional relaxation disabled, a one-frame parent is
    # still barred. With it enabled (default), strong-evidence
    # one-frame parents may divide; see test_next_cycle.
    frames = [[det(0, 1, 100, 100, area=400)]]
    for f in range(1, 4):
        frames.append([det(f, 1, 92, 96, area=240),
                       det(f, 2, 108, 105, area=230)])
    strict = TrackParams(division_relaxed_min_parent_length=2)
    tracker = track_detections(frames, strict)
    assert tracker.divisions == []
