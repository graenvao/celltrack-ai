# CellTrack AI

CellTrack AI tracks fluorescent nuclei through a time-lapse sequence. It
keeps a stable identity for each cell across frames, records division
events with parent and child track IDs, and measures how cells move:
speed, path length, displacement, straightness, area change, population
growth and mean squared displacement.

Earlier projects of mine worked on single images or single sequences of
DNA: counting cells in one frame, segmenting one scan, scoring one guide.
This project adds the time dimension. The hard part is no longer finding
a cell once. It is deciding which detection in the next frame is the same
cell, what to do when a cell is missed for a frame, and how to record a
division so the lineage stays readable.

## Live demo

Try it here: https://graenvao-celltrack-ai.streamlit.app/

The demo opens on a synthetic 30-frame sequence, clearly labelled as
simulated, where 8 cells grow to 10 through 2 divisions. You can also
upload your own time-lapse as a ZIP of frames, a multi-page TIFF, or a
set of frame images.

## What it does

- Segments nuclei in each frame with background correction, thresholding
  and a distance-transform watershed that splits touching nuclei.
- Links detections frame to frame with the Hungarian algorithm. The
  matching cost combines predicted distance with changes in area,
  intensity and shape.
- Closes gaps of up to 2 missing frames using a constant-velocity
  prediction.
- Detects divisions: when one track best explains two detections in the
  next frame, the parent segment ends and two child segments start with
  the parent ID recorded. Daughter centres must be well separated
  relative to the parent size, both children must persist for a few
  frames, and a divided parent is never matched again. Each candidate
  division also has to pass a confirmation score: a dividing nucleus
  tends to look smaller and brighter in its final frame than in its
  recent history, its daughters have similar areas, their combined
  area is not excessive, and their midpoint stays near the predicted
  parent position. That score is what rejects most cases of a
  continuing cell paired with a nearby unrelated cell.
- Shows an annotated frame viewer with outlines, track IDs and trails,
  a population growth chart, a speed distribution, an MSD curve, a track
  table and a lineage chart.
- Exports tracks as CSV, a summary as JSON, an annotated frame as PNG
  and the sequence as an animated GIF.

## Run the demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens with a built-in synthetic demo sequence: 30 frames, 8 cells
at the start, 10 at the end, with 2 divisions. It is simulated data and
is labelled as such in the app. You can also upload your own sequence as
a ZIP of frames, a multi-page TIFF, or multiple PNG, JPG or TIFF frames.
Sequences are capped at 200 frames and 2048 by 2048 pixels per frame.

## Method in short

This is classical computer vision plus assignment tracking. There is no
neural network and no training step. Segmentation defaults were tuned on
one benchmark sequence (see below) and then frozen. Key defaults:
background subtraction with a Gaussian of sigma 15, Otsu threshold scaled
by 0.18, minimum nucleus area 110 pixels, watershed seed spacing 10
pixels, maximum step distance 30 pixels per frame, gap closing up to 2
frames with an assignment uncertainty penalty of 0.6 per missing frame,
daughter separation at least 0.75 times the parent equivalent
diameter, parent segments of at least 2 frames, both daughters observed
for at least 3 frames, division candidates allowed up to 45 pixels from
the predicted parent position, and a division confirmation score floor
of -0.9. Competing division candidates are ranked by that same score,
with midpoint distance only as a tie-break. The score adds the
log intensity trend minus the log area trend of the parent's final
frame against its recent history, then subtracts penalties for unequal
daughter areas, combined daughter area above 1.4 times the parent, and
midpoint distance from the predicted parent position. The main
segmentation and tracking controls can be changed in the app sidebar.

Metric definitions are written out in the app and in `src/analysis.py`.
Mean speed is path length divided by elapsed frames. Straightness is
displacement divided by path length. MSD averages squared displacement
over all pairs of points separated by each lag. If you enter a pixel size
and frame interval, speeds are also reported in micrometres per minute.

## Evaluation

Benchmark: the Cell Tracking Challenge training dataset
Fluo-N2DL-HeLa (fluorescent nuclei of HeLa cells, 92 frames per sequence,
700 by 1100 pixels). Defaults were tuned on sequence 01 only. Sequence
02 was run afterwards with the same defaults and is held out from
tuning. Nothing was tuned on sequence 02, although it has been
evaluated in earlier passes, so it is a tuning-held-out sequence
rather than a never-seen test set.

Scores use plain definitions from `src/evaluation.py`. A detection
matches a ground-truth marker if the marker overlaps the predicted mask,
matched one-to-one by overlap size. A link is a pair of detections in
consecutive frames from one track, correct if both ends match
ground-truth detections that are linked. A division matches only if the
parent and both children map to the correct ground-truth tracks, which
is a strict rule. Mostly tracked is the share of ground-truth tracks
where one predicted track covers at least 80 percent of the track
length. These are not the official CTC TRA or SEG scores.

| Sequence | Role | Frames | Detection P / R / F1 | Link P / R / F1 | Division P / R / F1 | Mostly tracked | Runtime |
|---|---|---|---|---|---|---|---|
| 01 | tuning | 92 | 0.922 / 0.928 / 0.925 | 0.915 / 0.912 / 0.914 | 0.976 / 0.851 / 0.909 | 0.808 | 26 s |
| 02 | held out | 92 | 0.892 / 0.949 / 0.919 | 0.883 / 0.930 / 0.906 | 0.698 / 0.675 / 0.686 | 0.818 | 47 s |

Detection and linking hold up well on the denser held-out sequence.
Division detection is still the weakest part, and it is harder on the
denser held-out sequence than on the tuning sequence. On the tuning
sequence only 2 of 82 predicted divisions are false, both a continuing
cell paired with a nearby unrelated cell. A failure funnel over the 94
ground-truth divisions on sequence 01 attributes the 14 misses to
segmentation misses at an endpoint (6), geometry gates (4), a parent
segment that is still too short (2), a daughter claimed by another
track (1), and the confirmation score (1). The strict matching rule
also gives no partial credit when one child is wrong. Full counts are
in `results/evaluation.json`. To reproduce, download the dataset from
the Cell Tracking Challenge website, unzip it under `data/raw/`, and
run `python scripts/evaluate.py` for sequence 01. Sequence 02 requires
the explicit held-out opt-in:
`python scripts/evaluate.py --sequence 02 --include-held-out`.
The sequence 01 funnel can be reproduced with
`python scripts/diagnose_divisions.py`.

Dataset credit: Cell Tracking Challenge, Fluo-N2DL-HeLa training data,
https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DL-HeLa.zip
Please check the Cell Tracking Challenge terms before redistributing
the data. The frames are not included in this repository.

## Limits

- Works best on fluorescent nuclei-like images with clear contrast.
- Dense touching cells can merge or split, which breaks identities.
- Low signal, large jumps between frames, and cells entering or leaving
  the field can cause missed detections and identity swaps.
- Division calls need checking against the overlay before use.
- For research and education only. Not a clinical tool.

## Project structure

```
app.py                  Streamlit app
src/segmentation.py     Per-frame nuclei segmentation
src/tracking.py         Assignment tracking, gap closing, divisions
src/analysis.py         Motility and population metrics
src/evaluation.py       Detection, link and division scoring
src/diagnostics.py      Division failure-funnel instrumentation
src/synthetic.py        Deterministic synthetic demo sequence
src/io_utils.py         Upload loading with size guards
src/visuals.py          Overlays and charts
scripts/evaluate.py     Benchmark evaluation on CTC data
scripts/diagnose_divisions.py  Division failure funnel
results/                Evaluation JSON and summary tables
tests/                  65 pytest tests
```

Run the tests with `python -m pytest -q`.

## Author

Muhammad Revo Akbar Alrasyid (Revo), Bioengineering student at Dalian
University of Technology.
