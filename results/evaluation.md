# Evaluation results

Dataset: Cell Tracking Challenge Fluo-N2DL-HeLa training data.
Defaults were tuned on sequence 01 only. Sequence 02 uses the same
defaults and is held out from tuning, although it has been
evaluated in earlier passes. Scores use the plain
definitions in `src/evaluation.py`. They are not official CTC
TRA or SEG scores.

| Sequence | Role | Frames | Detection F1 | Link F1 | Division F1 | Mostly tracked | Runtime (s) |
|---|---|---|---|---|---|---|---|
| 01 | tuning | 92 | 0.9246 | 0.9136 | 0.9091 | 0.8075 | 25.9 |
| 02 | held_out | 92 | 0.9193 | 0.9057 | 0.6861 | 0.8175 | 47.2 |

Full precision, recall and counts are in `evaluation.json` in this folder.
