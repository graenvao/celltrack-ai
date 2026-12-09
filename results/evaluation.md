# Evaluation results

Dataset: Cell Tracking Challenge Fluo-N2DL-HeLa training data.
Defaults were tuned on sequence 01 only. Sequence 02 uses the same
defaults and is held out from tuning, although it has been
evaluated in earlier passes. Scores use the plain
definitions in `src/evaluation.py`. They are not official CTC
TRA or SEG scores.

| Sequence | Role | Frames | Detection F1 | Link F1 | Division F1 | Mostly tracked | Runtime (s) |
|---|---|---|---|---|---|---|---|
| 01 | tuning | 92 | 0.9246 | 0.9135 | 0.8772 | 0.8113 | 31.8 |
| 02 | held_out | 92 | 0.9193 | 0.9051 | 0.648 | 0.8294 | 58.5 |

Full precision, recall and counts are in `evaluation.json` in this folder.
