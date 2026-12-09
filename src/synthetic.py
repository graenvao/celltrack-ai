"""Deterministic synthetic fluorescence sequence for the built-in demo.

Cells are Gaussian blobs that drift and jitter. Two cells divide at known
frames so division detection can be checked. This data is synthetic and
is labelled as such everywhere it is shown. It is not microscopy data.
"""
from __future__ import annotations

import numpy as np

DIVISION_FRAMES = (12, 20)


def make_synthetic_sequence(n_frames: int = 30, size: int = 256,
                            seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Each cell: [y, x, vy, vx, radius, intensity, divide_frame or -1]
    cells = []
    starts = [(50, 55), (60, 180), (120, 90), (150, 200),
              (200, 60), (205, 165), (95, 130), (175, 120)]
    for i, (y, x) in enumerate(starts):
        vy, vx = rng.normal(0, 0.7, 2)
        divide = DIVISION_FRAMES[0] if i == 2 else \
            DIVISION_FRAMES[1] if i == 5 else -1
        cells.append([float(y), float(x), float(vy), float(vx),
                      float(rng.uniform(9, 12)), float(rng.uniform(0.75, 1.0)),
                      divide])
    yy, xx = np.mgrid[0:size, 0:size]
    frames = []
    for frame in range(n_frames):
        image = rng.normal(0.03, 0.012, (size, size)).astype(np.float32)
        # Uneven background, like real fluorescence images.
        image += (0.04 * np.exp(-((yy - 40) ** 2 + (xx - 220) ** 2)
                                 / (2 * 90.0 ** 2))).astype(np.float32)
        new_cells = []
        for cell in cells:
            y, x, vy, vx, radius, intensity, divide = cell
            if divide == frame:
                for sign in (-1, 1):
                    new_cells.append([
                        y + sign * radius * 0.85, x - sign * radius * 0.6,
                        vy + sign * 0.8, vx - sign * 0.5,
                        radius * 0.78, intensity, -1])
                continue
            new_cells.append(cell)
        cells = new_cells
        for cell in cells:
            y, x, vy, vx, radius, intensity, _ = cell
            image += (intensity * np.exp(
                -((yy - y) ** 2 + (xx - x) ** 2)
                / (2 * (radius / 1.7) ** 2))).astype(np.float32)
            cell[0] = float(np.clip(y + vy + rng.normal(0, 0.35), 18, size - 18))
            cell[1] = float(np.clip(x + vx + rng.normal(0, 0.35), 18, size - 18))
            cell[2] = float(np.clip(vy + rng.normal(0, 0.08), -1.6, 1.6))
            cell[3] = float(np.clip(vx + rng.normal(0, 0.08), -1.6, 1.6))
        frames.append(np.clip(image * 4000, 0, 65535).astype(np.uint16))
    return np.stack(frames)
