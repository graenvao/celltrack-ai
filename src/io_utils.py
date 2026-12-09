"""Loading uploaded frame sequences with size guards."""
from __future__ import annotations

import io
import re
import zipfile

import numpy as np
from PIL import Image

MAX_FRAMES = 200
MAX_PIXELS_PER_FRAME = 2048 * 2048
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def natural_key(name: str):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", name)]


def _check_frame(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[-1] not in (3, 4):
        arr = arr[0]
    pixels = arr.shape[0] * arr.shape[1] if arr.ndim >= 2 else 0
    if pixels > MAX_PIXELS_PER_FRAME:
        raise ValueError(
            f"{name} is {arr.shape[1]}x{arr.shape[0]}, above the "
            f"2048x2048 limit. Downscale the frames and try again.")
    return arr


def decode_image_bytes(data: bytes, name: str) -> list[np.ndarray]:
    """Decode one image file. Multi-page TIFFs return every page."""
    if name.lower().endswith((".tif", ".tiff")):
        import tifffile
        arr = tifffile.imread(io.BytesIO(data))
        arr = np.asarray(arr)
        if arr.ndim == 2:
            return [_check_frame(arr, name)]
        if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] > 4:
            return [_check_frame(arr, name)]
        if arr.ndim >= 3:
            return [_check_frame(page, name) for page in arr]
        raise ValueError(f"Could not read {name} as an image.")
    with Image.open(io.BytesIO(data)) as image:
        frames = []
        try:
            n = image.n_frames
        except Exception:
            n = 1
        for i in range(n):
            image.seek(i)
            frames.append(_check_frame(np.asarray(image), name))
        return frames


def load_zip_frames(data: bytes) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = [n for n in archive.namelist()
                 if n.lower().endswith(IMAGE_EXTENSIONS)
                 and not n.split("/")[-1].startswith(".")]
        if not names:
            raise ValueError("The ZIP contains no PNG, JPG or TIFF frames.")
        for name in sorted(names, key=natural_key):
            frames.extend(decode_image_bytes(archive.read(name), name))
            if len(frames) > MAX_FRAMES:
                raise ValueError(f"Sequence is longer than {MAX_FRAMES} frames.")
    return frames


def load_uploaded_files(files: list[tuple[str, bytes]]) -> list[np.ndarray]:
    """files: list of (filename, bytes). Returns frames in natural order."""
    if not files:
        raise ValueError("No files were uploaded.")
    frames: list[np.ndarray] = []
    for name, data in sorted(files, key=lambda f: natural_key(f[0])):
        if name.lower().endswith(".zip"):
            frames.extend(load_zip_frames(data))
        elif name.lower().endswith(IMAGE_EXTENSIONS):
            frames.extend(decode_image_bytes(data, name))
        else:
            raise ValueError(f"Unsupported file type: {name}")
        if len(frames) > MAX_FRAMES:
            raise ValueError(f"Sequence is longer than {MAX_FRAMES} frames.")
    if len(frames) < 2:
        raise ValueError("Tracking needs at least 2 frames.")
    shapes = {(f.shape[0], f.shape[1]) for f in frames}
    if len(shapes) > 1:
        raise ValueError(f"Frames have different sizes: {sorted(shapes)}")
    return frames
