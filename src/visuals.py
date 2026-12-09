"""Overlay rendering and Plotly charts. Monochrome with burnt orange."""
from __future__ import annotations

import io

import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries

from .analysis import group_tracks
from .segmentation import normalize, to_grayscale

ACCENT = "#C05621"
GREY = "#8A8A8A"
# Mid grey instead of near-black so lines stay visible on dark themes.
DARK = "#8A8A8A"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
SERIF = "Georgia, 'Times New Roman', Times, serif"


def _style(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family=SERIF, size=17, color=GREY),
                   x=0, xanchor="left"),
        xaxis_title=x_title, yaxis_title=y_title,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO, color=GREY, size=11),
        margin=dict(l=55, r=20, t=55, b=50),
        height=340, showlegend=False,
        hoverlabel=dict(bgcolor="rgba(40,40,40,0.92)", bordercolor=ACCENT,
                        font=dict(family=MONO, color="#F2F2F2", size=11)))
    axis = dict(gridcolor="rgba(128,128,128,0.18)", zeroline=False,
                linecolor="rgba(128,128,128,0.45)", tickfont=dict(size=10),
                title_font=dict(size=10))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def population_chart(population: list[dict]) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=[p["frame"] for p in population], y=[p["cells"] for p in population],
        mode="lines+markers", line=dict(color=ACCENT, width=2),
        marker=dict(size=4, color=ACCENT)))
    return _style(fig, "Cells per frame", "Frame", "Cells")


def speed_chart(speeds: list[float]) -> go.Figure:
    fig = go.Figure(go.Histogram(
        x=speeds, nbinsx=24, marker_color=ACCENT, opacity=0.88,
        marker_line=dict(color="rgba(128,128,128,0.5)", width=0.5)))
    return _style(fig, "Step speed distribution", "Pixels per frame", "Steps")


def msd_chart(msd: list[dict]) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=[m["lag_frames"] for m in msd], y=[m["msd_px2"] for m in msd],
        mode="lines+markers", line=dict(color=GREY, width=2),
        marker=dict(size=5, color=ACCENT)))
    return _style(fig, "Mean squared displacement", "Lag (frames)",
                  "MSD (pixels squared)")


def lineage_chart(rows: list[dict], divisions: list[dict]) -> go.Figure:
    fig = go.Figure()
    grouped = group_tracks(rows)
    parent_of = {}
    for division in divisions:
        for child in division["child_ids"]:
            parent_of[child] = division["parent_id"]
    for track_id, points in sorted(grouped.items()):
        start, end = points[0]["frame"], points[-1]["frame"]
        fig.add_trace(go.Scatter(
            x=[start, end], y=[track_id, track_id], mode="lines",
            line=dict(color=ACCENT if track_id in parent_of else DARK,
                      width=3),
            hovertemplate=f"Track {track_id}<br>Frames {start} to {end}"
                          "<extra></extra>"))
        if track_id in parent_of:
            fig.add_trace(go.Scatter(
                x=[start, start], y=[parent_of[track_id], track_id],
                mode="lines", line=dict(color=GREY, width=1, dash="dot"),
                hoverinfo="skip"))
    fig = _style(fig, "Track lineage (orange tracks were born by division)",
                 "Frame", "Track ID")
    fig.update_layout(height=max(340, 22 * len(grouped)))
    return fig


def render_overlay(frame: np.ndarray, labels: np.ndarray, rows: list[dict],
                   frame_index: int, trail_length: int = 12) -> Image.Image:
    """Grayscale frame with orange outlines, track IDs and trails."""
    gray = (normalize(to_grayscale(frame)) * 255).astype(np.uint8)
    image = Image.fromarray(gray).convert("RGB")
    pixels = np.asarray(image).copy()
    boundaries = find_boundaries(labels, mode="thick")
    pixels[boundaries] = (192, 86, 33)
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    grouped = group_tracks(rows)
    current = {r["label"]: r for r in rows if r["frame"] == frame_index}
    for track_id, points in grouped.items():
        trail = [p for p in points
                 if frame_index - trail_length <= p["frame"] <= frame_index]
        if len(trail) > 1 and trail[-1]["frame"] == frame_index:
            draw.line([(p["x"], p["y"]) for p in trail],
                      fill=(192, 86, 33), width=2)
    for row in current.values():
        # Dark halo keeps IDs readable on bright nuclei.
        draw.text((row["x"] + 4, row["y"] - 6), str(row["track_id"]),
                  fill=(255, 190, 120), stroke_width=2,
                  stroke_fill=(20, 20, 20))
    return image


def overlay_png_bytes(frame, labels, rows, frame_index) -> bytes:
    buffer = io.BytesIO()
    render_overlay(frame, labels, rows, frame_index).save(buffer, "PNG")
    return buffer.getvalue()


def overlay_gif_bytes(frames, label_images, rows, max_frames: int = 60,
                      max_width: int = 640) -> bytes:
    images = []
    step = max(1, len(frames) // max_frames)
    for i in range(0, len(frames), step):
        image = render_overlay(frames[i], label_images[i], rows, i)
        if image.width > max_width:
            ratio = max_width / image.width
            image = image.resize((max_width, int(image.height * ratio)))
        images.append(image)
    buffer = io.BytesIO()
    images[0].save(buffer, "GIF", save_all=True, append_images=images[1:],
                   duration=160, loop=0)
    return buffer.getvalue()
