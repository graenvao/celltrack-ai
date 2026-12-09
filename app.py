"""CellTrack AI Streamlit app.

Classical segmentation plus assignment tracking for fluorescent nuclei
time-lapse images. Not a neural network.

Presentation follows a precision lab instrument style: monochrome,
burnt-orange accent, thin rules, mono labels, tabular numbers. Colors
use transparent neutrals and inherited text color so the layout reads
in both Streamlit light and dark themes.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd
import streamlit as st

from src.analysis import (msd_curve, population_over_time, population_summary,
                          step_speeds, summarize_tracks)
from src.io_utils import load_uploaded_files
from src.segmentation import SegParams, segment_sequence
from src.synthetic import make_synthetic_sequence
from src.tracking import TrackParams, track_detections
from src.visuals import (lineage_chart, msd_chart, overlay_gif_bytes,
                         overlay_png_bytes, population_chart, render_overlay,
                         speed_chart)

CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap");
:root {
  --ct-serif: "Newsreader", Georgia, "Times New Roman", Times, serif;
  --ct-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.block-container { padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1240px; }
.ct-eyebrow {
  font-family: var(--ct-mono);
  font-size: 0.68rem; letter-spacing: 0.22em; text-transform: uppercase;
  line-height: 1.6; opacity: 0.76; margin: 0 0 0.55rem 0;
}
.ct-header {
  display: grid; grid-template-columns: minmax(0, 1.12fr) minmax(20rem, 0.88fr);
  gap: 1.5rem 3rem; align-items: end;
  border-bottom: 1px solid rgba(128,128,128,0.45);
  padding-bottom: 1.4rem; margin-bottom: 1.4rem;
}
.ct-header-main { min-width: 0; }
@media (max-width: 900px) {
  .ct-header { grid-template-columns: minmax(0, 1fr); }
}
div[data-testid="stMarkdownContainer"] h1.ct-title {
  font-family: var(--ct-serif) !important;
  font-weight: 500 !important; font-size: clamp(2.4rem, 5.5vw, 3.9rem);
  line-height: 1.05; letter-spacing: -0.015em; margin: 0;
}
.ct-title .ct-dot { color: #C05621; }
.ct-subtitle { max-width: 34rem; margin: 0.85rem 0 0 0; font-size: 1rem; line-height: 1.55; opacity: 0.88; }
.ct-readout { min-width: 0; width: 100%; }
.ct-readout-grid {
  display: grid; grid-template-columns: repeat(3, 1fr);
  border-top: 1px solid rgba(128,128,128,0.45);
  border-bottom: 1px solid rgba(128,128,128,0.45);
}
.ct-readout-cell { padding: 0.65rem 0.9rem 0.7rem 0; }
.ct-readout-cell + .ct-readout-cell {
  border-left: 1px solid rgba(128,128,128,0.3); padding-left: 0.9rem;
}
.ct-readout-value {
  font-size: 1.45rem; font-variant-numeric: tabular-nums; line-height: 1.1;
}
.ct-readout-label {
  font-family: var(--ct-mono);
  font-size: 0.64rem; letter-spacing: 0.14em; text-transform: uppercase;
  opacity: 0.76; margin-top: 0.3rem;
}
.ct-readout-note { font-size: 0.78rem; line-height: 1.45; opacity: 0.8; margin-top: 0.55rem; }
.ct-strip {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr));
  border-top: 2px solid currentColor;
  border-bottom: 1px solid rgba(128,128,128,0.45);
  margin: 0.4rem 0 1.6rem 0;
}
.ct-strip-cell { padding: 0.8rem 1rem 0.85rem 0; }
.ct-strip-cell + .ct-strip-cell {
  border-left: 1px solid rgba(128,128,128,0.3); padding-left: 1rem;
}
.ct-strip-value { font-size: 1.7rem; font-variant-numeric: tabular-nums; line-height: 1.1; }
.ct-strip-value .ct-unit { font-size: 0.85rem; opacity: 0.74; }
.ct-strip-label {
  font-family: var(--ct-mono);
  font-size: 0.64rem; letter-spacing: 0.14em; text-transform: uppercase;
  opacity: 0.76; margin-top: 0.35rem;
}
.ct-section { margin: 0.6rem 0 1rem 0; }
div[data-testid="stMarkdownContainer"] h2.ct-section-title {
  font-family: var(--ct-serif) !important;
  font-weight: 400 !important; font-size: 1.55rem; margin: 0; line-height: 1.15;
}
.ct-section-note { font-size: 0.88rem; line-height: 1.5; opacity: 0.86; margin-top: 0.4rem; max-width: 46rem; }
.ct-side-label {
  font-family: var(--ct-mono);
  font-size: 0.68rem; letter-spacing: 0.22em; text-transform: uppercase;
  border-top: 1px solid rgba(128,128,128,0.45);
  padding-top: 0.9rem; margin: 1.5rem 0 0.35rem 0;
}
.ct-side-label:first-child { border-top: none; padding-top: 0; margin-top: 0.2rem; }
.ct-side-note { font-size: 0.8rem; line-height: 1.45; opacity: 0.8; margin-bottom: 0.7rem; }
.ct-source-note {
  border-left: 2px solid #C05621; padding: 0.15rem 0 0.15rem 0.9rem;
  font-size: 0.9rem; line-height: 1.55; margin-bottom: 1.2rem; max-width: 52rem;
}
.ct-source-note .ct-eyebrow { color: #C05621; opacity: 1; margin-bottom: 0.3rem; }
div[data-testid="stTabs"] [role="tablist"] {
  gap: 1.6rem; border-bottom: 1px solid rgba(128,128,128,0.45);
}
div[data-testid="stTabs"] [role="tab"] {
  font-family: var(--ct-mono);
  font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
  padding: 0.55rem 0.1rem;
}
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: #C05621; }
div[data-testid="stButton"] > button,
div[data-testid="stDownloadButton"] > button {
  border-radius: 2px; border: 1px solid rgba(128,128,128,0.55);
  background: transparent; color: inherit;
  font-family: var(--ct-mono);
  font-size: 0.72rem; letter-spacing: 0.06em; text-transform: uppercase;
  padding: 0.55rem 0.7rem; width: 100%; height: auto; min-height: 2.5rem;
  white-space: normal; line-height: 1.35;
}
div[data-testid="stButton"] > button p,
div[data-testid="stDownloadButton"] > button p {
  white-space: normal; overflow-wrap: break-word; line-height: 1.35;
}
div[data-testid="stButton"] > button:hover,
div[data-testid="stDownloadButton"] > button:hover {
  border-color: #C05621; color: #C05621;
}
div[data-testid="stImage"] img {
  border: 1px solid rgba(128,128,128,0.45); border-radius: 2px;
}
div[data-testid="stDataFrame"] {
  border: 1px solid rgba(128,128,128,0.35); border-radius: 2px;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
</style>
"""


def header() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        """
<div class="ct-header">
  <div class="ct-header-main">
    <p class="ct-eyebrow">Time-lapse cell tracking / Fluorescence nuclei</p>
    <h1 class="ct-title" style='font-family: Newsreader, Georgia, "Times New Roman", Times, serif; font-weight: 500;'>CellTrack AI<span class="ct-dot">.</span></h1>
    <p class="ct-subtitle">Tracks each nucleus through a time-lapse
    sequence, records division lineage, and measures how cells move.
    Classical computer vision with global assignment tracking. No neural
    network.</p>
  </div>
  <div class="ct-readout">
    <p class="ct-eyebrow">Evaluation readout</p>
    <div class="ct-readout-grid">
      <div class="ct-readout-cell">
        <div class="ct-readout-value">0.905</div>
        <div class="ct-readout-label">Link F1</div>
      </div>
      <div class="ct-readout-cell">
        <div class="ct-readout-value">0.919</div>
        <div class="ct-readout-label">Detection F1</div>
      </div>
      <div class="ct-readout-cell">
        <div class="ct-readout-value">0.648</div>
        <div class="ct-readout-label">Division F1</div>
      </div>
    </div>
    <p class="ct-readout-note">CTC Fluo-N2DL-HeLa sequence 02, held out
    from tuning. Plain metric definitions, not an official CTC
    score.</p>
  </div>
</div>
""",
        unsafe_allow_html=True)


def section(eyebrow: str, title: str, note: str = "") -> None:
    note_html = f'<p class="ct-section-note">{note}</p>' if note else ""
    st.markdown(
        f'<div class="ct-section"><p class="ct-eyebrow">{eyebrow}</p>'
        f'<h2 class="ct-section-title" style="font-family: Newsreader, '
        f'Georgia, serif; font-weight: 400;">{title}</h2>{note_html}</div>',
        unsafe_allow_html=True)


def metric_strip(summary: dict) -> None:
    cells = [
        ("Frames", f"{summary['n_frames']}"),
        ("Tracks", f"{summary['n_tracks']}"),
        ("Divisions", f"{summary['n_divisions']}"),
        ("Cells, first to last",
         f"{summary['cells_first_frame']} to {summary['cells_last_frame']}"),
        ("Median speed",
         f"{summary['median_mean_speed_px_per_frame']}"
         '<span class="ct-unit"> px/frame</span>'),
    ]
    body = "".join(
        f'<div class="ct-strip-cell"><div class="ct-strip-value">{value}'
        f'</div><div class="ct-strip-label">{label}</div></div>'
        for label, value in cells)
    st.markdown(f'<div class="ct-strip">{body}</div>',
                unsafe_allow_html=True)


def sidebar_label(text: str, note: str = "") -> None:
    st.markdown(f'<p class="ct-side-label">{text}</p>',
                unsafe_allow_html=True)
    if note:
        st.markdown(f'<p class="ct-side-note">{note}</p>',
                    unsafe_allow_html=True)


st.set_page_config(page_title="CellTrack AI", layout="wide")
header()

with st.sidebar:
    sidebar_label("Data", "Start with the simulated demo, or upload your "
                          "own fluorescence time-lapse.")
    source = st.radio("Sequence", ["Synthetic demo", "Upload frames"])
    uploaded = None
    if source == "Upload frames":
        uploaded = st.file_uploader(
            "ZIP of frames, multi-page TIFF, or multiple PNG/JPG/TIF frames",
            type=["zip", "tif", "tiff", "png", "jpg", "jpeg"],
            accept_multiple_files=True)
    sidebar_label("Segmentation", "How nuclei are found in each frame.")
    threshold_factor = st.slider("Threshold factor", 0.05, 1.5, 0.18, 0.01,
                                 help="Multiplier on the Otsu threshold. "
                                      "Lower keeps dimmer nuclei.")
    min_area = st.slider("Minimum nucleus area (pixels)", 10, 600, 110, 10)
    min_peak_distance = st.slider("Watershed seed spacing (pixels)", 3, 30, 10)
    sidebar_label("Tracking", "How detections are linked across frames.")
    max_distance = st.slider("Max step distance (pixels/frame)", 5, 80, 30)
    max_gap = st.slider("Gap closing (missing frames)", 0, 4, 2)
    sidebar_label("Calibration", "Optional. Leave at zero to keep results "
                                 "in pixels and frames.")
    pixel_size = st.number_input("Pixel size (um per pixel, 0 = unset)",
                                 min_value=0.0, value=0.0, step=0.01)
    frame_interval = st.number_input("Frame interval (minutes, 0 = unset)",
                                     min_value=0.0, value=0.0, step=0.1)


@st.cache_data(show_spinner=False)
def run_pipeline(frames_key: str, frames: list, seg: SegParams,
                 track: TrackParams):
    detections, label_images = segment_sequence(frames, seg)
    tracker = track_detections(detections, track)
    return label_images, tracker.rows(), tracker.divisions


frames = None
if source == "Synthetic demo":
    st.markdown(
        '<div class="ct-source-note"><p class="ct-eyebrow">Synthetic demo'
        '</p>Built-in simulated sequence. These are simulated blobs, not '
        'microscopy data. Two cells divide during the sequence.</div>',
        unsafe_allow_html=True)
    frames = list(make_synthetic_sequence())
    frames_key = "synthetic"
elif uploaded:
    try:
        files = [(f.name, f.getvalue()) for f in uploaded]
        frames = load_uploaded_files(files)
        frames_key = hashlib.sha256(
            b"".join(data for _, data in files)).hexdigest()
    except Exception as error:
        st.error(str(error))
else:
    section("No sequence loaded", "Upload a frame sequence to begin",
            "Or switch to the synthetic demo in the sidebar.")

if frames:
    seg_params = SegParams(threshold_factor=threshold_factor,
                           min_area=min_area,
                           min_peak_distance=min_peak_distance)
    track_params = TrackParams(max_distance=float(max_distance),
                               max_gap=max_gap)
    with st.spinner("Segmenting and tracking..."):
        label_images, rows, divisions = run_pipeline(
            frames_key, frames, seg_params, track_params)
    summary = population_summary(rows, divisions, len(frames))
    metric_strip(summary)

    tab_view, tab_motility, tab_tracks, tab_methods = st.tabs(
        ["Frame viewer", "Population and motility", "Tracks and lineage",
         "Methods and limits"])

    with tab_view:
        section("Instrument panel", "Frame viewer",
                "Outlines mark segmented nuclei. Numbers are track IDs. "
                "Short trails show recent movement.")
        frame_index = st.slider("Frame", 0, len(frames) - 1, 0)
        view_col, side_col = st.columns([0.74, 0.26], gap="large")
        with view_col:
            st.image(render_overlay(frames[frame_index],
                                    label_images[frame_index], rows,
                                    frame_index),
                     caption=f"Frame {frame_index} of {len(frames) - 1}: "
                             "outlines, track IDs and recent trails")
        with side_col:
            sidebar_label("Export")
            st.download_button(
                "Annotated frame PNG",
                overlay_png_bytes(frames[frame_index],
                                  label_images[frame_index],
                                  rows, frame_index),
                file_name=f"celltrack_frame{frame_index}.png",
                mime="image/png")
            if st.button("Prepare GIF"):
                st.download_button(
                    "Animated GIF",
                    overlay_gif_bytes(frames, label_images, rows),
                    file_name="celltrack.gif", mime="image/gif")
            st.caption("Check this overlay before trusting any number. "
                       "Merged outlines and swapped IDs are visible here "
                       "first.")

    with tab_motility:
        section("Population", "Growth and movement",
                "Counts per frame, the spread of step speeds, and mean "
                "squared displacement over time.")
        left, right = st.columns(2, gap="large")
        left.plotly_chart(population_chart(
            population_over_time(rows, len(frames))), width="stretch")
        right.plotly_chart(speed_chart(step_speeds(rows)),
                           width="stretch")
        st.plotly_chart(msd_chart(msd_curve(rows)), width="stretch")
        st.caption("MSD is the mean squared displacement at each lag. A "
                   "steeper curve means cells spread faster. It is a "
                   "summary of movement, not a diffusion coefficient fit.")

    with tab_tracks:
        section("Lineage", "Tracks and divisions",
                "One row per track segment. Orange lineage rows were born "
                "by division; the parent ID is recorded on each child.")
        summaries = summarize_tracks(
            rows,
            pixel_size_um=pixel_size or None,
            frame_interval_min=frame_interval or None)
        summary_df = pd.DataFrame(summaries)
        display_columns = [
            "track_id", "parent_id", "start_frame", "end_frame",
            "duration_frames", "path_length_px", "displacement_px",
            "mean_speed_px_per_frame", "max_speed_px_per_frame",
            "straightness", "mean_area_px", "area_change_pct",
        ]
        display_columns += [c for c in summary_df.columns
                            if c not in display_columns + ["n_points"]]
        summary_df = summary_df[display_columns]

        def highlight_division_born(row):
            if row["parent_id"]:
                return ["background-color: rgba(192, 86, 33, 0.18); "
                        "font-weight: 600"] * len(row)
            return [""] * len(row)

        st.dataframe(
            summary_df.style.apply(highlight_division_born, axis=1),
            width="stretch", hide_index=True,
            column_config={
                "track_id": st.column_config.NumberColumn(
                    "Track", width="small", format="%d"),
                "parent_id": st.column_config.NumberColumn(
                    "Parent", width="small", format="%d"),
                "start_frame": st.column_config.NumberColumn(
                    "Start", width="small", format="%d"),
                "end_frame": st.column_config.NumberColumn(
                    "End", width="small", format="%d"),
                "duration_frames": st.column_config.NumberColumn(
                    "Frames", width="small", format="%d"),
                "path_length_px": st.column_config.NumberColumn(
                    "Path px", width="small", format="%.1f"),
                "displacement_px": st.column_config.NumberColumn(
                    "Displ. px", width="small", format="%.1f"),
                "mean_speed_px_per_frame": st.column_config.NumberColumn(
                    "Mean speed", width="small", format="%.3f"),
                "max_speed_px_per_frame": st.column_config.NumberColumn(
                    "Max speed", width="small", format="%.3f"),
                "straightness": st.column_config.NumberColumn(
                    "Straight.", width="small", format="%.3f"),
                "mean_area_px": st.column_config.NumberColumn(
                    "Mean area", width="small", format="%.0f"),
                "area_change_pct": st.column_config.NumberColumn(
                    "Area chg %", width="small", format="%.1f"),
            })
        st.plotly_chart(lineage_chart(rows, divisions),
                        width="stretch")
        if divisions:
            st.write("Division events (frame, parent track, child tracks):")
            st.dataframe(pd.DataFrame(divisions), width="stretch")
        export_left, export_right = st.columns(2, gap="large")
        tracks_df = pd.DataFrame(rows)
        with export_left:
            st.download_button("Download tracks CSV",
                               tracks_df.to_csv(index=False),
                               file_name="celltrack_tracks.csv",
                               mime="text/csv")
        with export_right:
            st.download_button(
                "Download summary JSON",
                json.dumps({"population": summary, "tracks": summaries,
                            "divisions": divisions}, indent=2),
                file_name="celltrack_summary.json",
                mime="application/json")

    with tab_methods:
        section("Reference", "Methods and limits")
        st.markdown("""
### How it works
1. Each frame is background-corrected with a wide Gaussian, smoothed,
   thresholded, and split with a distance-transform watershed so touching
   nuclei become separate detections.
2. Detections are linked frame to frame with the Hungarian algorithm.
   The matching cost combines predicted distance with changes in area,
   intensity and shape. Tracks can survive a few missing frames.
3. When one track best explains two detections in the next frame, the
   parent segment ends and two child segments start. The parent ID is
   kept, so the lineage can be read back. Daughter centres must be well
   separated relative to the parent size, which rejects most split
   detections, and both children must persist for a few frames or the
   division is undone.

### Metric definitions
Path length is the sum of step lengths. Displacement is the straight
distance from first to last position. Mean speed is path length divided
by elapsed frames. Straightness is displacement divided by path length.
Area change compares the mean area of the last three points with the
first three. MSD averages squared displacement over all track pairs of
points separated by each lag.

### Limits
This is classical computer vision plus assignment tracking, not a neural
network and not a clinical tool. It works best on fluorescent
nuclei-like images with clear contrast. Dense touching cells, low
signal, large jumps between frames, cells entering or leaving the field,
and divisions can all cause missed detections, merged cells, identity
swaps or false divisions. Check the overlay before trusting numbers.
For research and education only.
""")
