"""CellTrack AI Streamlit app.

Classical segmentation plus assignment tracking for fluorescent nuclei
time-lapse images. Not a neural network.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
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

st.set_page_config(page_title="CellTrack AI", layout="wide")
st.title("CellTrack AI")
st.caption("Track fluorescent nuclei through time: identity, division "
           "lineage and motility. Classical computer vision with global "
           "assignment tracking. No neural network.")

with st.sidebar:
    st.header("Data")
    source = st.radio("Sequence", ["Synthetic demo", "Upload frames"])
    uploaded = None
    if source == "Upload frames":
        uploaded = st.file_uploader(
            "ZIP of frames, multi-page TIFF, or multiple PNG/JPG/TIF frames",
            type=["zip", "tif", "tiff", "png", "jpg", "jpeg"],
            accept_multiple_files=True)
    st.header("Segmentation")
    threshold_factor = st.slider("Threshold factor", 0.05, 1.5, 0.18, 0.01,
                                 help="Multiplier on the Otsu threshold. "
                                      "Lower keeps dimmer nuclei.")
    min_area = st.slider("Minimum nucleus area (pixels)", 10, 600, 110, 10)
    min_peak_distance = st.slider("Watershed seed spacing (pixels)", 3, 30, 10)
    st.header("Tracking")
    max_distance = st.slider("Max step distance (pixels/frame)", 5, 80, 30)
    max_gap = st.slider("Gap closing (missing frames)", 0, 4, 2)
    st.header("Calibration (optional)")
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
    st.info("Built-in synthetic demo sequence. These are simulated blobs, "
            "not microscopy data. Two cells divide during the sequence.")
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
    st.write("Upload a frame sequence to begin, or switch to the synthetic "
             "demo in the sidebar.")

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
    cols = st.columns(5)
    cols[0].metric("Frames", summary["n_frames"])
    cols[1].metric("Tracks", summary["n_tracks"])
    cols[2].metric("Divisions", summary["n_divisions"])
    cols[3].metric("Cells, first to last frame",
                   f"{summary['cells_first_frame']} to "
                   f"{summary['cells_last_frame']}")
    cols[4].metric("Median speed (px/frame)",
                   summary["median_mean_speed_px_per_frame"])

    tab_view, tab_motility, tab_tracks, tab_methods = st.tabs(
        ["Frame viewer", "Population and motility", "Tracks and lineage",
         "Methods and limits"])

    with tab_view:
        frame_index = st.slider("Frame", 0, len(frames) - 1, 0)
        st.image(render_overlay(frames[frame_index],
                                label_images[frame_index], rows, frame_index),
                 caption=f"Frame {frame_index}: outlines, track IDs and "
                         "recent trails")
        st.download_button(
            "Download annotated frame PNG",
            overlay_png_bytes(frames[frame_index], label_images[frame_index],
                              rows, frame_index),
            file_name=f"celltrack_frame{frame_index}.png", mime="image/png")
        if st.button("Prepare animated GIF"):
            st.download_button(
                "Download animated GIF",
                overlay_gif_bytes(frames, label_images, rows),
                file_name="celltrack.gif", mime="image/gif")

    with tab_motility:
        left, right = st.columns(2)
        left.plotly_chart(population_chart(
            population_over_time(rows, len(frames))), width="stretch")
        right.plotly_chart(speed_chart(step_speeds(rows)),
                           width="stretch")
        st.plotly_chart(msd_chart(msd_curve(rows)), width="stretch")
        st.caption("MSD is the mean squared displacement at each lag. A "
                   "steeper curve means cells spread faster. It is a "
                   "summary of movement, not a diffusion coefficient fit.")

    with tab_tracks:
        summaries = summarize_tracks(
            rows,
            pixel_size_um=pixel_size or None,
            frame_interval_min=frame_interval or None)
        st.dataframe(pd.DataFrame(summaries), width="stretch")
        st.plotly_chart(lineage_chart(rows, divisions),
                        width="stretch")
        if divisions:
            st.write("Division events (frame, parent track, child tracks):")
            st.dataframe(pd.DataFrame(divisions), width="stretch")
        tracks_df = pd.DataFrame(rows)
        st.download_button("Download tracks CSV",
                           tracks_df.to_csv(index=False),
                           file_name="celltrack_tracks.csv", mime="text/csv")
        st.download_button(
            "Download summary JSON",
            json.dumps({"population": summary, "tracks": summaries,
                        "divisions": divisions}, indent=2),
            file_name="celltrack_summary.json", mime="application/json")

    with tab_methods:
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
