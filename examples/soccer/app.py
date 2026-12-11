from __future__ import annotations

import json
import tempfile
import sys
from pathlib import Path

import streamlit as st
import torch

SOCCER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SOCCER_DIR.parents[1]
for import_path in (PROJECT_ROOT, SOCCER_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

AVAILABLE_DEVICES = ["cpu"]
if torch.cuda.is_available():
    AVAILABLE_DEVICES.insert(0, "cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    AVAILABLE_DEVICES.insert(0, "mps")

from main import (
    BALL_DETECTION_MODEL_PATH,
    PITCH_DETECTION_MODEL_PATH,
    PLAYER_DETECTION_MODEL_PATH,
    Mode,
    main,
)
from full_analysis import analyze_full_match

FULL_ANALYSIS_MODE = "FULL_ANALYSIS"
APP_MODES = [FULL_ANALYSIS_MODE, *list(Mode)]

MODE_DETAILS = {
    FULL_ANALYSIS_MODE: "Detect and track both teams and the ball, estimate possession and movement, and export a match report.",
    Mode.PLAYER_TRACKING: "Follow players across frames and label their track IDs.",
    Mode.TEAM_CLASSIFICATION: "Track players and color them by their detected team.",
    Mode.RADAR: "Show tracked players on a top-down pitch radar.",
    Mode.BALL_DETECTION: "Detect and track the ball through the video.",
    Mode.PITCH_DETECTION: "Locate and annotate the pitch keypoints.",
    Mode.PLAYER_DETECTION: "Detect players, goalkeepers, referees, and the ball.",
}


st.set_page_config(page_title="Touchline | Football Video Analysis", page_icon="⚽", layout="wide")
st.markdown(
    """
    <style>
      .stApp { background: #08110f; color: #eef4ef; }
      [data-testid="stHeader"] { background: rgba(8, 17, 15, 0.9); }
      .block-container { max-width: 1180px; padding-top: 2.4rem; }
      .eyebrow { color: #9be15d; font-size: .78rem; letter-spacing: .18em; font-weight: 700; }
      h1 { letter-spacing: -.045em; }
      .intro { color: #aab8ae; font-size: 1.04rem; max-width: 680px; }
      div[data-testid="stFileUploader"] { border: 1px solid #25352d; border-radius: 16px; padding: 1rem; background: #101b17; }
      div[data-testid="stDownloadButton"] button { background: #a8e063; color: #13200f; border: 0; font-weight: 700; }
      div[data-testid="stDownloadButton"] button:hover { background: #c3f18b; color: #13200f; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">TOUCHLINE · VIDEO LAB</div>', unsafe_allow_html=True)
st.title("See the shape of the game.")
st.markdown(
    '<p class="intro">Upload a match clip to track players, distinguish teams, map movement, or inspect the pitch. Your video is processed locally by the installed models.</p>',
    unsafe_allow_html=True,
)

left, right = st.columns([1.15, 0.85], gap="large")
with left:
    uploaded = st.file_uploader("Match video", type=["mp4", "mov", "avi", "mkv"], help="For best results, use a steady elevated broadcast view.")
    mode = st.selectbox(
        "Analysis mode",
        options=APP_MODES,
        format_func=lambda item: "Full Match Analysis"
        if item == FULL_ANALYSIS_MODE
        else item.value.replace("_", " ").title(),
        index=0,
    )
    st.caption(MODE_DETAILS[mode])
    possession_distance_m = st.slider(
        "Possession distance (metres)",
        min_value=1.0,
        max_value=5.0,
        value=2.5,
        step=0.25,
        disabled=mode != FULL_ANALYSIS_MODE,
        help="A player closer than this to the detected ball can be considered in control after the control-time check.",
    )
    confirmation_seconds = st.slider(
        "Control confirmation (seconds)",
        min_value=0.2,
        max_value=1.5,
        value=0.5,
        step=0.1,
        disabled=mode != FULL_ANALYSIS_MODE,
        help="Possession must stay with the same player for this long before the app records a change.",
    )
    inference_batch_size = st.select_slider(
        "Inference batch size",
        options=[1, 2, 4, 8, 16],
        value=4,
        disabled=mode != FULL_ANALYSIS_MODE,
        help="Larger batches can improve GPU throughput. Reduce this if you run out of memory.",
    )
    ball_detection_mode = st.selectbox(
        "Ball detection detail",
        options=["fast", "tiled"],
        format_func=lambda value: "Fast full-frame (recommended)"
        if value == "fast"
        else "Tiled (slower, better for tiny distant balls)",
        disabled=mode != FULL_ANALYSIS_MODE,
        help="Tiled detection scans overlapping image crops and can be much slower, especially on CPU.",
    )
    team_classifier_type = st.selectbox(
        "Team classification",
        options=["kmeans", "siglip"],
        format_func=lambda value: "KMeans kit-color clustering (fast)"
        if value == "kmeans"
        else "SigLIP + UMAP + KMeans (more compute)",
        disabled=mode != FULL_ANALYSIS_MODE,
        help="KMeans kit-color clustering is the default and runs without downloading SigLIP. SigLIP remains available as an optional appearance-based classifier.",
    )

REQUIRED_MODELS = {
    FULL_ANALYSIS_MODE: [
        PLAYER_DETECTION_MODEL_PATH,
        PITCH_DETECTION_MODEL_PATH,
        BALL_DETECTION_MODEL_PATH,
    ],
    Mode.PITCH_DETECTION: [PITCH_DETECTION_MODEL_PATH],
    Mode.PLAYER_DETECTION: [PLAYER_DETECTION_MODEL_PATH],
    Mode.BALL_DETECTION: [BALL_DETECTION_MODEL_PATH],
    Mode.PLAYER_TRACKING: [PLAYER_DETECTION_MODEL_PATH],
    Mode.TEAM_CLASSIFICATION: [PLAYER_DETECTION_MODEL_PATH],
    Mode.RADAR: [PLAYER_DETECTION_MODEL_PATH, PITCH_DETECTION_MODEL_PATH],
}
missing_models = [path for path in REQUIRED_MODELS[mode] if not Path(path).is_file()]
if missing_models:
    st.warning(
        "Required model weights are missing. From `examples/soccer`, run `bash setup.sh` or download the selected mode’s `.pt` files into `examples/soccer/data`."
    )

with right:
    st.markdown("#### Processing setup")
    processing_location = st.selectbox("Processing location", ["This computer", "Modal GPU"])
    cloud_source = ""
    if processing_location == "Modal GPU":
        cloud_source = st.text_input("Local video path (recommended for large videos)")
        st.caption("Uses your local Modal login. Jobs continue after this browser closes.")
    device = st.selectbox(
        "Compute device",
        AVAILABLE_DEVICES,
        help="The app selects an available accelerator by default; CPU remains available.",
    )
    parallel_cpu_inference = st.checkbox(
        "Run player and pitch models in parallel",
        value=False,
        disabled=mode != FULL_ANALYSIS_MODE or device != "cpu",
        help="Experimental CPU threading. It may help on some CPUs and slow down others; compare a short clip.",
    )
    st.markdown("#### What you’ll get")
    if mode == FULL_ANALYSIS_MODE:
        st.markdown("An annotated MP4, estimated match summary, player movement table, heatmaps, event list, and frame-level CSV.")
    else:
        st.markdown("An annotated MP4 you can review and download. Processing speed depends on video length and hardware.")

if processing_location == "Modal GPU":
    from cloud_client import submit, status, download

    if mode != FULL_ANALYSIS_MODE:
        st.info("Modal runs Full Match Analysis. Select that mode to submit.")
    if st.button("Submit GPU job", disabled=mode != FULL_ANALYSIS_MODE or not (cloud_source or uploaded)):
        try:
            if cloud_source:
                job = submit(cloud_source, inference_batch_size, ball_detection_mode)
            else:
                with tempfile.TemporaryDirectory(prefix="touchline-upload-") as directory:
                    source = Path(directory) / "source.mp4"
                    source.write_bytes(uploaded.getvalue())
                    job = submit(str(source), inference_batch_size, ball_detection_mode)
            st.session_state["cloud_job_id"] = job["job_id"]
            st.success(f"Job submitted: {job['job_id']}")
        except Exception as error:
            st.error(f"Could not submit job: {error}")
    job_id = st.text_input("Job ID", value=st.session_state.get("cloud_job_id", ""))
    if job_id and st.button("Refresh job status"):
        try:
            st.json(status(job_id))
        except Exception as error:
            st.error(str(error))
    if job_id and st.button("Save completed results locally"):
        try:
            destination = download(job_id, str(PROJECT_ROOT / "outputs"))
            st.success(f"Saved results to {destination}")
        except Exception as error:
            st.error(str(error))
    st.stop()

run = st.button("Analyze video", type="primary", disabled=uploaded is None or bool(missing_models), use_container_width=True)
if run and uploaded is not None:
    progress = st.progress(0, text="Preparing video…")
    try:
        with tempfile.TemporaryDirectory(prefix="touchline-") as temp_dir:
            source_path = Path(temp_dir) / f"source{Path(uploaded.name).suffix.lower()}"
            output_path = Path(temp_dir) / "analysis.mp4"
            csv_path = Path(temp_dir) / "frame-data.csv"
            source_path.write_bytes(uploaded.getvalue())
            progress.progress(5, text="Analyzing frames… this may take a while.")
            if mode == FULL_ANALYSIS_MODE:
                result = analyze_full_match(
                    source_video_path=str(source_path),
                    target_video_path=str(output_path),
                    csv_path=str(csv_path),
                    device=device,
                    possession_distance_m=possession_distance_m,
                    confirmation_seconds=confirmation_seconds,
                    team_classifier_type=team_classifier_type,
                    inference_batch_size=inference_batch_size,
                    parallel_cpu_inference=parallel_cpu_inference,
                    ball_detection_mode=ball_detection_mode,
                    progress_callback=lambda fraction, message: progress.progress(
                        max(5, int(fraction * 100)), text=message
                    ),
                )
                st.session_state["analysis_report"] = result
                st.session_state["analysis_csv"] = csv_path.read_bytes()
            else:
                main(
                    source_video_path=str(source_path),
                    target_video_path=str(output_path),
                    device=device,
                    mode=mode,
                    display=False,
                )
                st.session_state.pop("analysis_report", None)
                st.session_state.pop("analysis_csv", None)
            st.session_state["analysis_video"] = output_path.read_bytes()
            mode_value = mode if isinstance(mode, str) else mode.value
            st.session_state["analysis_name"] = f"{Path(uploaded.name).stem}-{mode_value.lower()}.mp4"
            st.session_state["analysis_mode"] = mode_value
        progress.progress(100, text="Analysis complete")
    except Exception as error:
        progress.empty()
        st.error(f"Could not analyze this video: {error}")

if "analysis_video" in st.session_state:
    st.divider()
    st.subheader(f"Analysis result · {st.session_state['analysis_mode'].replace('_', ' ').title()}")
    st.video(st.session_state["analysis_video"])
    st.download_button(
        "Download analyzed video",
        data=st.session_state["analysis_video"],
        file_name=st.session_state["analysis_name"],
        mime="video/mp4",
    )
    if st.session_state["analysis_mode"] == FULL_ANALYSIS_MODE:
        report = st.session_state["analysis_report"]
        summary = report["summary"]
        st.caption("Possession, passes, turnovers, and movement are estimates derived from detections. Review them before using them as match statistics.")
        classifier_label = (
            "HSV color KMeans"
            if summary["team_classifier"] == "kmeans"
            else "SigLIP + UMAP + KMeans"
        )
        st.caption(f"Team classifier: {classifier_label}")
        metrics = st.columns(5)
        metrics[0].metric("Team 1 possession", f"{summary['team_1_possession_percent']:.1f}%")
        metrics[1].metric("Team 2 possession", f"{summary['team_2_possession_percent']:.1f}%")
        metrics[2].metric("Estimated passes", summary["estimated_passes"])
        metrics[3].metric("Estimated turnovers", summary["estimated_turnovers"])
        metrics[4].metric("Tracked players", summary["tracked_players"])

        tab_overview, tab_players, tab_heatmaps, tab_events = st.tabs(
            ["Overview", "Players", "Heatmaps", "Events"]
        )
        with tab_overview:
            st.markdown("#### Possession over time")
            if report["timeline"]:
                st.line_chart(
                    report["timeline"],
                    x="time_s",
                    y=["Team 1 possession %", "Team 2 possession %"],
                )
            st.markdown(
                f"Unassigned or uncertain possession: **{summary['unknown_possession_seconds']:.1f} seconds**. "
                f"Estimated clip duration: **{summary['duration_seconds']:.1f} seconds**."
            )
            st.download_button(
                "Download frame-level CSV",
                data=st.session_state["analysis_csv"],
                file_name=f"{Path(st.session_state['analysis_name']).stem}-data.csv",
                mime="text/csv",
            )
            report_json = json.dumps(
                {key: value for key, value in report.items() if key != "heatmaps"},
                indent=2,
            )
            st.download_button(
                "Download summary JSON",
                data=report_json,
                file_name=f"{Path(st.session_state['analysis_name']).stem}-summary.json",
                mime="application/json",
            )
        with tab_players:
            st.markdown("#### Player movement and possession")
            st.dataframe(report["players"], use_container_width=True, hide_index=True)
        with tab_heatmaps:
            heatmap_columns = st.columns(2)
            for column, team_name in zip(heatmap_columns, ("Team 1", "Team 2")):
                with column:
                    st.markdown(f"#### {team_name}")
                    st.image(report["heatmaps"][team_name], use_container_width=True)
            st.caption("Heatmaps show how often tracked player positions appeared in each area of the pitch.")
        with tab_events:
            st.markdown("#### Estimated possession events")
            if report["events"]:
                st.dataframe(report["events"], use_container_width=True, hide_index=True)
            else:
                st.info("No stable possession changes were detected in this clip.")
    else:
        st.caption("The current processor exports video frames without the source audio track.")
