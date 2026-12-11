from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from itertools import islice

from pipeline_io import batches, predict_batch
from broadcast import PALETTE, dark_pitch, place_radar, draw_players, draw_scoreboard

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO

from main import (
    BALL_DETECTION_MODEL_PATH,
    CONFIG,
    GOALKEEPER_CLASS_ID,
    PITCH_DETECTION_MODEL_PATH,
    PLAYER_CLASS_ID,
    PLAYER_DETECTION_MODEL_PATH,
    REFEREE_CLASS_ID,
    get_crops,
    resolve_goalkeepers_team_id,
)
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
from sports.common.ball import BallAnnotator, BallTracker
from sports.common.team import ColorKMeansTeamClassifier, TeamClassifier
from sports.common.view import ViewTransformer

COLORS = PALETTE

ProgressCallback = Callable[[float, str], None]


class PossessionEstimator:
    """Stabilize nearest-player ball ownership across consecutive frames."""

    def __init__(self, fps: float, confirmation_seconds: float = 0.5, release_seconds: float = 0.7):
        self.confirmation_frames = max(1, round(fps * confirmation_seconds))
        self.release_frames = max(1, round(fps * release_seconds))
        self.owner: tuple[int, int] | None = None
        self.candidate: tuple[int, int] | None = None
        self.candidate_frames = 0
        self.unseen_frames = 0

    def update(
        self, candidate: tuple[int, int] | None
    ) -> tuple[
        tuple[int, int] | None,
        tuple[tuple[int, int] | None, tuple[int, int]] | None,
    ]:
        previous_owner = self.owner

        if candidate is None:
            self.candidate = None
            self.candidate_frames = 0
            if self.owner is not None:
                self.unseen_frames += 1
                if self.unseen_frames >= self.release_frames:
                    self.owner = None
                    self.unseen_frames = 0
        elif candidate == self.owner:
            self.candidate = None
            self.candidate_frames = 0
            self.unseen_frames = 0
        else:
            self.unseen_frames = 0
            if candidate == self.candidate:
                self.candidate_frames += 1
            else:
                self.candidate = candidate
                self.candidate_frames = 1

            if self.candidate_frames >= self.confirmation_frames:
                self.owner = candidate
                self.candidate = None
                self.candidate_frames = 0

        transition = (
            (previous_owner, self.owner)
            if self.owner is not None and self.owner != previous_owner
            else None
        )
        return self.owner, transition


def _get_transformer(keypoints: sv.KeyPoints) -> ViewTransformer | None:
    if len(keypoints.xy) == 0:
        return None
    xy = keypoints.xy[0]
    mask = np.isfinite(xy).all(axis=1) & (xy[:, 0] > 1) & (xy[:, 1] > 1)
    if keypoints.confidence is not None:
        mask &= keypoints.confidence[0] >= 0.5
    if np.count_nonzero(mask) < 4:
        return None
    try:
        transformer = ViewTransformer(
            source=xy[mask].astype(np.float32),
            target=np.asarray(CONFIG.vertices, dtype=np.float32)[mask],
        )
        matrix, inliers = cv2.findHomography(
            xy[mask].astype(np.float32),
            np.asarray(CONFIG.vertices, dtype=np.float32)[mask],
            cv2.RANSAC, 150.0,
        )
        if matrix is None or inliers is None or int(inliers.sum()) < 4:
            return None
        transformer.m = matrix
        return transformer
    except (ValueError, cv2.error):
        return None


def _to_pitch_metres(
    transformer: ViewTransformer | None, points: np.ndarray
) -> np.ndarray:
    if transformer is None or len(points) == 0:
        return np.full((len(points), 2), np.nan, dtype=np.float32)
    return transformer.transform_points(points.astype(np.float32)) / 100.0


def _make_heatmap(occupancy: np.ndarray, color: sv.Color) -> bytes:
    pitch = draw_pitch(config=CONFIG)
    blurred = cv2.GaussianBlur(occupancy, (0, 0), sigmaX=14, sigmaY=14)
    peak = float(blurred.max())
    if peak > 0:
        intensity = np.clip(blurred / peak, 0, 1)[:, :, None]
        tint = np.asarray(color.as_bgr(), dtype=np.float32).reshape(1, 1, 3)
        blended = pitch.astype(np.float32) * (1 - 0.62 * intensity) + tint * (0.62 * intensity)
        pitch = np.clip(blended, 0, 255).astype(np.uint8)
    success, encoded = cv2.imencode(".png", pitch)
    if not success:
        raise RuntimeError("Could not encode the player heatmap.")
    return encoded.tobytes()


def analyze_full_match(
    source_video_path: str,
    target_video_path: str,
    csv_path: str,
    device: str = "cpu",
    possession_distance_m: float = 2.5,
    confirmation_seconds: float = 0.5,
    team_classifier_type: str = "kmeans",
    inference_batch_size: int = 4,
    parallel_cpu_inference: bool = False,
    ball_detection_mode: str = "fast",
    progress_callback: ProgressCallback | None = None,
    half_precision: bool = True,
    player_image_size: int = 1280,
    max_team_samples: int = 48,
) -> dict:
    """Analyze a video, write annotated video and frame-level CSV, and return summaries."""

    def report(fraction: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(float(np.clip(fraction, 0, 1)), message)

    started = perf_counter()
    half = half_precision and str(device).startswith("cuda")
    player_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    pitch_model = YOLO(PITCH_DETECTION_MODEL_PATH).to(device=device)
    ball_model = YOLO(BALL_DETECTION_MODEL_PATH).to(device=device)
    inference_batch_size = max(1, min(32, int(inference_batch_size)))
    max_team_samples = max(2, int(max_team_samples))
    if ball_detection_mode not in {"fast", "tiled"}:
        raise ValueError("Ball detection mode must be 'fast' or 'tiled'.")

    def batched_frames(frames):
        return batches(frames, inference_batch_size)

    def run_frame_models(frames):
        if parallel_cpu_inference and device == "cpu":
            with ThreadPoolExecutor(max_workers=2) as executor:
                player_future = executor.submit(
                    predict_batch, player_model, frames, player_image_size, half
                )
                pitch_future = executor.submit(
                    predict_batch, pitch_model, frames, 640, half
                )
                return player_future.result(), pitch_future.result()
        return (
            predict_batch(player_model, frames, player_image_size, half),
            predict_batch(pitch_model, frames, 640, half),
        )

    def analyzed_frames(frames):
        frame_index = 0
        for batch in batched_frames(frames):
            player_results, pitch_results = run_frame_models(batch)
            ball_results = (
                predict_batch(ball_model, batch, 1280, half)
                if ball_detection_mode == "fast" else [None] * len(batch)
            )
            for frame, player_result, pitch_result, ball_result in zip(
                batch, player_results, pitch_results, ball_results
            ):
                yield frame_index, frame, player_result, pitch_result, ball_result
                frame_index += 1

    report(0.02, "Learning the two team kits from sample frames…")
    source_info = sv.VideoInfo.from_video_path(source_video_path)
    sample_stride = max(1, int(source_info.total_frames or 1) // max_team_samples)
    sample_frames = islice(sv.get_video_frames_generator(
        source_path=source_video_path, stride=sample_stride
    ), max_team_samples)
    sample_crops: list[np.ndarray] = []
    for batch in tqdm(batched_frames(sample_frames), desc="collecting team samples"):
        results = predict_batch(player_model, batch, player_image_size, half)
        for frame, result in zip(batch, results):
            detections = sv.Detections.from_ultralytics(result)
            if detections.class_id is not None:
                players = detections[detections.class_id == PLAYER_CLASS_ID]
                sample_crops.extend(get_crops(frame, players))
    if len([crop for crop in sample_crops if crop.size]) < 2:
        raise ValueError("Not enough visible players to distinguish two teams in this clip.")

    if team_classifier_type == "kmeans":
        team_classifier = ColorKMeansTeamClassifier()
    elif team_classifier_type == "siglip":
        team_classifier = TeamClassifier(device=device)
    else:
        raise ValueError("Team classifier must be 'kmeans' or 'siglip'.")
    team_classifier.fit(sample_crops)

    def detect_ball(image_slice: np.ndarray) -> sv.Detections:
        result = ball_model(image_slice, imgsz=640, verbose=False)[0]
        return sv.Detections.from_ultralytics(result)

    ball_slicer = (
        sv.InferenceSlicer(
            callback=detect_ball,
            overlap_filter=sv.OverlapFilter.NONE,
            slice_wh=(640, 640),
        )
        if ball_detection_mode == "tiled"
        else None
    )
    ball_tracker = BallTracker(buffer_size=20)
    ball_annotator = BallAnnotator(radius=7, buffer_size=12)

    video_info = sv.VideoInfo.from_video_path(source_video_path)
    fps = float(video_info.fps) if video_info.fps and video_info.fps > 0 else 25.0
    estimator = PossessionEstimator(fps=fps, confirmation_seconds=confirmation_seconds)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    team_votes: dict[int, Counter] = defaultdict(Counter)
    previous_smoothed: dict[int, tuple[np.ndarray, float]] = {}
    player_stats: dict[int, dict] = {}
    possession_seconds = [0.0, 0.0]
    unknown_seconds = 0.0
    player_heatmaps = [
        np.zeros((800, 1300), dtype=np.float32),
        np.zeros((800, 1300), dtype=np.float32),
    ]
    events: list[dict] = []
    timeline: list[dict] = []
    frame_count = max(0, int(video_info.total_frames or 0))
    processed_frames = 0
    report(0.2, "Tracking players and ball, mapping positions, and drawing annotations…")

    fields = [
        "time_s",
        "frame",
        "entity",
        "track_id",
        "team_id",
        "x_m",
        "y_m",
        "confidence",
        "possession_team_id",
        "possession_player_id",
        "event",
    ]
    output_path = Path(target_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_output = Path(csv_path)
    csv_output.parent.mkdir(parents=True, exist_ok=True)

    with csv_output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        with sv.VideoSink(str(output_path), video_info) as sink:
            frame_generator = sv.get_video_frames_generator(source_path=source_video_path)
            for frame_index, frame, player_result, pitch_result, ball_result in analyzed_frames(
                frame_generator
            ):
                time_s = frame_index / fps

                keypoints = sv.KeyPoints.from_ultralytics(pitch_result)
                transformer = _get_transformer(keypoints)

                detections = sv.Detections.from_ultralytics(player_result)
                detections = tracker.update_with_detections(detections)
                if detections.class_id is None:
                    detections = sv.Detections.empty()

                raw_players = detections[detections.class_id == PLAYER_CLASS_ID]
                crops = get_crops(frame, raw_players)
                valid = np.asarray([crop.size > 0 for crop in crops], dtype=bool)
                players = raw_players[valid]
                player_crops = [crop for crop in crops if crop.size > 0]
                predicted_teams = team_classifier.predict(player_crops)
                player_team_ids: list[int] = []
                player_track_ids = players.tracker_id
                for index, predicted_team in enumerate(predicted_teams):
                    track_id = int(player_track_ids[index]) if player_track_ids is not None else -1
                    team_votes[track_id][int(predicted_team)] += 1
                    stable_team = int(team_votes[track_id].most_common(1)[0][0])
                    player_team_ids.append(stable_team)

                goalkeepers = detections[detections.class_id == GOALKEEPER_CLASS_ID]
                if not (0 in player_team_ids and 1 in player_team_ids):
                    goalkeepers = goalkeepers[np.zeros(len(goalkeepers), dtype=bool)]
                goalkeeper_team_ids = resolve_goalkeepers_team_id(
                    players,
                    np.asarray(player_team_ids, dtype=int),
                    goalkeepers,
                )
                referees = detections[detections.class_id == REFEREE_CLASS_ID]

                visible_detections = sv.Detections.merge(
                    [players, goalkeepers, referees]
                )
                color_lookup = np.asarray(
                    player_team_ids
                    + goalkeeper_team_ids.tolist()
                    + [REFEREE_CLASS_ID] * len(referees),
                    dtype=int,
                )

                if ball_slicer is None:
                    ball_detections = sv.Detections.from_ultralytics(ball_result)
                else:
                    ball_detections = ball_slicer(frame)
                ball_detections = ball_detections.with_nms(threshold=0.1)
                ball_detections = ball_tracker.update(ball_detections)
                ball_image_xy = (
                    ball_detections.get_anchors_coordinates(sv.Position.CENTER)
                    if len(ball_detections)
                    else np.empty((0, 2), dtype=np.float32)
                )
                ball_pitch_xy = _to_pitch_metres(transformer, ball_image_xy)

                image_xy = visible_detections.get_anchors_coordinates(
                    sv.Position.BOTTOM_CENTER
                )
                pitch_xy = _to_pitch_metres(transformer, image_xy)

                player_positions: list[dict] = []
                for index in range(len(players)):
                    track_ids = players.tracker_id
                    if track_ids is None:
                        continue
                    track_id = int(track_ids[index])
                    team_id = player_team_ids[index]
                    x_m, y_m = pitch_xy[index]
                    if not (np.isfinite(x_m) and np.isfinite(y_m) and 0 <= x_m <= CONFIG.length / 100 and 0 <= y_m <= CONFIG.width / 100):
                        continue
                    player_positions.append(
                        {
                            "track_id": track_id,
                            "team_id": team_id,
                            "x_m": float(x_m),
                            "y_m": float(y_m),
                            "image_xy": image_xy[index],
                            "detection_index": index,
                        }
                    )
                    player_stats.setdefault(
                        track_id,
                        {
                            "track_id": track_id,
                            "team_id": team_id,
                            "distance_m": 0.0,
                            "possession_seconds": 0.0,
                            "passes_received": 0,
                            "observed_seconds": 0.0,
                        },
                    )
                    stat = player_stats[track_id]
                    stat["team_id"] = team_id
                    stat["observed_seconds"] += 1 / fps
                    current_point = np.asarray([x_m, y_m], dtype=np.float32)
                    previous = previous_smoothed.get(track_id)
                    if previous is None:
                        smoothed = current_point
                    else:
                        smoothed = 0.35 * current_point + 0.65 * previous[0]
                        elapsed = max(time_s - previous[1], 1 / fps)
                        movement = float(np.linalg.norm(smoothed - previous[0]))
                        if elapsed <= 0.5 and movement / elapsed <= 12.0:
                            stat["distance_m"] += movement
                        else:
                            smoothed = current_point
                    previous_smoothed[track_id] = (smoothed, time_s)

                    occupancy_x = int(np.clip(x_m / 120.0 * 1200 + 50, 0, 1299))
                    occupancy_y = int(np.clip(y_m / 70.0 * 700 + 50, 0, 799))
                    player_heatmaps[team_id][occupancy_y, occupancy_x] += 1

                ball_point = None
                if len(ball_pitch_xy) and np.isfinite(ball_pitch_xy[0]).all():
                    ball_point = ball_pitch_xy[0]
                nearest_candidate = None
                if ball_point is not None and player_positions:
                    distances = [
                        float(np.linalg.norm(ball_point - [p["x_m"], p["y_m"]]))
                        for p in player_positions
                    ]
                    nearest_index = int(np.argmin(distances))
                    if distances[nearest_index] <= possession_distance_m:
                        nearest = player_positions[nearest_index]
                        nearest_candidate = (nearest["track_id"], nearest["team_id"])

                owner, transition = estimator.update(nearest_candidate)
                event_text = ""
                if transition is not None:
                    previous_owner, changed_owner = transition
                    if previous_owner is None:
                        event_type = "recovery"
                        event_text = f"Recovery: #{changed_owner[0]}"
                    elif previous_owner[1] == changed_owner[1]:
                        event_type = "pass"
                        event_text = f"Estimated pass: #{previous_owner[0]} → #{changed_owner[0]}"
                        player_stats.setdefault(
                            changed_owner[0],
                            {
                                "track_id": changed_owner[0],
                                "team_id": changed_owner[1],
                                "distance_m": 0.0,
                                "possession_seconds": 0.0,
                                "passes_received": 0,
                                "observed_seconds": 0.0,
                            },
                        )["passes_received"] += 1
                    else:
                        event_type = "turnover"
                        event_text = f"Turnover: Team {previous_owner[1] + 1} → Team {changed_owner[1] + 1}"
                    events.append(
                        {
                            "time_s": round(time_s, 2),
                            "event": event_type,
                            "from_player_id": previous_owner[0] if previous_owner else None,
                            "to_player_id": changed_owner[0],
                            "team_id": changed_owner[1],
                        }
                    )

                dt = 1 / fps
                if owner is None:
                    unknown_seconds += dt
                else:
                    possession_seconds[owner[1]] += dt
                    if owner[0] in player_stats:
                        player_stats[owner[0]]["possession_seconds"] += dt

                for index, player in enumerate(player_positions):
                    detection_index = player["detection_index"]
                    confidence = (
                        float(players.confidence[detection_index])
                        if players.confidence is not None
                        else ""
                    )
                    writer.writerow(
                        {
                            "time_s": round(time_s, 3),
                            "frame": frame_index,
                            "entity": "player",
                            "track_id": player["track_id"],
                            "team_id": player["team_id"],
                            "x_m": round(player["x_m"], 3),
                            "y_m": round(player["y_m"], 3),
                            "confidence": confidence,
                            "possession_team_id": owner[1] if owner else "",
                            "possession_player_id": owner[0] if owner else "",
                            "event": event_text,
                        }
                    )
                if ball_point is not None:
                    writer.writerow(
                        {
                            "time_s": round(time_s, 3),
                            "frame": frame_index,
                            "entity": "ball",
                            "x_m": round(float(ball_point[0]), 3),
                            "y_m": round(float(ball_point[1]), 3),
                            "possession_team_id": owner[1] if owner else "",
                            "possession_player_id": owner[0] if owner else "",
                            "event": event_text,
                        }
                    )
                writer.writerow(
                    {
                        "time_s": round(time_s, 3),
                        "frame": frame_index,
                        "entity": "match",
                        "possession_team_id": owner[1] if owner else "",
                        "possession_player_id": owner[0] if owner else "",
                        "event": event_text,
                    }
                )

                if frame_index % max(1, round(fps)) == 0:
                    known_time = sum(possession_seconds)
                    timeline.append(
                        {
                            "time_s": round(time_s, 1),
                            "Team 1 possession %": round(
                                100 * possession_seconds[0] / known_time, 1
                            )
                            if known_time
                            else 0.0,
                            "Team 2 possession %": round(
                                100 * possession_seconds[1] / known_time, 1
                            )
                            if known_time
                            else 0.0,
                        }
                    )

                annotated = draw_players(frame.copy(), visible_detections, color_lookup)
                annotated = ball_annotator.annotate(annotated, ball_detections)

                if transformer is not None and len(visible_detections):
                    radar_points = transformer.transform_points(
                        visible_detections.get_anchors_coordinates(
                            sv.Position.BOTTOM_CENTER
                        ).astype(np.float32)
                    )
                    radar = dark_pitch(CONFIG)
                    for team_id in (0, 1):
                        radar = draw_points_on_pitch(
                            config=CONFIG,
                            xy=radar_points[color_lookup == team_id],
                            face_color=sv.Color.from_hex(COLORS[team_id]),
                            radius=12,
                            pitch=radar,
                        )
                    radar = draw_points_on_pitch(
                        config=CONFIG,
                        xy=radar_points[color_lookup == REFEREE_CLASS_ID],
                        face_color=sv.Color.from_hex(COLORS[REFEREE_CLASS_ID]),
                        radius=10,
                        pitch=radar,
                    )
                    if ball_point is not None:
                        radar = draw_points_on_pitch(
                            config=CONFIG,
                            xy=(ball_point * 100).reshape(1, 2),
                            face_color=sv.Color.from_hex("#FFFF00"),
                            radius=10,
                            pitch=radar,
                        )
                    annotated = place_radar(annotated, radar)

                annotated = draw_scoreboard(annotated, owner, possession_seconds, event_text)
                sink.write_frame(annotated)
                processed_frames += 1

                if frame_count and frame_index % max(1, round(fps)) == 0:
                    report(
                        0.2 + 0.78 * min(frame_index / frame_count, 1.0),
                        f"Analyzing frame {frame_index:,} of {frame_count:,}…",
                    )

    known_seconds = sum(possession_seconds)
    total_seconds = known_seconds + unknown_seconds
    summary = {
        "duration_seconds": round(frame_count / fps, 1) if frame_count else round(total_seconds, 1),
        "team_1_possession_seconds": round(possession_seconds[0], 1),
        "team_2_possession_seconds": round(possession_seconds[1], 1),
        "unknown_possession_seconds": round(unknown_seconds, 1),
        "team_1_possession_percent": round(100 * possession_seconds[0] / known_seconds, 1)
        if known_seconds
        else 0.0,
        "team_2_possession_percent": round(100 * possession_seconds[1] / known_seconds, 1)
        if known_seconds
        else 0.0,
        "estimated_passes": sum(event["event"] == "pass" for event in events),
        "estimated_turnovers": sum(event["event"] == "turnover" for event in events),
        "tracked_players": len(player_stats),
        "frames_processed": processed_frames,
        "possession_distance_m": possession_distance_m,
        "team_classifier": team_classifier_type,
        "processing_seconds": round(perf_counter() - started, 2),
        "inference_batch_size": inference_batch_size,
        "ball_detection_mode": ball_detection_mode,
        "half_precision": half,
        "player_image_size": player_image_size,
    }
    public_events = [
        dict(event)
        for event in events
    ]
    players = sorted(
        [
            {
                **stat,
                "distance_m": round(stat["distance_m"], 1),
                "possession_seconds": round(stat["possession_seconds"], 1),
                "observed_seconds": round(stat["observed_seconds"], 1),
            }
            for stat in player_stats.values()
        ],
        key=lambda stat: (stat["team_id"], -stat["possession_seconds"]),
    )
    heatmaps = {
        "Team 1": _make_heatmap(player_heatmaps[0], sv.Color.from_hex(COLORS[0])),
        "Team 2": _make_heatmap(player_heatmaps[1], sv.Color.from_hex(COLORS[1])),
    }
    report(1.0, "Analysis complete.")
    return {
        "summary": summary,
        "events": public_events,
        "players": players,
        "timeline": timeline,
        "heatmaps": heatmaps,
    }
