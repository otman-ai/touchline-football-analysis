"""Compact broadcast overlay with a centered game-style radar."""

import cv2
import numpy as np
import supervision as sv

from sports.annotators.soccer import draw_pitch

PALETTE = ["#35E4CE", "#FF9364", "#B6C2D2", "#F6D365"]


def dark_pitch(config):
    return draw_pitch(
        config=config,
        background_color=sv.Color.from_hex("#101D2C"),
        line_color=sv.Color.from_hex("#71869C"),
        line_thickness=3,
    )


def place_radar(frame, radar):
    height, width = frame.shape[:2]
    radar_width = min(round(width * 0.23), 360)
    radar_height = round(radar_width * radar.shape[0] / radar.shape[1])
    radar_height = min(radar_height, max(1, height // 4))
    radar = cv2.resize(radar, (max(1, radar_width), radar_height))
    x = (width - radar_width) // 2
    y = height - radar_height - max(4, round(height * 0.025))
    roi = frame[y:y + radar_height, x:x + radar_width]
    cv2.addWeighted(radar, 0.84, roi, 0.16, 0, dst=roi)
    cv2.rectangle(frame, (x, y), (x + radar_width - 1, y + radar_height - 1), (110, 92, 70), 1)
    return frame


def draw_players(frame, detections, teams):
    for index, box in enumerate(detections.xyxy):
        x1, y1, x2, y2 = box.astype(int)
        color = sv.Color.from_hex(PALETTE[int(teams[index])]).as_bgr()
        center = ((x1 + x2) // 2, y2)
        cv2.ellipse(frame, center, (max(5, (x2-x1)//2), 5), 0, 0, 360, color, 2, cv2.LINE_AA)
        track = int(detections.tracker_id[index]) if detections.tracker_id is not None else -1
        label = f"#{track}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(frame, (center[0]-w//2-4, y1-h-9), (center[0]+w//2+4, y1-3), color, -1)
        cv2.putText(frame, label, (center[0]-w//2, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (25, 20, 16), 1, cv2.LINE_AA)
    return frame


def draw_scoreboard(frame, owner, seconds, event):
    width = min(frame.shape[1], 470)
    height = min(frame.shape[0], 86)
    panel = np.full((height, width, 3), (40, 28, 18), dtype=np.uint8)
    cv2.addWeighted(panel, 0.9, frame[:height, :width], 0.1, 0, dst=frame[:height, :width])
    total = sum(seconds)
    share = seconds[0] / total * 100 if total else 0
    label = f"TOUCHLINE   T1 {share:.0f}% | T2 {100-share if total else 0:.0f}%"
    cv2.putText(frame, label, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 245), 1, cv2.LINE_AA)
    control = f"CONTROL  T{owner[1]+1} / #{owner[0]}" if owner else "CONTROL  UNASSIGNED"
    cv2.putText(frame, control, (14, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (206, 228, 53), 1, cv2.LINE_AA)
    cv2.putText(frame, event.encode("ascii", "replace").decode(), (14, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (210, 210, 210), 1, cv2.LINE_AA)
    return frame
