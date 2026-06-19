from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable

import cv2

from annotators.yolo_tracker import Detection


def _color_for(track_id: int) -> tuple[int, int, int]:
    rng = random.Random(track_id + 1337)
    return tuple(rng.randint(40, 255) for _ in range(3))


def render_preview(
    video_path: str,
    output_path: str,
    detections: list[Detection],
    progress: Callable[[str], None] | None = None,
) -> None:
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    for detection in detections:
        by_frame[detection.frame].append(detection)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        for item in by_frame.get(frame_index, []):
            x1, y1, x2, y2 = [int(value) for value in item.bbox]
            color = _color_for(item.track_id)
            text = f"{item.label} #{item.track_id} {item.confidence:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            y_text = max(0, y1 - th - 8)
            cv2.rectangle(frame, (x1, y_text), (x1 + tw + 8, y_text + th + 8), color, -1)
            cv2.putText(frame, text, (x1 + 4, y_text + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

        if progress and frame_index % 30 == 0:
            pct = (frame_index + 1) * 100.0 / max(total, 1)
            progress(f"Rendering preview frame {frame_index + 1}/{total} ({pct:.1f}%)")

        writer.write(frame)
        frame_index += 1

    cap.release()
    writer.release()
