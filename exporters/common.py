from __future__ import annotations

import cv2


def video_info(path: str) -> dict[str, float | int]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    return {
        "width": width,
        "height": height,
        "frame_count": frames,
        "fps": fps,
        "duration": frames / fps if fps else 0.0,
    }
