from __future__ import annotations

import json
from collections import defaultdict

from annotators.yolo_tracker import Detection


def write_tracks_json(
    output_path: str,
    source_video: str,
    processed_video: str,
    video_meta: dict[str, float | int],
    detections: list[Detection],
) -> None:
    grouped: dict[tuple[str, int], list[Detection]] = defaultdict(list)
    for detection in detections:
        grouped[(detection.label, detection.track_id)].append(detection)

    tracks = []
    for (label, track_id), items in sorted(grouped.items()):
        frames = []
        for item in sorted(items, key=lambda detection: detection.frame):
            frames.append(
                {
                    "frame": item.frame,
                    "bbox": [round(value, 2) for value in item.bbox],
                    "confidence": round(item.confidence, 4),
                    "footpoint": [round(value, 2) for value in item.footpoint],
                }
            )
        tracks.append({"track_id": track_id, "label": label, "frames": frames})

    payload = {
        "source_video": source_video,
        "processed_video": processed_video,
        "video": video_meta,
        "tracks": tracks,
    }

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
