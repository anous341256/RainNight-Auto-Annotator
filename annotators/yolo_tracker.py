from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable, Iterable

import torch

_YOLO_CONFIG_DIR = Path(__file__).resolve().parents[1] / ".ultralytics"
_YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_CONFIG_DIR))

from ultralytics import YOLO


COCO_TO_APP_LABEL = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "vehicle",
    "motorcycle": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "umbrella": "umbrella",
}


@dataclass(frozen=True)
class Detection:
    frame: int
    track_id: int
    label: str
    bbox: tuple[float, float, float, float]
    confidence: float

    @property
    def footpoint(self) -> tuple[float, float]:
        x1, _y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


def cuda_status() -> dict[str, object]:
    available = torch.cuda.is_available()
    return {
        "available": available,
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0) if available else None,
        "torch_version": torch.__version__,
    }


def require_cuda() -> dict[str, object]:
    status = cuda_status()
    if not status["available"]:
        raise RuntimeError(
            "CUDA is not available in this Python environment. Install CUDA PyTorch, "
            "for example: pip install torch torchvision torchaudio --index-url "
            "https://download.pytorch.org/whl/cu126"
        )
    return status


def run_yolo_tracking(
    video_path: str,
    model_path: str,
    selected_labels: Iterable[str],
    conf: float,
    iou: float,
    imgsz: int,
    device: str,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[Detection], dict[str, object]]:
    if device not in {"0", "cuda:0"}:
        raise ValueError("This tool intentionally requires GPU device 0; CPU fallback is disabled.")
    require_cuda()

    selected = set(selected_labels)
    model = YOLO(model_path)
    names = model.names
    detections: list[Detection] = []
    fallback_id = 100000
    frame_count = 0

    if progress:
        progress(f"Loading YOLO model: {model_path}")

    results = model.track(
        source=video_path,
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    for frame_index, result in enumerate(results):
        frame_count = frame_index + 1
        if progress and frame_index % 30 == 0:
            progress(f"Tracking frame {frame_index + 1}")

        if result.boxes is None:
            continue

        boxes = result.boxes
        for idx in range(len(boxes)):
            cls_id = int(boxes.cls[idx].item())
            cls_name = names.get(cls_id, str(cls_id))
            label = COCO_TO_APP_LABEL.get(cls_name)
            if not label or label not in selected:
                continue

            if boxes.id is not None:
                track_id = int(boxes.id[idx].item())
            else:
                track_id = fallback_id
                fallback_id += 1

            x1, y1, x2, y2 = boxes.xyxy[idx].tolist()
            confidence = float(boxes.conf[idx].item()) if boxes.conf is not None else 0.0
            detections.append(
                Detection(
                    frame=frame_index,
                    track_id=track_id,
                    label=label,
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=confidence,
                )
            )

    return detections, {"frames_processed": frame_count}
