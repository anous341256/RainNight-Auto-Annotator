from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from annotators.yolo_tracker import cuda_status, require_cuda, run_yolo_tracking
from exporters.common import video_info
from exporters.cvat import write_cvat_xml
from exporters.json_tracks import write_tracks_json
from exporters.preview import render_preview


DEFAULT_LABELS = ["person", "vehicle", "bicycle", "umbrella"]
HDR_TO_SDR_FILTER = (
    "fps=30,"
    "zscale=t=linear:npl=100,"
    "format=gbrpf32le,"
    "zscale=p=bt709,"
    "tonemap=tonemap=hable:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,"
    "format=yuv420p,"
    "scale=1920:1080:flags=lanczos,"
    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709,"
    "sidedata=mode=delete:type=MASTERING_DISPLAY_METADATA,"
    "sidedata=mode=delete:type=CONTENT_LIGHT_LEVEL"
)


@dataclass(frozen=True)
class PipelineConfig:
    input_video: str
    start_time: str = "00:00:00"
    duration: str = "00:01:00"
    model: str = "yolo11n.pt"
    labels: tuple[str, ...] = tuple(DEFAULT_LABELS)
    conf: float = 0.35
    iou: float = 0.5
    imgsz: int = 1280
    device: str = "0"
    ffmpeg_path: str | None = None
    output_root: str = "outputs"


def sanitize_name(value: str) -> str:
    stem = Path(value).stem
    stem = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE)
    return stem.strip("._")[:80] or "video"


def find_ffmpeg(explicit: str | None = None) -> str:
    candidates = []
    if explicit:
        candidates.append(explicit)
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            str(here / "bin" / "ffmpeg.exe"),
            str(here.parent / "bin" / "ffmpeg.exe"),
            str(here / "ffmpeg.exe"),
            shutil.which("ffmpeg") or "",
        ]
    )
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise FileNotFoundError(
        "Could not find FFmpeg. Put ffmpeg.exe in ./bin/ffmpeg.exe or pass an explicit FFmpeg path."
    )


def run_command(command: list[str], progress: Callable[[str], None]) -> None:
    progress(" ".join(f'"{part}"' if " " in part else part for part in command))
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert process.stdout is not None
    for line in process.stdout:
        line = line.strip()
        if line:
            progress(line)
    code = process.wait()
    if code:
        raise RuntimeError(f"Command failed with exit code {code}: {command[0]}")


def preprocess_video(config: PipelineConfig, output_path: str, progress: Callable[[str], None]) -> None:
    ffmpeg = find_ffmpeg(config.ffmpeg_path)
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-ss",
        config.start_time,
        "-t",
        config.duration,
        "-i",
        config.input_video,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        HDR_TO_SDR_FILTER,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        output_path,
    ]
    run_command(command, progress)


def run_pipeline(config: PipelineConfig, progress: Callable[[str], None] | None = None) -> dict[str, object]:
    log = progress or (lambda message: None)
    input_path = Path(config.input_video)
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {config.input_video}")

    status = require_cuda()
    log(f"CUDA ready: {status['device_name']} / torch {status['torch_version']}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_dir = Path(config.output_root) / f"{sanitize_name(input_path.name)}_{timestamp}"
    task_dir.mkdir(parents=True, exist_ok=True)

    processed = task_dir / "processed.mp4"
    cvat_xml = task_dir / "annotations_cvat.xml"
    tracks_json = task_dir / "tracks.json"
    preview = task_dir / "preview_annotated.mp4"
    summary = task_dir / "summary.json"

    log("Step 1/4: preprocessing video to 1080p30 SDR MP4")
    preprocess_video(config, str(processed), log)
    meta = video_info(str(processed))
    log(f"Processed video: {meta['width']}x{meta['height']} {meta['fps']:.2f}fps {meta['duration']:.1f}s")

    log("Step 2/4: running YOLO + ByteTrack")
    detections, tracker_meta = run_yolo_tracking(
        video_path=str(processed),
        model_path=config.model,
        selected_labels=config.labels,
        conf=config.conf,
        iou=config.iou,
        imgsz=config.imgsz,
        device=config.device,
        progress=log,
    )
    log(f"Detections: {len(detections)} boxes")

    log("Step 3/4: exporting CVAT XML and track JSON")
    write_cvat_xml(str(cvat_xml), str(processed), meta, detections, list(config.labels))
    write_tracks_json(str(tracks_json), config.input_video, str(processed), meta, detections)

    log("Step 4/4: rendering annotated preview video")
    render_preview(str(processed), str(preview), detections, log)

    summary_payload = {
        "input_video": config.input_video,
        "output_dir": str(task_dir),
        "processed_video": str(processed),
        "annotations_cvat": str(cvat_xml),
        "tracks_json": str(tracks_json),
        "preview_video": str(preview),
        "video": meta,
        "cuda": cuda_status(),
        "tracker": tracker_meta,
        "detection_count": len(detections),
        "labels": list(config.labels),
        "config": {
            "start_time": config.start_time,
            "duration": config.duration,
            "model": config.model,
            "conf": config.conf,
            "iou": config.iou,
            "imgsz": config.imgsz,
            "device": config.device,
        },
    }
    with open(summary, "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, ensure_ascii=False, indent=2)

    log(f"Done: {task_dir}")
    summary_payload["summary_json"] = str(summary)
    return summary_payload
