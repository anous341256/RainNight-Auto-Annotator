from __future__ import annotations

import os
import queue
import threading
import time
from pathlib import Path
from typing import Generator


def _bootstrap_ffmpeg() -> None:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "bin" / "ffmpeg.exe",
        here.parent / "bin" / "ffmpeg.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            os.environ["PATH"] = str(candidate.parent) + os.pathsep + os.environ.get("PATH", "")
            os.environ.setdefault("IMAGEIO_FFMPEG_EXE", str(candidate))
            return


_bootstrap_ffmpeg()

import gradio as gr

from annotators.yolo_tracker import cuda_status
from pipeline import DEFAULT_LABELS, PipelineConfig, run_pipeline


def gpu_status_text() -> str:
    status = cuda_status()
    if status["available"]:
        return (
            f"CUDA ready: {status['device_name']} "
            f"({status['device_count']} device), torch {status['torch_version']}"
        )
    return (
        "CUDA is not available. Install CUDA PyTorch before running: "
        "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126"
    )


def _normalize_video_path(video: str | dict | None) -> str:
    if video is None:
        raise ValueError("Please upload or select a video first.")
    if isinstance(video, dict):
        return video.get("name") or video.get("path") or ""
    return str(video)


def run_from_ui(
    video: str | dict | None,
    start_time: str,
    duration: str,
    model: str,
    labels: list[str],
    conf: float,
    iou: float,
    imgsz: int,
    ffmpeg_path: str,
) -> Generator[tuple[str, str | None, list[str] | None, str], None, None]:
    logs: list[str] = []

    def emit(message: str) -> None:
        logs.append(message)

    def snapshot(
        preview: str | None = None,
        files: list[str] | None = None,
        button_state: bool = True,
    ) -> tuple[str, str | None, list[str] | None, str, gr.Button]:
        return "\n".join(logs), preview, files, gpu_status_text(), gr.update(interactive=button_state)

    try:
        input_video = _normalize_video_path(video)
        if not labels:
            labels = DEFAULT_LABELS
        emit(gpu_status_text())
        emit(f"Input: {input_video}")
        emit("Starting. The run button is disabled until this job finishes.")
        yield snapshot(button_state=False)

        config = PipelineConfig(
            input_video=input_video,
            start_time=start_time.strip() or "00:00:00",
            duration=duration.strip() or "00:01:00",
            model=model.strip() or "yolo11n.pt",
            labels=tuple(labels),
            conf=float(conf),
            iou=float(iou),
            imgsz=int(imgsz),
            device="0",
            ffmpeg_path=ffmpeg_path.strip() or None,
        )

        progress_queue: queue.Queue[str] = queue.Queue()
        done: dict[str, object] = {}

        def progress(message: str) -> None:
            progress_queue.put(message)

        def worker() -> None:
            try:
                done["result"] = run_pipeline(config, progress)
            except Exception as worker_exc:
                done["error"] = worker_exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        while thread.is_alive():
            while not progress_queue.empty():
                emit(progress_queue.get())
            yield snapshot(button_state=False)
            time.sleep(0.5)

        while not progress_queue.empty():
            emit(progress_queue.get())

        if "error" in done:
            raise done["error"]  # type: ignore[misc]

        result = done["result"]  # type: ignore[assignment]
        files = [
            result["processed_video"],
            result["annotations_cvat"],
            result["tracks_json"],
            result["preview_video"],
            result["summary_json"],
        ]
        emit("Finished. You can download the result files below.")
        yield snapshot(str(result["preview_video"]), [str(path) for path in files], button_state=True)
    except Exception as exc:
        emit(f"ERROR: {exc}")
        yield snapshot(button_state=True)


with gr.Blocks(title="RainNight Auto Annotator") as demo:
    gr.Markdown("# RainNight Auto Annotator")
    gr.Markdown("Local YOLO + ByteTrack auto annotation for rainy/night first-person videos.")

    with gr.Row():
        with gr.Column(scale=1):
            video = gr.File(label="Input video", file_types=["video"], type="filepath")
            start_time = gr.Textbox(label="Start time", value="00:00:00")
            duration = gr.Textbox(label="Duration", value="00:01:00")
            model = gr.Textbox(label="YOLO model", value="yolo11n.pt")
            labels = gr.CheckboxGroup(
                label="Labels",
                choices=DEFAULT_LABELS,
                value=DEFAULT_LABELS,
            )
            conf = gr.Slider(0.05, 0.95, value=0.35, step=0.05, label="Confidence threshold")
            iou = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="IOU threshold")
            imgsz = gr.Dropdown([640, 960, 1280, 1536], value=1280, label="Inference image size")
            ffmpeg_path = gr.Textbox(
                label="FFmpeg path (optional)",
                placeholder=str(Path("bin") / "ffmpeg.exe"),
            )
            run_btn = gr.Button("Run auto annotation", variant="primary")

        with gr.Column(scale=1):
            gpu_status = gr.Textbox(label="GPU status", value=gpu_status_text(), interactive=False)
            logs = gr.Textbox(label="Run log", value="", lines=18, interactive=False)
            preview = gr.Video(label="Annotated preview", value=None, include_audio=False)
            outputs = gr.File(label="Result files", value=None, file_count="multiple")

    run_btn.click(
        fn=run_from_ui,
        inputs=[video, start_time, duration, model, labels, conf, iou, imgsz, ffmpeg_path],
        outputs=[logs, preview, outputs, gpu_status, run_btn],
        show_progress="full",
    )


if __name__ == "__main__":
    demo.queue().launch(inbrowser=True)
