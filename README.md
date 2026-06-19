# RainNight Auto Annotator

Local Windows GUI for rainy/night first-person video auto annotation. It preprocesses an uploaded video to `1080p / 30fps / SDR`, runs YOLO + ByteTrack on an NVIDIA GPU, exports CVAT-compatible annotations, writes track JSON, and renders an annotated preview video.

This is designed as an automatic pre-annotation tool. It does not replace human review. Import the generated CVAT XML into CVAT to fix missed detections, wrong IDs, and risk-relevant targets.

## Outputs

Each run creates `outputs/<video_name>_<timestamp>/` with:

- `processed.mp4`: normalized 1080p30 SDR work video
- `annotations_cvat.xml`: CVAT for video 1.1 import file
- `tracks.json`: structured track data with bbox, confidence, and footpoint
- `preview_annotated.mp4`: video with labels, boxes, and track IDs drawn on top
- `summary.json`: run metadata and configuration

`tracks.json` includes the video metadata and tracks like:

```json
{
  "track_id": 12,
  "label": "person",
  "frames": [
    {
      "frame": 42,
      "bbox": [100.0, 120.0, 180.0, 360.0],
      "confidence": 0.82,
      "footpoint": [140.0, 360.0]
    }
  ]
}
```

The footpoint is the bottom-center of the bbox and is intended for later BEV / trajectory-risk work.

## Windows Setup

1. Install Python 3.11 or 3.12. Python 3.6/3.7 will not work with Gradio or modern CUDA PyTorch.
   - If you do not want anything installed on `C:`, install or unzip Python somewhere on `D:` and set `RAINNIGHT_PYTHON` to that `python.exe`.
2. Make sure FFmpeg exists at `bin/ffmpeg.exe` in this project, at `../bin/ffmpeg.exe`, or enter your FFmpeg path in the GUI.
3. Create an environment and install app dependencies:

```powershell
$env:RAINNIGHT_PYTHON = "D:\Tools\Python312\python.exe"
& $env:RAINNIGHT_PYTHON -m venv .venv_d312
.\.venv_d312\Scripts\python.exe -m pip install --upgrade pip
.\.venv_d312\Scripts\python.exe -m pip install -r requirements.txt
```

4. Install CUDA PyTorch for NVIDIA GPU. For a CUDA 12.7-capable driver, the CUDA 12.6 wheel is a stable choice:

```powershell
.\.venv_d312\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

5. Start the GUI:

```powershell
.\.venv_d312\Scripts\python.exe app.py
```

Or run the helper:

```powershell
powershell -ExecutionPolicy Bypass -File .\launch_app.ps1
```

The app opens a local browser window.

If you accidentally created `.venv` with an old Anaconda Python, ignore it. The helper script uses `.venv_d312`.

## Usage

1. Upload a video.
2. Keep the default start time `00:00:00` and duration `00:01:00` for a pilot run.
3. Keep default labels: `person`, `vehicle`, `bicycle`, `umbrella`.
4. Click `Run auto annotation`.
5. Download the result files from the right side.

The app intentionally requires CUDA. If CUDA is not visible to PyTorch, it fails with an installation hint instead of silently using CPU.

## Import Into CVAT

1. Open the matching video task in CVAT.
2. Use `Actions -> Import dataset`.
3. Choose `CVAT for video 1.1`.
4. Upload `annotations_cvat.xml`.
5. Review and correct the generated tracks.

## Notes

- Default YOLO model is `yolo11n.pt`; Ultralytics downloads it on first use.
- COCO label mapping:
  - `person -> person`
  - `bicycle -> bicycle`
  - `car / motorcycle / bus / truck -> vehicle`
  - `umbrella -> umbrella`
- Default threshold is `0.35`, which is intentionally permissive for night/rain scenes.
- Do not commit model weights, videos, or generated outputs to GitHub.
