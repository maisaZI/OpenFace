# OpenFace + MediaPipe — One Camera

A Windows Python project that opens one camera through OpenCV, processes every
frame with MediaPipe Face Landmarker, and sends rolling video chunks to
OpenFace 2.2 `FeatureExtraction.exe` in a background subprocess.

The same window displays:

- MediaPipe face landmarks and blendshapes
- OpenFace eye gaze
- OpenFace head pose
- OpenFace Action Units
- OpenFace confidence and result age

## Important limitation

The prebuilt OpenFace 2.2 executable does not provide a documented Python API
or `stdin` video-stream input. It accepts a video file, image directory, or
camera device. This project therefore gives MediaPipe/OpenCV exclusive camera
ownership and sends short rolling AVI chunks to OpenFace.

MediaPipe results are live. OpenFace results are delayed by the chunk duration
plus processing time. The window reports this delay as `OF age`.

## Requirements

- Windows 10 or Windows 11
- 64-bit Python (Python 3.11 or 3.12 recommended)
- OpenFace 2.2 Windows x64 with its models downloaded
- A webcam or Windows-compatible camera such as Insta360 in Webcam Mode

## Installation

1. Clone or download this repository.
2. Copy `config.example.json` to a new file named `config.json`.
3. Edit `openface_exe` in `config.json` so it points to your local
   `FeatureExtraction.exe`.
4. Run `setup.bat` once.
5. Run `run.bat`.
6. Press `Q` or `Esc` in the camera window to stop.

Example configuration:

```json
{
  "openface_exe": "C:\\OpenFace_2.2.0_win_x64\\FeatureExtraction.exe",
  "camera_index": 0,
  "camera_width": 640,
  "camera_height": 480,
  "camera_fps": 30,
  "chunk_seconds": 2.0,
  "max_pending_chunks": 2,
  "openface_extra_args": []
}
```

Use `camera_index` 0, 1, or 2 to select a laptop webcam, USB camera, or
Insta360 camera. Close Camera, Zoom, Teams, OBS, and camera-controller previews
before running because only one application may be able to own the camera.

## Output

Merged session measurements are written to:

```text
sessions/merged_YYYYMMDD_HHMMSS.csv
```

Per-chunk OpenFace output is written under:

```text
runtime/openface/
```

These generated folders, the virtual environment, downloaded model, and
machine-specific `config.json` are intentionally excluded from Git.

## CSV fields

The merged CSV includes MediaPipe face detection, smile and blink
blendshapes, plus the latest available OpenFace confidence, gaze angles, head
pose, and selected Action Units. Empty OpenFace fields before the first chunk
finishes are expected.

## Accuracy

The output is not a universal accuracy percentage. Validate it in the actual
experiment environment using known gaze/head targets and ground truth.
Exclude frames with unsuccessful or low-confidence OpenFace tracking. Facial
blendshapes and Action Units represent facial movements; they should not be
treated as direct emotion diagnoses.

## Privacy

Camera recordings and measurement outputs can contain sensitive participant
data. They are excluded by `.gitignore`. Do not commit experiment data without
participant consent and approval from the relevant ethics process.

## License

This integration code is available under the MIT License. OpenFace and
MediaPipe retain their own licenses and attribution requirements.
