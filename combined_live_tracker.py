from __future__ import annotations

import csv
import argparse
import json
import math
import os
import queue
import shutil
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
MODEL_PATH = ROOT / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
RUNTIME = ROOT / "runtime"
CHUNKS = RUNTIME / "chunks"
OF_OUTPUT = RUNTIME / "openface"
SESSIONS = ROOT / "sessions"


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_model() -> None:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the official MediaPipe Face Landmarker model...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        MODEL_PATH.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download MediaPipe model. Download it manually from:\n{MODEL_URL}\n"
            f"and save it as:\n{MODEL_PATH}\nOriginal error: {exc}"
        ) from exc


def clean_runtime() -> None:
    if RUNTIME.exists():
        shutil.rmtree(RUNTIME)
    CHUNKS.mkdir(parents=True)
    OF_OUTPUT.mkdir(parents=True)
    SESSIONS.mkdir(parents=True, exist_ok=True)


@dataclass
class SharedOpenFaceResult:
    lock: threading.Lock = field(default_factory=threading.Lock)
    values: dict[str, float] = field(default_factory=dict)
    source_chunk: str = ""
    source_end_monotonic: float = 0.0
    completed_monotonic: float = 0.0
    error: str = "Waiting for first OpenFace chunk"
    processed: int = 0
    dropped: int = 0


def number(row: dict[str, str], key: str) -> float:
    raw = row.get(key, row.get(f" {key}", "nan"))
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return math.nan


OPENFACE_COLUMNS = [
    "frame", "timestamp", "confidence", "success",
    "gaze_angle_x", "gaze_angle_y",
    "pose_Tx", "pose_Ty", "pose_Tz", "pose_Rx", "pose_Ry", "pose_Rz",
    "AU01_r", "AU02_r", "AU04_r", "AU06_r", "AU12_r", "AU25_r", "AU26_r", "AU45_r",
]


def read_last_good_csv(path: Path) -> dict[str, float]:
    last: dict[str, float] | None = None
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, skipinitialspace=True):
            candidate = {name: number(row, name) for name in OPENFACE_COLUMNS}
            if candidate["success"] >= 0.5 and candidate["confidence"] >= 0.2:
                last = candidate
    if last is None:
        raise RuntimeError("OpenFace CSV did not contain a successful face row")
    return last


class OpenFaceWorker(threading.Thread):
    def __init__(
        self,
        exe: Path,
        jobs: queue.Queue[tuple[Path, float] | None],
        shared: SharedOpenFaceResult,
        extra_args: list[str],
    ) -> None:
        super().__init__(daemon=True)
        self.exe, self.jobs, self.shared, self.extra_args = exe, jobs, shared, extra_args

    def run(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                self.jobs.task_done()
                return
            chunk_path, chunk_end = job
            chunk_out = OF_OUTPUT / chunk_path.stem
            chunk_out.mkdir(parents=True, exist_ok=True)
            command = [
                str(self.exe), "-f", str(chunk_path), "-out_dir", str(chunk_out),
                "-pose", "-gaze", "-aus",
                *self.extra_args,
            ]
            startupinfo = None
            creationflags = 0
            if os.name == "nt":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                creationflags = subprocess.CREATE_NO_WINDOW
            try:
                completed = subprocess.run(
                    command,
                    cwd=self.exe.parent,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    startupinfo=startupinfo,
                    creationflags=creationflags,
                )
                if completed.returncode != 0:
                    detail = (completed.stderr or completed.stdout or "unknown error").strip()[-500:]
                    raise RuntimeError(f"OpenFace exit {completed.returncode}: {detail}")
                csv_path = chunk_out / f"{chunk_path.stem}.csv"
                if not csv_path.exists():
                    candidates = list(chunk_out.glob("*.csv"))
                    if not candidates:
                        raise FileNotFoundError(f"No CSV in {chunk_out}")
                    csv_path = candidates[0]
                values = read_last_good_csv(csv_path)
                with self.shared.lock:
                    self.shared.values = values
                    self.shared.source_chunk = chunk_path.name
                    self.shared.source_end_monotonic = chunk_end
                    self.shared.completed_monotonic = time.monotonic()
                    self.shared.error = ""
                    self.shared.processed += 1
            except Exception as exc:
                with self.shared.lock:
                    self.shared.error = str(exc)
            finally:
                chunk_path.unlink(missing_ok=True)
                self.jobs.task_done()


def put_latest(jobs: queue.Queue, item: tuple[Path, float], shared: SharedOpenFaceResult) -> None:
    try:
        jobs.put_nowait(item)
    except queue.Full:
        try:
            old = jobs.get_nowait()
            if old is not None:
                old[0].unlink(missing_ok=True)
            jobs.task_done()
            with shared.lock:
                shared.dropped += 1
        except queue.Empty:
            pass
        jobs.put_nowait(item)


def make_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Could not create AVI chunk (MJPG codec unavailable)")
    return writer


def blendshape_map(result: Any) -> dict[str, float]:
    if not result.face_blendshapes:
        return {}
    return {item.category_name: float(item.score) for item in result.face_blendshapes[0]}


def draw_mediapipe(frame: np.ndarray, result: Any) -> None:
    if not result.face_landmarks:
        return
    h, w = frame.shape[:2]
    for i, point in enumerate(result.face_landmarks[0]):
        if i % 4 == 0:
            cv2.circle(frame, (int(point.x * w), int(point.y * h)), 1, (80, 255, 80), -1)


def rad_to_deg(value: float) -> float:
    return math.degrees(value) if math.isfinite(value) else math.nan


def text_line(frame: np.ndarray, text: str, row: int, color=(240, 240, 240)) -> None:
    cv2.putText(frame, text, (12, 26 + row * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 1, cv2.LINE_AA)


def csv_to_xlsx(csv_path: Path) -> Path:
    """Create a real Excel workbook; useful when Windows regional CSV separators differ."""
    xlsx_path = csv_path.with_suffix(".xlsx")
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Merged measurements"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row_index, row in enumerate(csv.reader(handle), start=1):
            sheet.append(row)
            if row_index == 1:
                for cell in sheet[1]:
                    cell.font = Font(bold=True)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for index, column_cells in enumerate(sheet.columns, start=1):
        width = min(45, max(12, max(len(str(cell.value or "")) for cell in column_cells) + 2))
        sheet.column_dimensions[get_column_letter(index)].width = width
    workbook.save(xlsx_path)
    return xlsx_path


def preflight(config: dict[str, Any]) -> Path:
    exe = Path(config["openface_exe"]).expanduser()
    if not exe.is_file():
        raise FileNotFoundError(
            f"FeatureExtraction.exe was not found:\n{exe}\nEdit openface_exe in {CONFIG_PATH}"
        )
    return exe


def main() -> None:
    config = load_config()
    exe = preflight(config)
    ensure_model()
    clean_runtime()

    cap = cv2.VideoCapture(int(config.get("camera_index", 0)), cv2.CAP_DSHOW if os.name == "nt" else 0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(config.get("camera_width", 640)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(config.get("camera_height", 480)))
    cap.set(cv2.CAP_PROP_FPS, float(config.get("camera_fps", 30)))
    if not cap.isOpened():
        raise RuntimeError("Could not open camera. Close other camera apps or change camera_index in config.json")

    ok, first = cap.read()
    if not ok:
        raise RuntimeError("Camera opened but did not return a frame")
    height, width = first.shape[:2]
    fps = float(config.get("camera_fps", 30))
    chunk_seconds = max(0.5, float(config.get("chunk_seconds", 2.0)))

    shared = SharedOpenFaceResult()
    jobs: queue.Queue[tuple[Path, float] | None] = queue.Queue(maxsize=max(1, int(config.get("max_pending_chunks", 2))))
    worker = OpenFaceWorker(exe, jobs, shared, list(config.get("openface_extra_args", [])))
    worker.start()

    session_path = SESSIONS / time.strftime("merged_%Y%m%d_%H%M%S.csv")
    log_file = session_path.open("w", encoding="utf-8", newline="")
    log_columns = [
        "local_time", "mediapipe_face", "mp_smile_left", "mp_smile_right",
        "mp_blink_left", "mp_blink_right", "openface_status", "openface_error",
        "openface_age_s", "openface_chunks_processed", "openface_chunks_dropped",
        *OPENFACE_COLUMNS,
    ]
    log = csv.DictWriter(log_file, fieldnames=log_columns)
    log.writeheader()

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )

    chunk_index = 0
    chunk_start = time.monotonic()
    chunk_path = CHUNKS / f"chunk_{chunk_index:06d}.avi"
    writer = make_writer(chunk_path, fps, (width, height))
    start = time.monotonic()
    frame = first
    last_log = 0.0

    try:
        with FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                now = time.monotonic()
                writer.write(frame)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((now - start) * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                shapes = blendshape_map(result)
                display = frame.copy()
                draw_mediapipe(display, result)

                with shared.lock:
                    of = dict(shared.values)
                    of_error = shared.error
                    of_age = now - shared.source_end_monotonic if shared.source_end_monotonic else math.nan
                    processed, dropped = shared.processed, shared.dropped

                text_line(display, f"MediaPipe: {'FACE' if result.face_landmarks else 'no face'}", 0, (80, 255, 80))
                smile = max(shapes.get("mouthSmileLeft", 0.0), shapes.get("mouthSmileRight", 0.0))
                blink = max(shapes.get("eyeBlinkLeft", 0.0), shapes.get("eyeBlinkRight", 0.0))
                text_line(display, f"MP smile {smile:.2f} | blink {blink:.2f}", 1)
                if of:
                    text_line(display, f"OF age {of_age:.1f}s | confidence {of['confidence']:.2f}", 2, (0, 220, 255))
                    text_line(display, f"Head deg P {rad_to_deg(of['pose_Rx']):+.1f}  Y {rad_to_deg(of['pose_Ry']):+.1f}  R {rad_to_deg(of['pose_Rz']):+.1f}", 3)
                    text_line(display, f"Gaze deg X {rad_to_deg(of['gaze_angle_x']):+.1f}  Y {rad_to_deg(of['gaze_angle_y']):+.1f}", 4)
                    text_line(display, f"AU12 smile {of['AU12_r']:.2f} | AU45 blink {of['AU45_r']:.2f}", 5)
                else:
                    text_line(display, f"OpenFace: {of_error[:70]}", 2, (0, 180, 255))
                text_line(display, f"OF chunks processed {processed} | dropped {dropped}", 6)
                text_line(display, "Q or ESC: quit", 7, (180, 180, 180))
                cv2.imshow("One camera: MediaPipe + OpenFace 2.2", display)

                if now - last_log >= 0.1:
                    row: dict[str, Any] = {
                        "local_time": time.time(),
                        "mediapipe_face": int(bool(result.face_landmarks)),
                        "mp_smile_left": shapes.get("mouthSmileLeft", math.nan),
                        "mp_smile_right": shapes.get("mouthSmileRight", math.nan),
                        "mp_blink_left": shapes.get("eyeBlinkLeft", math.nan),
                        "mp_blink_right": shapes.get("eyeBlinkRight", math.nan),
                        "openface_status": "ready" if of else ("error" if of_error and not of_error.startswith("Waiting") else "waiting"),
                        "openface_error": of_error,
                        "openface_age_s": of_age,
                        "openface_chunks_processed": processed,
                        "openface_chunks_dropped": dropped,
                    }
                    row.update(of)
                    log.writerow(row)
                    log_file.flush()
                    last_log = now

                if now - chunk_start >= chunk_seconds:
                    writer.release()
                    put_latest(jobs, (chunk_path, now), shared)
                    chunk_index += 1
                    chunk_path = CHUNKS / f"chunk_{chunk_index:06d}.avi"
                    writer = make_writer(chunk_path, fps, (width, height))
                    chunk_start = now

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                ok, frame = cap.read()
                if not ok:
                    break
    finally:
        writer.release()
        cap.release()
        cv2.destroyAllWindows()
        log_file.close()
        chunk_path.unlink(missing_ok=True)
        try:
            jobs.put_nowait(None)
        except queue.Full:
            pass
        try:
            excel_path = csv_to_xlsx(session_path)
            print(f"Merged Excel workbook: {excel_path}")
        except Exception as exc:
            print(f"Could not create XLSX: {exc}")
        print(f"Merged session CSV: {session_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One-camera MediaPipe + OpenFace 2.2 tracker")
    parser.add_argument("--check", action="store_true", help="check configuration without opening the camera")
    args = parser.parse_args()
    try:
        if args.check:
            checked_exe = preflight(load_config())
            print(f"OK: configuration is valid and OpenFace exists at {checked_exe}")
        else:
            main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        raise
