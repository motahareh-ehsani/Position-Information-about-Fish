"""
FishLab Complete System - YOLO Tracking + Quality Stats
=======================================================
Changes vs previous version:
  - Tracking file: NaN for missing detections (not last position, not 0)
  - Tracking file: tracking_quality column REMOVED, replaced by black_frame (yes/no)
      columns: timestamp  frame  x  y  conf  state  black_frame
  - Every frame index 0–2999 gets exactly one row, sorted by frame at batch end
  - Speed: computed only between consecutive valid detections, divided by
    actual elapsed time — repeated frames and black frames are skipped
  - Stats page: GROUPS tab with 5 box plots (10 MIN, HOURLY, DAILY, WEEKLY,
    MONTHLY); each compares 6/6, 12/12, 18/18 light cycles, y = Activity (cm/s)
  - Stats: % detected / % moving / n under each box; CSV + PNG saved per batch
  - Stats page: FISH tab — one row per period (10 MIN … MONTHLY), three plots
    per row (Group 6/6, 12/12, 18/18), one box per fish; per-fish CSV per batch
  - Fix: the batch still being recorded is never used (10 MIN "no data" bug)

Requirements:
    pip install flask requests opencv-python-headless numpy waitress ultralytics
    cloudflared.exe must be at C:\\cloudflared\\cloudflared.exe

Run: python fishlab_yolo.py
Open: http://localhost:5000  /stats  → cameras.nothospan.com
"""

from __future__ import annotations

import cv2
import math
import os, sys, time, datetime, threading, subprocess, signal
import requests
import numpy as np
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# ─────────────────────────────────────────────────────────────
# AUTO-INSTALL
# ─────────────────────────────────────────────────────────────
try:
    import ultralytics
    print(f"[Setup] ultralytics {ultralytics.__version__} ✅")
except ImportError:
    print("[Setup] installing ultralytics...")
    subprocess.run([sys.executable, "-m", "pip", "install", "ultralytics", "--quiet"], check=True)
    print("[Setup] ultralytics installed ✅")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print(f"[Setup] matplotlib {matplotlib.__version__} ✅")
except ImportError:
    print("[Setup] installing matplotlib...")
    subprocess.run([sys.executable, "-m", "pip", "install", "matplotlib", "--quiet", "--break-system-packages"], check=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print("[Setup] matplotlib installed ✅")

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from flask import Flask, Response, render_template_string, jsonify, send_file, request as freq, abort

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

CAMERA_IPS = [
    "192.168.20.131",
    "192.168.20.121",
    "192.168.20.130",
    "192.168.20.126",
    "192.168.20.136",
    "192.168.20.133",
    "192.168.20.135",
    "192.168.20.125",
    "192.168.20.137",
    "192.168.20.139",
]

EXPERIMENT_START  = datetime.datetime(2026, 3, 10, 6, 0, 0)
VIDEO_DURATION    = 600
FPS               = 5
FRAME_INTERVAL    = 1.0 / FPS
TOTAL_FRAMES      = VIDEO_DURATION * FPS
ROOT_FOLDER       = "C:/Users/Nothospan Vision/Desktop/video10min"
REPORTS_ROOT      = os.path.join(ROOT_FOLDER, "reports")
DASHBOARD_PORT    = 5000
STATS_PORT        = 5001
CLOUDFLARED_EXE   = r"C:\cloudflared\cloudflared.exe"
GOOGLE_SCRIPT_URL = "https://script.google.com/macros/s/AKfycbxZML36LrSBNY2hJq5iqmGRnJI-DPf0Cy-rS7HFNovs-WaZHEDjQQHUXVYitEzpO-Jd/exec"

# YOLO
YOLO_MODEL_PATH = r"C:\Users\Utente\Desktop\fish_model.pt"
CONF_THRESHOLD  = 0.3
MAX_JUMP        = 0.3
LOST_AFTER      = 5
QUEUE_SIZE      = 4
WORKERS         = 2
IMGSZ           = 320
TOP_K           = 5

# Tank dimensions (cm) for speed in cm/s
TANK_WIDTH_CM  = 8.0
TANK_HEIGHT_CM = 10.0

# Speed threshold: below this → fish is considered stationary (norm units/s)
MOVING_THRESHOLD = 0.005  # ~0.04–0.08 cm/s depending on tank

# Tracking folder
TRACKING_FOLDER = os.path.join(ROOT_FOLDER, "tracking")
STATS_FOLDER    = os.path.join(ROOT_FOLDER, "stats")

os.makedirs(ROOT_FOLDER,   exist_ok=True)
os.makedirs(REPORTS_ROOT,  exist_ok=True)
os.makedirs(TRACKING_FOLDER, exist_ok=True)
os.makedirs(STATS_FOLDER,  exist_ok=True)

# ─────────────────────────────────────────────────────────────
# SHUTDOWN
# ─────────────────────────────────────────────────────────────

_all_processes = []

def _shutdown(sig=None, frame=None):
    print("\n[Shutdown] Stopping...")
    for p in _all_processes:
        try: p.terminate()
        except: pass
    sys.exit(0)

signal.signal(signal.SIGINT,  _shutdown)
signal.signal(signal.SIGTERM, _shutdown)

# ─────────────────────────────────────────────────────────────
# TRACKING CORE
# ─────────────────────────────────────────────────────────────

@dataclass
class Candidate:
    x: float; y: float; w: float; h: float; conf: float

@dataclass
class Detection:
    x: float; y: float; w: float; h: float; conf: float; state: str


class SingleFishTracker:
    """One fish per camera. Returns None on no detection (never holds last pos for stats)."""
    def __init__(self, max_jump=MAX_JUMP, lost_after=LOST_AFTER):
        self._max_jump   = max_jump
        self._lost_after = lost_after
        self.last: Optional[Candidate] = None
        self.misses = 0

    def update(self, candidates: list[Candidate]) -> tuple[Optional[Candidate], str]:
        if not candidates:
            self.misses += 1
            if self.misses >= self._lost_after:
                self.last = None
                return None, "lost"
            return (self.last, "locked") if self.last else (None, "lost")
        chosen = candidates[0]
        if self.last is not None:
            near = [c for c in candidates
                    if math.hypot(c.x - self.last.x, c.y - self.last.y) <= self._max_jump]
            if near:
                chosen = min(near, key=lambda c: math.hypot(c.x - self.last.x, c.y - self.last.y))
        self.last  = chosen
        self.misses = 0
        return chosen, "locked"

    def reset(self):
        self.last  = None
        self.misses = 0


class UltralyticsBackend:
    def __init__(self, model_path):
        from ultralytics import YOLO
        self._model = YOLO(model_path)
        self._lock  = threading.Lock()
        print(f"[YOLO] Model loaded: {model_path}")

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        with self._lock:
            res = self._model.predict(frame_bgr, imgsz=IMGSZ, conf=CONF_THRESHOLD, verbose=False)[0]
        out = []
        for box in res.boxes[:TOP_K]:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            out.append(Candidate(
                x=((x1+x2)/2)/w, y=((y1+y2)/2)/h,
                w=(x2-x1)/w,    h=(y2-y1)/h,
                conf=float(box.conf[0])))
        return out

    def close(self): self._model = None

# ─────────────────────────────────────────────────────────────
# SNAPSHOT / ANNOTATED STORE
# ─────────────────────────────────────────────────────────────

snapshot_store  = {}
annotated_store = {}
detection_store = {}
snapshot_lock   = threading.Lock()
annotated_lock  = threading.Lock()
detection_lock  = threading.Lock()
camera_status   = {ip: "starting" for ip in CAMERA_IPS}
status_lock     = threading.Lock()

def _make_placeholder(text, color=(20, 20, 20)):
    img = np.full((240, 320, 3), color, dtype=np.uint8)
    cv2.putText(img, text, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 120), 1, cv2.LINE_AA)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()

DARK_FRAME  = _make_placeholder("DARK PERIOD", (10, 10, 20))
ERROR_FRAME = _make_placeholder("NO SIGNAL",   (20, 8, 8))

for ip in CAMERA_IPS:
    snapshot_store[ip]  = ERROR_FRAME
    annotated_store[ip] = ERROR_FRAME
    detection_store[ip] = None
    camera_status[ip]   = "starting"

# ─────────────────────────────────────────────────────────────
# TRACKER SERVICE
# ─────────────────────────────────────────────────────────────

@dataclass
class _Job:
    ip: str; frame: np.ndarray; timestamp: datetime.datetime; batch_frame_idx: int = 0


class TrackerService:
    def __init__(self):
        self._backend  = None
        self._trackers = {ip: SingleFishTracker() for ip in CAMERA_IPS}
        self._cond     = threading.Condition()
        self._queue: deque[_Job] = deque()
        self._running  = True
        self._pending  = 0          # jobs queued or being processed
        self._workers  = [
            threading.Thread(target=self._worker, name=f"track-{i}", daemon=True)
            for i in range(max(1, WORKERS))
        ]

    def start(self):
        try:
            self._backend = UltralyticsBackend(YOLO_MODEL_PATH)
            dummy = np.zeros((240, 320, 3), dtype=np.uint8)
            self._backend.detect(dummy)
            print("[YOLO] Warm-up done ✅")
        except Exception as e:
            print(f"[YOLO] Failed to load model: {e}")
            self._backend = None
        for w in self._workers:
            w.start()
        print(f"[YOLO] {WORKERS} worker(s) started")

    def submit(self, ip, frame, timestamp, batch_frame_idx=0):
        with self._cond:
            if not self._running: return
            while len(self._queue) >= QUEUE_SIZE * len(CAMERA_IPS):
                # Queue full: drop the oldest job but still log its row
                # (real image, YOLO skipped → NaN, state=no, black_frame=no)
                old = self._queue.popleft()
                self._pending -= 1
                _write_track_row(old.ip, old.timestamp, old.batch_frame_idx,
                                 "NaN", "NaN", "NaN", "no", "no")
            self._queue.append(_Job(ip=ip, frame=frame, timestamp=timestamp,
                                    batch_frame_idx=batch_frame_idx))
            self._pending += 1
            self._cond.notify_all()

    def wait_idle(self, timeout=30.0):
        """Block until all queued YOLO jobs are written (call before closing files)."""
        end = time.monotonic() + timeout
        with self._cond:
            while self._pending > 0:
                left = end - time.monotonic()
                if left <= 0:
                    print(f"[YOLO] wait_idle timeout, {self._pending} job(s) still pending")
                    return
                self._cond.wait(min(left, 0.5))

    def _worker(self):
        while True:
            with self._cond:
                while self._running and not self._queue:
                    self._cond.wait(0.5)
                if not self._running and not self._queue:
                    return
                job = self._queue.popleft()
            try:
                self._process(job)
            finally:
                with self._cond:
                    self._pending -= 1
                    self._cond.notify_all()

    def _process(self, job: _Job):
        ip    = job.ip
        frame = job.frame.copy()
        if self._backend is None:
            candidates = []
        else:
            try:
                candidates = self._backend.detect(frame)
            except Exception as e:
                print(f"[YOLO] Error {ip}: {e}")
                candidates = []

        tracker       = self._trackers[ip]
        chosen, state = tracker.update(candidates)

        det = None
        if chosen is not None:
            det = Detection(x=chosen.x, y=chosen.y, w=chosen.w, h=chosen.h,
                            conf=chosen.conf, state=state)
        with detection_lock:
            detection_store[ip] = det

        # Write tracking row — use batch_frame_idx so every slot is guaranteed unique.
        # Only a fresh YOLO hit in THIS frame counts as "detection"; when the tracker
        # is just holding the last position (no candidates now), write NaN instead.
        fresh = det if candidates else None
        write_tracking_row(ip, fresh, state, job.timestamp, job.batch_frame_idx)

        annotated = self._draw(frame, det, ip)
        _, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with annotated_lock:
            annotated_store[ip] = buf.tobytes()

    def _draw(self, frame, det, ip):
        h, w = frame.shape[:2]
        if det is not None and det.state == "locked":
            cx, cy = int(det.x * w), int(det.y * h)
            bw, bh = int(det.w * w), int(det.h * h)
            x1, y1 = max(0, cx - bw//2), max(0, cy - bh//2)
            x2, y2 = min(w, cx + bw//2), min(h, cy + bh//2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 100), 2)
            cv2.putText(frame, f"Fish {det.conf:.0%}", (x1, max(y1-6, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 100), 1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
            cv2.putText(frame, f"x:{det.x:.2f} y:{det.y:.2f}", (4, h-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 200), 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, "no", (4, h-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(frame, ip.split(".")[-1], (w-28, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
        return frame

    def stop(self):
        with self._cond:
            self._running = False
            self._cond.notify_all()
        for w in self._workers:
            w.join(timeout=2.0)
        if self._backend:
            self._backend.close()


tracker_service = TrackerService()

# ─────────────────────────────────────────────────────────────
# TRACKING FILE WRITER
#
# Tracking file format (tab-separated):
#   timestamp  frame  x  y  conf  state  black_frame
#
# Columns:
#   timestamp   — capture time (ms precision)
#   frame       — monotonic frame index 0–2999 within the 10-min batch
#   x, y        — normalised fish position (0–1); NaN when not detected
#   conf        — YOLO confidence (0–1); NaN when not detected
#   state       — "detection" when YOLO locked on fish; "no" otherwise
#   black_frame — "yes" if the camera sent a bad/dropped frame (YOLO never ran)
#                 "no"  if YOLO ran on a real image (fish may still be undetected)
#
# This lets you distinguish:
#   state=detection, black_frame=no  → fish found by YOLO ✓
#   state=no,        black_frame=no  → real image, YOLO missed / fish not visible
#   state=no,        black_frame=yes → camera fault; YOLO never had a chance
# ─────────────────────────────────────────────────────────────

_track_files: dict[str, object] = {}
_track_lock  = threading.Lock()
# Frame index comes from the recording loop directly (batch_frame_idx = 0-based idx).


def _get_track_file(ip: str, batch_start: datetime.datetime):
    cam_folder = os.path.join(TRACKING_FOLDER, ip, batch_start.strftime("%Y-%m-%d"))
    os.makedirs(cam_folder, exist_ok=True)
    start_str = batch_start.strftime("%H-%M-%S")
    end_str   = (batch_start + datetime.timedelta(seconds=VIDEO_DURATION)).strftime("%H-%M-%S")
    path = os.path.join(cam_folder, f"{start_str}-{end_str}_{ip}.txt")
    f = open(path, "w", encoding="utf-8")
    f.write("timestamp\tframe\tx\ty\tconf\tstate\tblack_frame\n")
    f.flush()
    return f


def _write_track_row(ip: str, ts: datetime.datetime, batch_frame_idx: int,
                     x, y, conf, state: str, black_frame: str) -> None:
    """Low-level: write one row to the tracking file for `ip`."""
    with _track_lock:
        if ip not in _track_files or _track_files[ip] is None:
            return
        f = _track_files[ip]
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    row = f"{ts_str}\t{batch_frame_idx}\t{x}\t{y}\t{conf}\t{state}\t{black_frame}\n"
    try:
        f.write(row)
        f.flush()
    except Exception as e:
        print(f"[Tracking] Write error {ip}: {e}")


def write_tracking_row(ip: str, det, state: str, ts: datetime.datetime,
                       batch_frame_idx: int = 0) -> None:
    """
    Called by the YOLO worker after processing a real (non-black) frame.
      det!=None and state=="locked" → fish detected; write real x,y,conf
      det==None or state!="locked"  → YOLO ran but missed; write NaN
    black_frame is always "no" here — the recording loop already wrote "yes"
    rows for bad frames before submitting to YOLO.
    """
    if det is not None and det.state == "locked":
        _write_track_row(ip, ts, batch_frame_idx,
                         f"{det.x:.4f}", f"{det.y:.4f}", f"{det.conf:.3f}",
                         "detection", "no")
    else:
        _write_track_row(ip, ts, batch_frame_idx,
                         "NaN", "NaN", "NaN", "no", "no")


def write_black_tracking_row(ip: str, ts: datetime.datetime, batch_frame_idx: int = 0) -> None:
    """Camera sent a bad/dropped frame — YOLO never ran. black_frame=yes."""
    _write_track_row(ip, ts, batch_frame_idx, "NaN", "NaN", "NaN", "no", "yes")


def open_tracking_files(active_cameras: list, batch_start: datetime.datetime):
    with _track_lock:
        for ip in active_cameras:
            old = _track_files.get(ip)
            if old:
                try: old.close()
                except: pass
            _track_files[ip] = _get_track_file(ip, batch_start)
    print(f"[Tracking] Opened files for {len(active_cameras)} cameras")


def _sort_track_file(path: str):
    """Rewrite a tracking file with rows ordered by frame index.
    (YOLO rows arrive later than black-frame rows, so the raw file is out of order.)"""
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) < 2:
            return
        header, body = lines[0], [l for l in lines[1:] if l.strip()]
        def key(l):
            try: return int(l.split("\t")[1])
            except Exception: return 10**9
        body.sort(key=key)
        with open(path, "w", encoding="utf-8") as f:
            f.write(header)
            f.writelines(body)
    except Exception as e:
        print(f"[Tracking] Sort error {path}: {e}")


def close_tracking_files():
    paths = []
    with _track_lock:
        for ip, f in _track_files.items():
            if f:
                paths.append(f.name)
                try: f.close()
                except: pass
        _track_files.clear()
    for p in paths:
        _sort_track_file(p)

# ─────────────────────────────────────────────────────────────
# ACTIVITY STATISTICS (per light-cycle group)
#
# Box plots compare the three light-cycle groups:
#     A = 6/6   (cams 101–120)
#     B = 12/12 (cams 121–140)
#     C = 18/18 (cams 141+)
# over five windows:
#     10 MIN  → last completed 10-min batch
#     HOURLY  → last 60 min
#     DAILY   → today (since 00:00)
#     WEEKLY  → today + previous 6 days
#     MONTHLY → today + previous 29 days
#
# Activity = swimming speed in cm/s, computed between consecutive YOLO
# detections (actual dt, gaps > 5 s skipped). Only "moving" intervals
# (speed > MOVING_THRESHOLD) go into the box; % moving is shown separately.
# black_frame=yes rows never contribute a position.
#
# To stay fast over a month of data, every tracking file is reduced to a
# small log-spaced histogram of speeds; quartiles are read from the summed
# histograms (error ≈ 3 %). Full past days are cached as one summary each.
# ─────────────────────────────────────────────────────────────

GROUPS      = ["A", "B", "C"]
GROUP_LABEL = {"A": "6/6", "B": "12/12", "C": "18/18"}

# (key, title, rolling window seconds or None for calendar days, n calendar days)
PERIODS = [
    ("ten_min", "10 MIN",  VIDEO_DURATION, None),
    ("hour",    "HOURLY",  3600,           None),
    ("day",     "DAILY",   None,           1),
    ("week",    "WEEKLY",  None,           7),
    ("month",   "MONTHLY", None,           30),
]

MAX_GAP_SECONDS     = 5.0
MIN_SAMPLES_FOR_BOX = 5
RELIABLE_N          = 30

HIST_LO, HIST_HI, HIST_BINS = 1e-2, 50.0, 250      # cm/s
HIST_EDGES = np.logspace(np.log10(HIST_LO), np.log10(HIST_HI), HIST_BINS + 1)


def parse_tracking_file(path: str):
    """
    Returns (rows, total_rows, valid_rows, black_rows)
      rows — list of (timestamp, x, y) for detection rows only, sorted by time
    Format: timestamp frame x y conf state black_frame
    (older files with tracking_quality in col 7: real x/y = detection)
    """
    rows, total_rows, valid_rows, black_rows = [], 0, 0, 0
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return rows, 0, 0, 0

    header = lines[0].strip().split("\t") if lines else []
    has_black_col = len(header) >= 7 and header[6] == "black_frame"

    for line in lines[1:]:
        parts = line.strip().split("\t")
        if len(parts) < 6:
            continue
        total_rows += 1
        if has_black_col and len(parts) >= 7:
            if parts[6].strip().lower() == "yes":
                black_rows += 1
                continue
            is_detection = parts[5].strip() == "detection"
        else:
            is_detection = True   # old format: decided by x/y below
        if not is_detection:
            continue
        try:
            ts = datetime.datetime.strptime(parts[0], "%Y-%m-%d %H:%M:%S.%f")
        except ValueError:
            try:
                ts = datetime.datetime.strptime(parts[0], "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
        try:
            x, y = float(parts[2]), float(parts[3])
        except ValueError:
            continue
        if math.isnan(x) or math.isnan(y):
            continue
        rows.append((ts, x, y))
        valid_rows += 1

    rows.sort(key=lambda r: r[0])
    return rows, total_rows, valid_rows, black_rows


def compute_speeds(rows: list):
    """Returns (all_speeds, moving_speeds) in normalised units/s."""
    all_speeds = []
    for i in range(1, len(rows)):
        ts1, x1, y1 = rows[i-1]
        ts2, x2, y2 = rows[i]
        dt = (ts2 - ts1).total_seconds()
        if dt <= 0 or dt > MAX_GAP_SECONDS:
            continue
        all_speeds.append(math.hypot(x2 - x1, y2 - y1) / dt)
    moving = [s for s in all_speeds if s > MOVING_THRESHOLD]
    return all_speeds, moving


def speed_to_cms(speed_norm: float) -> float:
    """Normalised speed → cm/s (RMS of tank width/height)."""
    return speed_norm * math.sqrt(TANK_WIDTH_CM**2 + TANK_HEIGHT_CM**2) / math.sqrt(2)


class Summary:
    """Mergeable summary of a tracking file / day / group."""
    __slots__ = ("hist", "n_total", "n_valid", "n_black", "n_speeds",
                 "n_moving", "vmin", "vmax", "vsum")

    def __init__(self):
        self.hist = np.zeros(HIST_BINS, dtype=np.int64)
        self.n_total = self.n_valid = self.n_black = 0
        self.n_speeds = self.n_moving = 0
        self.vmin, self.vmax, self.vsum = math.inf, -math.inf, 0.0

    def add(self, o: "Summary"):
        self.hist += o.hist
        self.n_total  += o.n_total;  self.n_valid  += o.n_valid
        self.n_black  += o.n_black;  self.n_speeds += o.n_speeds
        self.n_moving += o.n_moving; self.vsum     += o.vsum
        self.vmin = min(self.vmin, o.vmin)
        self.vmax = max(self.vmax, o.vmax)


def _summarize_file_uncached(path: str) -> Summary:
    rows, total, valid, black = parse_tracking_file(path)
    all_s, moving = compute_speeds(rows)
    s = Summary()
    s.n_total, s.n_valid, s.n_black = total, valid, black
    s.n_speeds, s.n_moving = len(all_s), len(moving)
    if moving:
        cms = np.array([speed_to_cms(v) for v in moving], dtype=float)
        clipped = np.clip(cms, HIST_LO, HIST_HI * 0.999999)
        s.hist = np.histogram(clipped, bins=HIST_EDGES)[0].astype(np.int64)
        s.vmin, s.vmax, s.vsum = float(cms.min()), float(cms.max()), float(cms.sum())
    return s


_file_cache: dict = {}     # path → (mtime, size, Summary)   (today + yesterday only)
_day_cache:  dict = {}     # (ip, date) → Summary            (finished days)
_cache_lock   = threading.Lock()
_compute_lock = threading.Lock()


def _summarize_file(path: str) -> Summary:
    try:
        st = os.stat(path)
    except OSError:
        return Summary()
    key = (st.st_mtime, st.st_size)
    with _cache_lock:
        hit = _file_cache.get(path)
    if hit and hit[:2] == key:
        return hit[2]
    s = _summarize_file_uncached(path)
    with _cache_lock:
        _file_cache[path] = (key[0], key[1], s)
    return s


def _norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def _open_track_paths() -> set:
    """Files currently being written (current batch) — excluded from stats."""
    with _track_lock:
        return {_norm(f.name) for f in _track_files.values() if f}


def _file_start(path: str) -> Optional[datetime.datetime]:
    """Batch start time from .../<YYYY-MM-DD>/<HH-MM-SS>-<HH-MM-SS>_<ip>.txt"""
    try:
        day = os.path.basename(os.path.dirname(path))
        hms = os.path.basename(path)[:8]
        return datetime.datetime.strptime(f"{day} {hms}", "%Y-%m-%d %H-%M-%S")
    except ValueError:
        return None


def _files_for_day(ip: str, day: datetime.date, open_paths: set) -> list:
    """[(start, path)] of finished tracking files for one camera and one day."""
    folder = os.path.join(TRACKING_FOLDER, ip, day.strftime("%Y-%m-%d"))
    if not os.path.isdir(folder):
        return []
    # A batch file can only be finished if it started at least ~10 min ago.
    # This also excludes the batch being recorded right now, even when the
    # stats thread lists the folder a moment before the new file is registered
    # as "open" (race that made the 10 MIN plot show "no data").
    latest_ok = datetime.datetime.now() - datetime.timedelta(seconds=VIDEO_DURATION - 5)
    out = []
    for f in os.listdir(folder):
        if not f.endswith(".txt"):
            continue
        p = os.path.join(folder, f)
        if _norm(p) in open_paths:
            continue
        t = _file_start(p)
        if t and t <= latest_ok:
            out.append((t, p))
    return sorted(out)


def _day_summary(ip: str, day: datetime.date, today: datetime.date, open_paths: set) -> Summary:
    """Finished days are computed once and cached; today is built from cached files."""
    if day < today:
        with _cache_lock:
            hit = _day_cache.get((ip, day))
        if hit is not None:
            return hit
        s = Summary()
        for _, p in _files_for_day(ip, day, open_paths):
            # yesterday's files are also needed for rolling windows → cache them
            s.add(_summarize_file(p) if day >= today - datetime.timedelta(days=1)
                  else _summarize_file_uncached(p))
        with _cache_lock:
            _day_cache[(ip, day)] = s
        return s
    s = Summary()
    for _, p in _files_for_day(ip, day, open_paths):
        s.add(_summarize_file(p))
    return s


def _hist_quantile(s: Summary, q: float) -> float:
    cum = np.cumsum(s.hist)
    target = q * s.n_moving
    i = int(np.searchsorted(cum, target, side="left"))
    i = min(max(i, 0), HIST_BINS - 1)
    prev = cum[i-1] if i > 0 else 0
    frac = (target - prev) / s.hist[i] if s.hist[i] else 0.5
    lo, hi = HIST_EDGES[i], HIST_EDGES[i+1]
    v = float(lo * (hi / lo) ** min(max(frac, 0.0), 1.0))
    return min(max(v, s.vmin), s.vmax)


def _group_result(s: Summary, n_cams: int) -> Optional[dict]:
    if s.n_total == 0:
        return None
    yolo_frames = s.n_total - s.n_black
    res = {
        "n_cameras":    n_cams,
        "pct_detected": round(100.0 * s.n_valid / yolo_frames, 1) if yolo_frames else 0.0,
        "pct_black":    round(100.0 * s.n_black / s.n_total, 1),
        "pct_moving":   round(100.0 * s.n_moving / s.n_speeds, 1) if s.n_speeds else 0.0,
        "n_frames":     s.n_total,
        "n_moving":     s.n_moving,
        "box":          None,
    }
    if s.n_moving >= MIN_SAMPLES_FOR_BOX:
        q1, med, q3 = (_hist_quantile(s, q) for q in (0.25, 0.5, 0.75))
        iqr = q3 - q1
        res["box"] = {
            "min":          round(s.vmin, 4),
            "whisker_low":  round(max(s.vmin, q1 - 1.5 * iqr), 4),
            "q1":           round(q1, 4),
            "median":       round(med, 4),
            "mean":         round(s.vsum / s.n_moving, 4),
            "q3":           round(q3, 4),
            "whisker_high": round(min(s.vmax, q3 + 1.5 * iqr), 4),
            "max":          round(s.vmax, 4),
            "n":            s.n_moving,
            "reliable":     s.n_moving >= RELIABLE_N,
        }
    return res


def compute_all_stats(now: Optional[datetime.datetime] = None) -> dict:
    now        = now or datetime.datetime.now()
    today      = now.date()
    yesterday  = today - datetime.timedelta(days=1)
    open_paths = _open_track_paths()

    # Recent finished files per camera (for 10-min / hourly rolling windows)
    recent = {ip: _files_for_day(ip, yesterday, open_paths) + _files_for_day(ip, today, open_paths)
              for ip in CAMERA_IPS}
    starts = [t for files in recent.values() for t, _ in files]
    ref_end = (max(starts) + datetime.timedelta(seconds=VIDEO_DURATION)) if starts else None

    periods_out = []
    for key, title, window, n_days in PERIODS:
        groups_out = {}
        if window is not None:
            since = ref_end - datetime.timedelta(seconds=window + 5) if ref_end else None
            rng = (f"{(ref_end - datetime.timedelta(seconds=window)).strftime('%H:%M')} – "
                   f"{ref_end.strftime('%H:%M')}"
                   if ref_end else "no data yet")
        else:
            first = today - datetime.timedelta(days=n_days - 1)
            rng = (today.strftime("%d %b %Y") if n_days == 1
                   else f"{first.strftime('%d %b')} – {today.strftime('%d %b %Y')}")

        fish_out = {}                         # ip → per-fish result (FISH tab)
        for g in GROUPS:
            agg, n_cams = Summary(), 0
            for ip in (ip for ip in CAMERA_IPS if get_group(ip) == g):
                cam = Summary()
                if window is not None:
                    if since is not None:
                        for t, p in recent[ip]:
                            if t >= since:
                                cam.add(_summarize_file(p))
                else:
                    for d in range(n_days):
                        cam.add(_day_summary(ip, today - datetime.timedelta(days=d),
                                             today, open_paths))
                fish_out[ip] = _group_result(cam, 1)
                if cam.n_total:
                    n_cams += 1
                    agg.add(cam)
            groups_out[g] = _group_result(agg, n_cams)

        periods_out.append({"key": key, "title": title, "range": rng,
                            "groups": groups_out, "fish": fish_out})

    # Drop cached files older than yesterday and day summaries older than the month window
    with _cache_lock:
        for p in [p for p in _file_cache
                  if (_file_start(p) or now).date() < yesterday]:
            del _file_cache[p]
        oldest = today - datetime.timedelta(days=40)
        for k in [k for k in _day_cache if k[1] < oldest]:
            del _day_cache[k]

    return {
        "updated":      now.strftime("%Y-%m-%d %H:%M:%S"),
        "group_labels": GROUP_LABEL,
        "fish_groups":  _fish_groups(),
        "periods":      periods_out,
    }


def _fish_groups() -> dict:
    """Group → list of camera IPs (one fish each), sorted by camera number."""
    return {g: sorted((ip for ip in CAMERA_IPS if get_group(ip) == g), key=get_camera_number)
            for g in GROUPS}


_stats_cache      = {"updated": None, "group_labels": GROUP_LABEL,
                     "fish_groups": {}, "periods": []}
_stats_cache_lock = threading.Lock()


def _update_stats_cache(save_files: bool, batch_start: Optional[datetime.datetime] = None):
    with _compute_lock:                      # never run two computations at once
        t0 = time.monotonic()
        data = compute_all_stats()
        with _stats_cache_lock:
            _stats_cache.clear()
            _stats_cache.update(data)
        print(f"[Stats] Updated in {time.monotonic() - t0:.1f}s")
    if save_files:
        _save_stats_files(data, batch_start or datetime.datetime.now())


def refresh_stats(active_cameras: list, batch_start: datetime.datetime):
    """Called after each batch (in a background thread)."""
    try:
        _update_stats_cache(save_files=True, batch_start=batch_start)
    except Exception as e:
        print(f"[Stats] Error: {e}")


def _save_stats_files(data: dict, batch_start: datetime.datetime):
    """One CSV + one PNG per batch: STATS_FOLDER/<date>/<HH-MM-SS>.csv|.png"""
    import csv
    folder = os.path.join(STATS_FOLDER, batch_start.strftime("%Y-%m-%d"))
    os.makedirs(folder, exist_ok=True)
    start_str = batch_start.strftime("%H-%M-%S")

    box_keys = ["min", "whisker_low", "q1", "median", "mean", "q3", "whisker_high", "max"]
    fields = (["period", "range", "group", "cycle", "n_cameras", "pct_detected",
               "pct_black", "pct_moving", "n_frames", "n_moving"]
              + [f"{k}_cms" for k in box_keys])
    try:
        with open(os.path.join(folder, f"{start_str}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for p in data["periods"]:
                for g in GROUPS:
                    r = p["groups"].get(g)
                    row = {"period": p["title"], "range": p["range"], "group": g,
                           "cycle": GROUP_LABEL[g]}
                    if r:
                        row.update({k: r[k] for k in ("n_cameras", "pct_detected", "pct_black",
                                                      "pct_moving", "n_frames", "n_moving")})
                        if r["box"]:
                            row.update({f"{k}_cms": r["box"][k] for k in box_keys})
                    w.writerow(row)
    except Exception as e:
        print(f"[Stats] CSV error: {e}")

    # Per-fish CSV (one row per period × camera): <HH-MM-SS>_fish.csv
    fish_fields = (["period", "range", "group", "cycle", "camera", "pct_detected",
                    "pct_black", "pct_moving", "n_frames", "n_moving"]
                   + [f"{k}_cms" for k in box_keys])
    try:
        with open(os.path.join(folder, f"{start_str}_fish.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fish_fields)
            w.writeheader()
            for p in data["periods"]:
                for g in GROUPS:
                    for ip in data.get("fish_groups", {}).get(g, []):
                        r = p.get("fish", {}).get(ip)
                        row = {"period": p["title"], "range": p["range"], "group": g,
                               "cycle": GROUP_LABEL[g], "camera": ip}
                        if r:
                            row.update({k: r[k] for k in ("pct_detected", "pct_black",
                                                          "pct_moving", "n_frames", "n_moving")})
                            if r["box"]:
                                row.update({f"{k}_cms": r["box"][k] for k in box_keys})
                        w.writerow(row)
    except Exception as e:
        print(f"[Stats] Fish CSV error: {e}")

    try:
        _save_stats_png(data, os.path.join(folder, f"{start_str}.png"))
    except Exception as e:
        print(f"[Stats] PNG error: {e}")


def _save_stats_png(data: dict, png_path: str):
    colors = {"A": "#2ecc8a", "B": "#3a9eff", "C": "#f5c518"}
    periods = data["periods"]
    fig, axes = plt.subplots(1, len(periods), figsize=(4 * len(periods), 4), facecolor="#0b0e12")
    for ax, p in zip(np.atleast_1d(axes), periods):
        ax.set_facecolor("#12171f")
        ax.tick_params(colors="#adc0cc", labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#263040")
        stats, pos, cols = [], [], []
        for i, g in enumerate(GROUPS):
            r = p["groups"].get(g)
            if r and r["box"]:
                b = r["box"]
                stats.append({"med": b["median"], "q1": b["q1"], "q3": b["q3"],
                              "whislo": b["whisker_low"], "whishi": b["whisker_high"],
                              "mean": b["mean"], "fliers": [], "label": GROUP_LABEL[g]})
                pos.append(i); cols.append(colors[g])
            else:
                ax.text(i, 0.5, "no data", transform=ax.get_xaxis_transform(),
                        ha="center", color="#3d5060", fontsize=8)
        if stats:
            bp = ax.bxp(stats, positions=pos, widths=0.5, showmeans=True, patch_artist=True,
                        meanprops=dict(marker="o", markerfacecolor="#ff4f4f",
                                       markeredgecolor="#ff4f4f", markersize=4),
                        medianprops=dict(color="white", linewidth=2),
                        whiskerprops=dict(color="#adc0cc"), capprops=dict(color="#adc0cc"))
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor(c)
        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels([GROUP_LABEL[g] for g in GROUPS], color="#adc0cc")
        ax.set_xlim(-0.6, len(GROUPS) - 0.4)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Activity (cm/s)", color="#adc0cc", fontsize=8)
        ax.set_title(f"{p['title']}\n{p['range']}", color="#d8e8f0", fontsize=9)
        ax.grid(axis="y", color="#1e2736")
    plt.tight_layout()
    plt.savefig(png_path, dpi=100, facecolor="#0b0e12")
    plt.close(fig)

# ─────────────────────────────────────────────────────────────
# CLOUDFLARE TUNNEL
# ─────────────────────────────────────────────────────────────

def start_cloudflare():
    if not os.path.exists(CLOUDFLARED_EXE):
        print(f"[Cloudflare] WARNING: not found at {CLOUDFLARED_EXE}")
        return
    print("[Cloudflare] Starting tunnel...")

    def _run():
        cmd = [CLOUDFLARED_EXE, "tunnel",
               "--config", r"C:\cloudflared\config.yml",
               "--protocol", "http2",
               "run", "FishLab"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        _all_processes.append(p)
        for line in p.stdout:
            line = line.strip()
            if "Connection established" in line:
                print("\n" + "=" * 58)
                print("  🌍 PERMANENT REMOTE ACCESS URL:")
                print("  https://cameras.nothospan.com")
                print("=" * 58 + "\n")
            elif "ERR" in line and "context canceled" not in line:
                print(f"[Cloudflare] {line}")

    threading.Thread(target=_run, daemon=True).start()

# ─────────────────────────────────────────────────────────────
# LIGHT CYCLE
# ─────────────────────────────────────────────────────────────

def get_camera_number(ip):
    return int(ip.split(".")[-1])

def get_cycle_hours(ip):
    n = get_camera_number(ip)
    if 101 <= n <= 120: return 6
    if 121 <= n <= 140: return 12
    return 18

def should_record(ip, now=None):
    try:
        now = now or datetime.datetime.now()
        if now < EXPERIMENT_START:
            return True
        elapsed   = (now - EXPERIMENT_START).total_seconds()
        block_idx = int(elapsed // (get_cycle_hours(ip) * 3600))
        return (block_idx % 2) == 0
    except:
        return True

def get_group(ip):
    n = get_camera_number(ip)
    if 101 <= n <= 120: return "A"
    if 121 <= n <= 140: return "B"
    return "C"

def get_active_cameras(now=None):
    now = now or datetime.datetime.now()
    return [ip for ip in CAMERA_IPS if should_record(ip, now)]

# ─────────────────────────────────────────────────────────────
# RECORDING
# ─────────────────────────────────────────────────────────────

def write_batch_report(report_path, date_str, start_str, end_str, results):
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Date: {date_str}\nTime range: {start_str}-{end_str}\n\n")
        f.write(f"{'Camera IP':<20}{'Black frames':<25}{'Good frames':<15}{'Total':<15}\n")
        f.write("-" * 75 + "\n")
        for item in sorted(results, key=lambda x: x["ip"]):
            f.write(f"{item['ip']:<20}{item['black_frames']:<25}"
                    f"{item['good_frames']:<15}{item['total_frames']:<15}\n")

def send_to_google_sheet(results, batch_start):
    time_label   = batch_start.strftime("%H:%M")
    cameras_data = {item["ip"].split(".")[-1]: item["black_frames"] for item in results}
    try:
        r = requests.post(GOOGLE_SCRIPT_URL,
                          json={"time": time_label, "cameras": cameras_data},
                          timeout=10)
        print(f"[Sheets] Updated: {r.text[:80]}")
    except Exception as e:
        print(f"[Sheets] Failed: {e}")

def record_video(ip, batch_start, barrier):
    """
    Capture frames from one camera for one 10-min batch.
    Videos are NOT saved to disk — only the live dashboard snapshot,
    YOLO tracking, and tracking .txt files are produced.
    This keeps disk usage to tracking files only (~few KB per batch per camera).
    """
    capture_url = f"http://{ip}:81/capture"

    if not should_record(ip, batch_start):
        with snapshot_lock:
            snapshot_store[ip] = DARK_FRAME
        with annotated_lock:
            annotated_store[ip] = DARK_FRAME
        with status_lock:
            camera_status[ip] = "dark"
        barrier.wait()
        return {"ip": ip, "good_frames": 0, "black_frames": 0,
                "total_frames": TOTAL_FRAMES, "status": "skipped"}

    session    = requests.Session()
    frames_ok  = 0
    frames_bad = 0

    def _handle_bad_frame(ts, fidx):
        """Update status and log a black_frame=yes tracking row for any missing/bad frame."""
        nonlocal frames_bad
        frames_bad += 1
        with snapshot_lock:
            snapshot_store[ip] = ERROR_FRAME
        with status_lock:
            camera_status[ip] = "error"
        write_black_tracking_row(ip, ts, fidx)

    print(f"{ip} ready, waiting for all cameras...")
    barrier.wait()
    rec_start = time.monotonic()

    try:
        for idx in range(TOTAL_FRAMES):
            target_time = rec_start + idx * FRAME_INTERVAL
            wait = target_time - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            frame_ts = datetime.datetime.now()
            try:
                resp = session.get(capture_url, timeout=0.3)
                if resp.status_code != 200:
                    _handle_bad_frame(frame_ts, idx)
                    continue
                jpeg_bytes = resp.content
                arr   = np.frombuffer(jpeg_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    _handle_bad_frame(frame_ts, idx)
                    continue
                frame = cv2.resize(frame, (320, 240))
                # No out.write() — video saving is disabled
                frames_ok += 1
                with snapshot_lock:
                    snapshot_store[ip] = jpeg_bytes
                with status_lock:
                    camera_status[ip] = "ok"
                # Submit to YOLO tracker
                tracker_service.submit(ip, frame, frame_ts, batch_frame_idx=idx)
            except requests.exceptions.Timeout:
                _handle_bad_frame(frame_ts, idx)
            except requests.exceptions.ConnectionError:
                _handle_bad_frame(frame_ts, idx)
            except Exception as e:
                print(f"[Rec] {ip} error: {e}")
                _handle_bad_frame(frame_ts, idx)
    finally:
        session.close()

    print(f"[Rec] {ip}: good={frames_ok} bad={frames_bad}")
    return {"ip": ip, "good_frames": frames_ok, "black_frames": frames_bad,
            "total_frames": TOTAL_FRAMES, "status": "recorded"}

def recording_loop():
    while True:
        batch_start    = datetime.datetime.now()
        active_cameras = get_active_cameras(batch_start)
        print(f"\n[Rec] {batch_start.strftime('%H:%M:%S')} — "
              f"{len(active_cameras)}/{len(CAMERA_IPS)} cameras active")
        if active_cameras:
            open_tracking_files(active_cameras, batch_start)
            barrier = Barrier(len(active_cameras))
            with ThreadPoolExecutor(max_workers=len(active_cameras)) as ex:
                futures = [ex.submit(record_video, ip, batch_start, barrier)
                           for ip in active_cameras]
                results = [f.result() for f in futures]
            date_str  = batch_start.strftime("%Y-%m-%d")
            start_str = batch_start.strftime("%H-%M-%S")
            end_str   = (batch_start + datetime.timedelta(seconds=VIDEO_DURATION)).strftime("%H-%M-%S")
            rpt_dir   = os.path.join(REPORTS_ROOT, date_str)
            os.makedirs(rpt_dir, exist_ok=True)
            write_batch_report(
                os.path.join(rpt_dir, f"{start_str}-{end_str}.txt"),
                date_str, start_str, end_str, results)
            send_to_google_sheet(results, batch_start)
            # Let YOLO finish the last queued frames before closing the files,
            # otherwise their rows are lost (or leak into the next batch's file)
            tracker_service.wait_idle()
            close_tracking_files()
            # Compute and cache stats in background
            threading.Thread(target=refresh_stats,
                             args=(active_cameras, batch_start),
                             daemon=True).start()
        else:
            time.sleep(VIDEO_DURATION)

# ─────────────────────────────────────────────────────────────
# FLASK — MAIN DASHBOARD (port 5000)
# ─────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FishLab Monitor</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;400;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0b0e12;--panel:#12171f;--panel2:#181e28;
  --border:#1e2736;--border2:#263040;
  --green:#2ecc8a;--blue:#3a9eff;--red:#ff4f4f;--yellow:#f5c518;
  --text:#adc0cc;--dim:#3d5060;--white:#d8e8f0;
  --mono:'Share Tech Mono',monospace;--sans:'Barlow',sans-serif;
}
body{background:var(--bg);color:var(--text);font-family:var(--sans);min-height:100vh;display:flex;flex-direction:column;overflow-x:hidden}
header{display:flex;align-items:center;justify-content:space-between;padding:10px 20px;background:var(--panel);border-bottom:2px solid var(--border2);position:sticky;top:0;z-index:100}
.logo{font-family:var(--mono);font-size:1.05rem;letter-spacing:4px;color:var(--green)}
.logo span{color:var(--blue)}
.hright{display:flex;gap:14px;align-items:center}
.badge{font-family:var(--mono);font-size:.68rem;padding:3px 10px;border-radius:20px;border:1px solid}
.badge.g{border-color:#1a4a36;color:var(--green);background:#061a10}
.badge.y{border-color:#4a3a10;color:var(--yellow);background:#1a1206}
.sbtn{font-family:var(--mono);font-size:.65rem;padding:3px 10px;border-radius:3px;background:#06182a;border:1px solid #1a3a5a;color:var(--blue);cursor:pointer;text-decoration:none}
.sbtn:hover{background:#0a2040}
#clock{font-family:var(--mono);font-size:.78rem;color:var(--dim)}
main{flex:1;padding:12px 14px;display:flex;flex-direction:column;gap:10px}
.gp{background:var(--panel);border:1px solid var(--border2);border-radius:5px;overflow:hidden}
.gh{display:flex;align-items:center;justify-content:space-between;padding:7px 14px;background:var(--panel2);border-bottom:1px solid var(--border);border-left:3px solid var(--green)}
.gh.B{border-left-color:var(--blue)}.gh.C{border-left-color:var(--yellow)}
.gtitle{font-family:var(--mono);font-size:.76rem;letter-spacing:2px;color:var(--white);font-weight:600}
.gmeta{font-family:var(--mono);font-size:.65rem;color:var(--dim)}
.cgrid{display:grid;grid-template-columns:repeat(10,1fr);gap:3px;padding:6px}
.ct{border-radius:3px;overflow:hidden;border:1px solid var(--border);background:#080b0e;cursor:pointer;position:relative;transition:border-color .15s,transform .12s}
.ct:hover{border-color:var(--green);transform:scale(1.06);z-index:10}
.ct.ok{border-color:#0d2e1e}.ct.dark{border-color:#151030;opacity:.5}
.ct.error{border-color:#2e0d0d}.ct.starting{border-color:#1a1a2e;opacity:.6}
.ct img{width:100%;aspect-ratio:4/3;display:block;object-fit:cover;background:#000}
.clabel{font-family:var(--mono);font-size:.55rem;padding:2px 4px;background:#060a0d;display:flex;justify-content:space-between;align-items:center}
.clabel .ip{color:var(--dim)}
.st{font-size:.52rem;padding:1px 4px;border-radius:2px}
.st.ok{color:var(--green)}.st.dark{color:#7060b0}.st.error{color:var(--red)}.st.starting{color:var(--blue)}
footer{display:flex;gap:20px;padding:6px 20px;background:var(--panel);border-top:1px solid var(--border);font-family:var(--mono);font-size:.68rem;color:var(--dim)}
footer b{color:var(--blue)}
#modal{display:none;position:fixed;inset:0;background:#000000ee;z-index:500;flex-direction:column;align-items:center;justify-content:center;gap:8px}
#modal.open{display:flex}
#modal img{width:min(88vw,960px);aspect-ratio:4/3;object-fit:cover;border:1px solid var(--green);border-radius:4px;background:#000}
#mtitle{font-family:var(--mono);color:var(--green);font-size:.9rem}
#mpos{font-family:var(--mono);color:var(--blue);font-size:.75rem}
#mclose{position:absolute;top:16px;right:22px;font-size:2rem;color:var(--dim);cursor:pointer;line-height:1}
#mclose:hover{color:var(--red)}
</style>
</head>
<body>
<header>
  <div class="logo">FISH<span>LAB</span> // LIVE TRACKER</div>
  <div class="hright">
    <div class="badge g" id="b-ok">LIVE: 0</div>
    <div class="badge y" id="b-dark">DARK: 0</div>
    <a class="sbtn" href="/stats" target="_blank">📊 STATS</a>
    <div id="clock"></div>
  </div>
</header>
<main>
  {% for gname, gips in groups.items() %}
  <div class="gp">
    <div class="gh {{ gname }}">
      <span class="gtitle">GROUP {{ gname }} &nbsp;·&nbsp; {{ cycle_map[gname] }}h CYCLE &nbsp;·&nbsp; CAM {{ gips[0].split('.')[-1] }}–{{ gips[-1].split('.')[-1] }}</span>
      <span class="gmeta">{{ gips|length }} cameras</span>
    </div>
    <div class="cgrid">
      {% for ip in gips %}
      {% set key = ip.replace('.','_') %}
      {% set num = ip.split('.')[-1] %}
      <div class="ct starting" id="t-{{key}}" onclick="openModal('{{ip}}')">
        <img id="img-{{key}}" src="/snap/{{ip}}" alt="{{ip}}" loading="lazy">
        <div class="clabel">
          <span class="ip">.{{num}}</span>
          <span class="st starting" id="s-{{key}}">···</span>
        </div>
      </div>
      {% endfor %}
    </div>
  </div>
  {% endfor %}
</main>
<footer>
  <span>LIVE <b id="f-ok">0</b></span>
  <span>DARK <b id="f-dark">0</b></span>
  <span>TOTAL <b>{{ total_all }}</b></span>
</footer>
<div id="modal">
  <div id="mclose" onclick="closeModal()">×</div>
  <div id="mtitle">--</div>
  <div id="mpos">--</div>
  <img id="mimg" src="" alt="fullscreen">
</div>
<script>
const cameras = {{ camera_ips|tojson }};
const totalAll = {{ total_all }};
let activeModal = null, detections = {};

function updateClock(){ document.getElementById('clock').textContent = new Date().toLocaleTimeString(); }
setInterval(updateClock, 200); updateClock();

function refreshSnapshots(){
  const t = Date.now();
  cameras.forEach(ip=>{
    const key = ip.replace(/\./g,'_');
    const img = document.getElementById('img-'+key);
    if(img && ip !== activeModal) img.src = '/snap/'+ip+'?t='+t;
  });
  if(activeModal) document.getElementById('mimg').src = '/snap/'+activeModal+'?t='+t;
}
setInterval(refreshSnapshots, 500);

function updateStatus(){
  fetch('/status').then(r=>r.json()).then(data=>{
    let ok=0;
    cameras.forEach(ip=>{
      const key=ip.replace(/\./g,'_');
      const st=data[ip]||'starting';
      const tile=document.getElementById('t-'+key);
      const stEl=document.getElementById('s-'+key);
      if(!tile||!stEl) return;
      tile.className='ct '+st;
      stEl.className='st '+st;
      stEl.textContent=st==='ok'?'LIVE':st==='dark'?'DARK':st==='error'?'ERR':'···';
      if(st==='ok') ok++;
    });
    document.getElementById('f-ok').textContent=ok;
    document.getElementById('f-dark').textContent=totalAll-ok;
    document.getElementById('b-ok').textContent='LIVE: '+ok;
    document.getElementById('b-dark').textContent='DARK: '+(totalAll-ok);
  });
}
setInterval(updateStatus, 5000); updateStatus();

function updateDetections(){
  fetch('/detections').then(r=>r.json()).then(data=>{
    detections=data;
    if(activeModal && data[activeModal]){
      const d=data[activeModal];
      if(d) document.getElementById('mpos').textContent=`x: ${d.x.toFixed(3)}  y: ${d.y.toFixed(3)}  conf: ${(d.conf*100).toFixed(0)}%`;
      else document.getElementById('mpos').textContent='no detection';
    }
  });
}
setInterval(updateDetections, 2000); updateDetections();

function openModal(ip){
  activeModal=ip;
  document.getElementById('mtitle').textContent=ip;
  document.getElementById('mimg').src='/snap/'+ip+'?t='+Date.now();
  const d=detections[ip];
  if(d) document.getElementById('mpos').textContent=`x: ${d.x.toFixed(3)}  y: ${d.y.toFixed(3)}  conf: ${(d.conf*100).toFixed(0)}%`;
  else document.getElementById('mpos').textContent='no detection';
  document.getElementById('modal').classList.add('open');
}
function closeModal(){ activeModal=null; document.getElementById('modal').classList.remove('open'); }
document.addEventListener('keydown',e=>{ if(e.key==='Escape') closeModal(); });
</script>
</body>
</html>
"""

# ─────────────────────────────────────────────────────────────
# FLASK — STATS DASHBOARD (/stats served on same port 5000)
# ─────────────────────────────────────────────────────────────

STATS_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FishLab // Activity Stats</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;400;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0b0e12;--panel:#12171f;--panel2:#181e28;
  --border:#1e2736;--border2:#263040;
  --green:#2ecc8a;--blue:#3a9eff;--red:#ff4f4f;--yellow:#f5c518;
  --text:#adc0cc;--dim:#3d5060;--white:#d8e8f0;
  --mono:'Share Tech Mono',monospace;--sans:'Barlow',sans-serif;
}
body{background:var(--bg);color:var(--text);font-family:var(--sans);min-height:100vh;display:flex;flex-direction:column}
header{display:flex;align-items:center;justify-content:space-between;padding:10px 20px;background:var(--panel);border-bottom:2px solid var(--border2);position:sticky;top:0;z-index:100}
.logo{font-family:var(--mono);font-size:1.05rem;letter-spacing:4px;color:var(--green)}
.logo span{color:var(--blue)}
.hright{display:flex;gap:14px;align-items:center}
.livebtn{font-family:var(--mono);font-size:.65rem;padding:3px 10px;border-radius:3px;background:#061a10;border:1px solid #1a4a36;color:var(--green);text-decoration:none}
.livebtn:hover{background:#0a2820}
#updated,#clock{font-family:var(--mono);font-size:.7rem;color:var(--dim)}
.tabs{display:flex;padding:0 20px;background:var(--panel);border-bottom:1px solid var(--border)}
.tab{font-family:var(--mono);font-size:.78rem;letter-spacing:2px;padding:9px 18px;color:var(--dim);border-bottom:2px solid transparent;cursor:pointer;user-select:none}
.tab:hover{color:var(--text)}
.tab.on{color:var(--green);border-bottom-color:var(--green)}
main{flex:1;padding:14px}
main.groups{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px;align-content:start}
main.fish{display:flex;flex-direction:column;gap:16px}
.card{background:var(--panel);border:1px solid var(--border2);border-radius:5px;overflow:hidden;min-width:0}
.ch{display:flex;justify-content:space-between;align-items:baseline;padding:8px 14px;background:var(--panel2);border-bottom:1px solid var(--border)}
.ctitle{font-family:var(--mono);font-size:.85rem;letter-spacing:3px;color:var(--white)}
.crange{font-family:var(--mono);font-size:.62rem;color:var(--dim)}
.plot{padding:6px 8px 0;overflow-x:auto}
.plot svg{width:100%;height:auto;display:block}
.qbar{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid var(--border)}
.q{display:flex;flex-direction:column;align-items:center;gap:1px;padding:6px 2px;border-right:1px solid var(--border);font-family:var(--mono)}
.q:last-child{border-right:none}
.qg{font-size:.7rem;color:var(--white);margin-bottom:2px}
.qv{font-size:.62rem}
.qv.det{color:var(--green)}.qv.det.warn{color:var(--yellow)}.qv.det.bad{color:var(--red)}
.qv.mov{color:var(--blue)}
.qn{font-size:.55rem;color:var(--dim)}
/* FISH tab: one row per period, 3 group plots per row */
.frow{background:#0e1218;border:1px solid var(--border);border-radius:6px;padding:10px}
.frh{display:flex;justify-content:space-between;align-items:baseline;padding:0 4px 8px}
.frh .ctitle{font-size:.95rem}
.fgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
@media (max-width:1100px){.fgrid{grid-template-columns:1fr}}
.fnote{font-family:var(--mono);font-size:.58rem;color:var(--dim);padding:4px 10px 8px;text-align:center}
.empty{padding:40px 10px;font-family:var(--mono);font-size:.75rem;color:var(--dim);text-align:center}
.legend{grid-column:1/-1;font-family:var(--mono);font-size:.62rem;color:var(--dim);display:flex;gap:18px;flex-wrap:wrap;padding:2px 4px}
.legend i{display:inline-block;width:10px;height:10px;margin-right:5px;vertical-align:-1px}
.nodata{grid-column:1/-1;padding:30px;font-family:var(--mono);font-size:.8rem;color:var(--dim);text-align:center}
</style>
</head>
<body>
<header>
  <div class="logo">FISH<span>LAB</span> // ACTIVITY STATS</div>
  <div class="hright">
    <a class="livebtn" href="/">📷 LIVE</a>
    <div id="updated">updated –</div>
    <div id="clock"></div>
  </div>
</header>
<div class="tabs">
  <div class="tab" data-view="groups">GROUPS</div>
  <div class="tab" data-view="fish">FISH</div>
</div>
<main id="main" class="groups"><div class="nodata">Loading…</div></main>
<script>
const GROUPS = ['A','B','C'];
const COLORS = {A:'#2ecc8a', B:'#3a9eff', C:'#f5c518'};
let LABELS = {A:'6/6', B:'12/12', C:'18/18'};
let DATA = null;
let VIEW = location.hash === '#fish' ? 'fish' : 'groups';

setInterval(()=>{document.getElementById('clock').textContent=new Date().toLocaleTimeString();},1000);

function niceStep(raw){
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f<=1?1:f<=2?2:f<=2.5?2.5:f<=5?5:10) * p;
}
function fmt(v){ return v>=10?v.toFixed(1):v>=1?v.toFixed(2):v.toFixed(3); }

// Highest value a set of results needs on the y axis
function yNeeded(results){
  let ymax = 0;
  results.forEach(r=>{ if(r&&r.box) ymax=Math.max(ymax, r.box.whisker_high, r.box.mean); });
  return ymax;
}

/* Generic box-plot drawer.
   items: [{label, color, r, name}]  (r = result from the server, or null)
   opt:   {slot, minW, ymax, labelSize} */
function boxPlotSVG(items, opt){
  opt = opt || {};
  const n = Math.max(items.length, 1), slot = opt.slot || 120;
  const m = {l:56, r:14, t:14, b:36};
  const W = Math.max(opt.minW || 420, m.l + m.r + n*slot), H = 270;
  const pw = W-m.l-m.r, ph = H-m.t-m.b;
  let ymax = opt.ymax || yNeeded(items.map(it=>it.r));
  if(!(ymax>0)) ymax = 1;
  const step = niceStep(ymax/5), top = Math.ceil(ymax/step)*step;
  const y = v => m.t + ph*(1 - Math.min(v,top)/top);
  const narrow = pw/n < 70;
  let s = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" font-family="Share Tech Mono,monospace" style="min-width:${Math.round(W*0.55)}px">`;
  for(let v=0; v<=top+1e-9; v+=step){
    s += `<line x1="${m.l}" x2="${W-m.r}" y1="${y(v)}" y2="${y(v)}" stroke="#1e2736"/>`;
    s += `<text x="${m.l-6}" y="${y(v)+3}" fill="#adc0cc" font-size="10" text-anchor="end">${fmt(v)}</text>`;
  }
  s += `<line x1="${m.l}" x2="${m.l}" y1="${m.t}" y2="${m.t+ph}" stroke="#263040"/>`;
  s += `<line x1="${m.l}" x2="${W-m.r}" y1="${m.t+ph}" y2="${m.t+ph}" stroke="#263040"/>`;
  s += `<text transform="translate(14,${m.t+ph/2}) rotate(-90)" fill="#adc0cc" font-size="11" text-anchor="middle">Activity (cm/s)</text>`;
  items.forEach((it,i)=>{
    const cx = m.l + pw*(i+0.5)/n, bw = Math.min(pw/n*0.55, 70), r = it.r, c = it.color;
    s += `<text x="${cx}" y="${H-12}" fill="${c}" font-size="${opt.labelSize||12}" text-anchor="middle">${it.label}</text>`;
    if(!r || !r.box){
      const msg = r ? 'too few moves' : 'no data';
      s += narrow
        ? `<g><title>${it.name}: ${msg}</title><text x="${cx}" y="${m.t+ph-6}" fill="#3d5060" font-size="9" text-anchor="middle">–</text></g>`
        : `<text x="${cx}" y="${m.t+ph/2}" fill="#3d5060" font-size="10" text-anchor="middle">${msg}</text>`;
      return;
    }
    const b = r.box, dash = b.reliable ? '' : 'stroke-dasharray="4 3"';
    const tip = `${it.name}\nn moving = ${b.n}${b.reliable?'':'  ⚠ low sample'}\n`+
      `max ${fmt(b.max)}\nQ3 ${fmt(b.q3)}\nmedian ${fmt(b.median)}\nmean ${fmt(b.mean)}\nQ1 ${fmt(b.q1)}\nmin ${fmt(b.min)}  cm/s\n`+
      `% detected ${r.pct_detected}\n% moving ${r.pct_moving}\n% black frames ${r.pct_black}`;
    s += `<g><title>${tip}</title>`;
    s += `<rect x="${cx-pw/n/2}" y="${m.t}" width="${pw/n}" height="${ph}" fill="transparent"/>`;
    s += `<line x1="${cx}" x2="${cx}" y1="${y(b.whisker_high)}" y2="${y(b.q3)}" stroke="#adc0cc"/>`;
    s += `<line x1="${cx}" x2="${cx}" y1="${y(b.q1)}" y2="${y(b.whisker_low)}" stroke="#adc0cc"/>`;
    s += `<line x1="${cx-bw/4}" x2="${cx+bw/4}" y1="${y(b.whisker_high)}" y2="${y(b.whisker_high)}" stroke="#adc0cc"/>`;
    s += `<line x1="${cx-bw/4}" x2="${cx+bw/4}" y1="${y(b.whisker_low)}" y2="${y(b.whisker_low)}" stroke="#adc0cc"/>`;
    s += `<rect x="${cx-bw/2}" y="${y(b.q3)}" width="${bw}" height="${Math.max(1,y(b.q1)-y(b.q3))}" fill="${c}" fill-opacity="0.35" stroke="${c}" stroke-width="1.5" ${dash}/>`;
    s += `<line x1="${cx-bw/2}" x2="${cx+bw/2}" y1="${y(b.median)}" y2="${y(b.median)}" stroke="#ffffff" stroke-width="2.5"/>`;
    s += `<circle cx="${cx}" cy="${y(b.mean)}" r="3.5" fill="#ff4f4f"/>`;
    s += `</g>`;
  });
  return s + `</svg>`;
}

/* ── GROUPS tab ───────────────────────────────────────── */
function qbar(period){
  return GROUPS.map(g=>{
    const r = period.groups[g];
    if(!r) return `<div class="q"><span class="qg">${LABELS[g]}</span><span class="qn">no data</span></div>`;
    const d = r.pct_detected, cls = d>=70?'det':d>=40?'det warn':'det bad';
    return `<div class="q"><span class="qg">${LABELS[g]}</span>
      <span class="qv ${cls}">${d.toFixed(0)}% det</span>
      <span class="qv mov">${r.pct_moving.toFixed(0)}% moving</span>
      <span class="qn">n=${r.n_moving} · ${r.n_cameras} cam</span></div>`;
  }).join('');
}

function renderGroups(main){
  main.className = 'groups';
  main.innerHTML = DATA.periods.map(p=>{
    const items = GROUPS.map(g=>{
      const r = p.groups[g];
      return {label:LABELS[g], color:COLORS[g], r:r,
              name:`${LABELS[g]}  (${r?r.n_cameras:0} cam)`};
    });
    return `<div class="card">
      <div class="ch"><span class="ctitle">${p.title}</span><span class="crange">${p.range}</span></div>
      <div class="plot">${boxPlotSVG(items)}</div>
      <div class="qbar">${qbar(p)}</div>
    </div>`;
  }).join('') +
  `<div class="legend">
    <span><i style="background:#fff;height:3px;vertical-align:3px"></i>median</span>
    <span><i style="background:#ff4f4f;border-radius:50%"></i>mean</span>
    <span>box = Q1–Q3 · whiskers = 1.5×IQR</span>
    <span>dashed box = fewer than 30 moves</span>
    <span>activity = swimming speed while moving</span>
  </div>`;
}

/* ── FISH tab ─────────────────────────────────────────── */
function fishCard(p, g, ymax, minW){
  const ips = (DATA.fish_groups||{})[g] || [];
  const head = `<div class="ch"><span class="ctitle" style="color:${COLORS[g]}">GROUP ${LABELS[g]}</span>
                <span class="crange">${ips.length} fish</span></div>`;
  if(!ips.length) return `<div class="card">${head}<div class="empty">no fish in this group</div></div>`;
  const fish = p.fish || {};
  const items = ips.map(ip=>{
    const num = ip.split('.').pop();
    return {label:num, color:COLORS[g], r:fish[ip], name:`Fish .${num}  (${LABELS[g]})`};
  });
  const withData = items.filter(it=>it.r && it.r.box).length;
  return `<div class="card">${head}
    <div class="plot">${boxPlotSVG(items, {slot:46, minW:minW, ymax:ymax, labelSize:10})}</div>
    <div class="fnote">${withData}/${ips.length} fish with a box · hover a box for details</div>
  </div>`;
}

function renderFish(main){
  main.className = 'fish';
  main.innerHTML = DATA.periods.map(p=>{
    // same y-scale for the 3 groups in a row, so they can be compared by eye
    const ymax = yNeeded(Object.values(p.fish || {}));
    // same drawing width for the 3 cards → same text size whatever the fish count
    const maxN = Math.max(1, ...GROUPS.map(g=>((DATA.fish_groups||{})[g]||[]).length));
    const minW = Math.max(420, 70 + maxN*46);
    return `<section class="frow">
      <div class="frh"><span class="ctitle">${p.title}</span><span class="crange">${p.range}</span></div>
      <div class="fgrid">${GROUPS.map(g=>fishCard(p, g, ymax, minW)).join('')}</div>
    </section>`;
  }).join('') +
  `<div class="legend">
    <span>each box = one fish (camera number below)</span>
    <span><i style="background:#fff;height:3px;vertical-align:3px"></i>median</span>
    <span><i style="background:#ff4f4f;border-radius:50%"></i>mean</span>
    <span>dashed box = fewer than 30 moves</span>
    <span>– = no data / too few moves</span>
    <span>same y-scale within a row</span>
  </div>`;
}

/* ── tabs + loading ───────────────────────────────────── */
function render(){
  document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('on', t.dataset.view===VIEW));
  const main = document.getElementById('main');
  if(!DATA) return;
  if(DATA.group_labels) LABELS = DATA.group_labels;
  document.getElementById('updated').textContent = DATA.updated ? 'updated '+DATA.updated.slice(11,16) : 'updated –';
  if(!DATA.periods || !DATA.periods.length){
    main.className = 'groups';
    main.innerHTML = '<div class="nodata">No stats yet — data appears after the first 10-min batch completes.</div>';
    return;
  }
  if(VIEW === 'fish') renderFish(main); else renderGroups(main);
}

document.querySelectorAll('.tab').forEach(t=>t.addEventListener('click',()=>{
  VIEW = t.dataset.view;
  history.replaceState(null, '', VIEW==='fish' ? '#fish' : '#groups');
  render();
}));

function load(){ fetch('/stats_data').then(r=>r.json()).then(d=>{ DATA=d; render(); }).catch(()=>{}); }
render(); load(); setInterval(load, 60000);
</script>
</body>
</html>
"""

@app.route('/')
def index():
    now    = datetime.datetime.now()
    active = get_active_cameras(now)
    groups = {"A": [], "B": [], "C": []}
    for ip in active:
        groups[get_group(ip)].append(ip)
    groups = {k: v for k, v in groups.items() if v}
    cycle_map = {"A": 6, "B": 12, "C": 18}
    return render_template_string(HTML,
        groups=groups, camera_ips=active,
        total=len(active), total_all=len(CAMERA_IPS),
        cycle_map=cycle_map)

@app.route('/snap/<ip>')
def snapshot(ip):
    with annotated_lock:
        data = annotated_store.get(ip, ERROR_FRAME)
    return Response(data, mimetype='image/jpeg', headers={'Cache-Control': 'no-cache'})

@app.route('/detections')
def detections():
    with detection_lock:
        result = {}
        for ip, det in detection_store.items():
            if det is not None:
                result[ip] = {"x": round(det.x, 4), "y": round(det.y, 4),
                               "conf": round(det.conf, 3), "state": det.state}
            else:
                result[ip] = None
    return jsonify(result)

@app.route('/status')
def status():
    with status_lock:
        return jsonify(dict(camera_status))

@app.route('/stats')
def stats_page():
    return Response(STATS_HTML, mimetype='text/html')

@app.route('/stats_data')
def stats_data():
    """JSON endpoint for the stats dashboard (per-group box plots)."""
    with _stats_cache_lock:
        return jsonify(dict(_stats_cache))

@app.route('/videos')
def videos():
    result = []
    for root, dirs, files in os.walk(ROOT_FOLDER):
        for f in sorted(files, reverse=True):
            if f.endswith('.avi'):
                result.append({"name": f, "path": os.path.join(root, f)})
                if len(result) >= 200:
                    break
    return jsonify(result)

@app.route('/download')
def download():
    # Only allow files inside ROOT_FOLDER (the site is public via Cloudflare)
    path = freq.args.get('path', '')
    root = os.path.normcase(os.path.realpath(ROOT_FOLDER))
    full = os.path.normcase(os.path.realpath(path)) if path else ""
    if not full or not full.startswith(root + os.sep) or not os.path.isfile(full):
        abort(404)
    return send_file(full, as_attachment=True)

# ─────────────────────────────────────────────────────────────
# STARTUP STATS BOOTSTRAP
# ─────────────────────────────────────────────────────────────

def bootstrap_stats_on_startup():
    """Fill the stats cache from tracking files already on disk, so /stats
    shows data right away (the first run may take a minute for a full month)."""
    print("[Stats] Bootstrapping from existing tracking files…")
    try:
        _update_stats_cache(save_files=False)
        print("[Stats] Bootstrap complete")
    except Exception as e:
        print(f"[Stats] Bootstrap error: {e}")

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Fix routing: force camera traffic through WiFi interface
    try:
        subprocess.run(["route", "add", "192.168.20.0", "mask", "255.255.255.0", "192.168.20.100"],
                       capture_output=True)
    except Exception:
        pass

    print("=" * 60)
    print("  FishLab — YOLO Tracking + Quality Stats")
    print("=" * 60)
    print(f"  Cameras  : {len(CAMERA_IPS)}")
    print(f"  Model    : {YOLO_MODEL_PATH}")
    print(f"  Workers  : {WORKERS}")
    print(f"  Tracking : {TRACKING_FOLDER}")
    print(f"  Stats    : {STATS_FOLDER}")
    print()
    print("  Mode: NO VIDEO SAVING — tracking .txt files only")
    print("  - Live dashboard snapshots updated per frame")
    print("  - YOLO tracking: x,y positions saved to .txt files")
    print("  - Speed stats: box plots on /stats dashboard")
    print("  - Disk usage: tracking files only (a few KB per batch)")
    print("=" * 60)

    tracker_service.start()
    start_cloudflare()

    t_rec = threading.Thread(target=recording_loop, daemon=True)
    t_rec.start()
    print("[Recorder] Background recording started")

    # Immediately populate stats from any tracking files already on disk,
    # so /stats shows data the moment the server opens.
    t_boot = threading.Thread(target=bootstrap_stats_on_startup, daemon=True)
    t_boot.start()

    print(f"\n  Dashboard  : http://localhost:{DASHBOARD_PORT}")
    print(f"  Stats      : http://localhost:{DASHBOARD_PORT}/stats")
    print(f"  Remote     : https://cameras.nothospan.com")
    print(f"  Remote stats: https://cameras.nothospan.com/stats")
    print("=" * 60)

    from waitress import serve
    serve(app, host='0.0.0.0', port=DASHBOARD_PORT, threads=16)
