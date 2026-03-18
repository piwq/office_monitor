"""
Camera streaming service for Django.

Runs capture + Haar cascade in a background thread (real-time face detection).
Runs DeepFace recognition in a second background thread (identification).
Exposes annotated JPEG frames for MJPEG streaming via StreamingHttpResponse.
"""

import os
import sys
import time
import threading
import re
import logging
from collections import deque, Counter

# Suppress TF/OpenCV noise
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['QT_LOGGING_RULES'] = '*.debug=false;qt.qpa.fonts=false'

_stderr = sys.stderr
sys.stderr = open(os.devnull, 'w')
import cv2
sys.stderr = _stderr

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Try to find a system font that supports Cyrillic
_FONT_PATHS = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    '/usr/share/fonts/truetype/freefont/FreeSans.ttf',
    '/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf',
]
_pil_font_cache: dict = {}

def _get_pil_font(size: int = 18) -> ImageFont.FreeTypeFont:
    if size in _pil_font_cache:
        return _pil_font_cache[size]
    for path in _FONT_PATHS:
        if os.path.exists(path):
            font = ImageFont.truetype(path, size)
            _pil_font_cache[size] = font
            return font
    font = ImageFont.load_default()
    _pil_font_cache[size] = font
    return font

from django.conf import settings

logger = logging.getLogger(__name__)

FACE_DB_PATH = os.path.join(settings.MEDIA_ROOT, 'employee_photos')
MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "opencv"
DISTANCE_METRIC = "cosine"
RECOGNITION_INTERVAL = 2.0
RESULT_TTL = 6.0

# Temporal smoothing defaults (overridden by RecognitionSettings from DB)
_SMOOTHING_ENABLED = True
_SMOOTHING_WINDOW = 3


def _get_employee_id_from_path(path: str):
    match = re.search(r'emp_(\d+)', path.replace('\\', '/'))
    return int(match.group(1)) if match else None


def _distance_to_confidence(distance: float, threshold: float) -> float:
    if threshold <= 0:
        return 0.0
    return round(max(0.0, min(100.0, (1.0 - distance / threshold) * 100.0)), 1)


def _has_face_db() -> bool:
    if not os.path.isdir(FACE_DB_PATH):
        return False
    for entry in os.listdir(FACE_DB_PATH):
        if entry.startswith('emp_') and os.path.isdir(os.path.join(FACE_DB_PATH, entry)):
            if any(f.lower().endswith(('.jpg', '.jpeg', '.png'))
                   for f in os.listdir(os.path.join(FACE_DB_PATH, entry))):
                return True
    return False


class CameraService:
    """Singleton camera capture + face recognition service."""

    _instance = None
    _creation_lock = threading.Lock()

    def __new__(cls):
        with cls._creation_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._running = False

        # Latest annotated frame (JPEG bytes)
        self._jpeg_lock = threading.Lock()
        self._jpeg_frame = None

        # Latest raw frame for DeepFace
        self._raw_lock = threading.Lock()
        self._raw_frame = None

        # Fast detection results (Haar)
        self._fast_lock = threading.Lock()
        self._fast_faces = []

        # DeepFace identification results
        self._id_lock = threading.Lock()
        self._identified = []

        # Employee name map {id -> "First L."}
        self._name_lock = threading.Lock()
        self._name_map = {}

        self._haar = None

    def start(self, camera_index=0):
        if self._running:
            return
        self._running = True

        # Clear any stale state from previous runs
        with self._fast_lock:
            self._fast_faces = []
        with self._id_lock:
            self._identified = []
        with self._jpeg_lock:
            self._jpeg_frame = None
        self._last_detection = {}

        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self._haar = cv2.CascadeClassifier(cascade_path)

        threading.Thread(target=self._capture_loop, args=(camera_index,),
                         daemon=True, name='camera-capture').start()
        threading.Thread(target=self._recognition_loop,
                         daemon=True, name='camera-recognition').start()
        logger.info("Camera service started (index=%d)", camera_index)

    def stop(self):
        self._running = False
        logger.info("Camera service stopped")

    @property
    def is_running(self):
        return self._running

    def get_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._jpeg_frame

    # ------------------------------------------------------------------
    # Name map (resolved via Django ORM)
    # ------------------------------------------------------------------

    def _refresh_name_map(self):
        try:
            from django.db import close_old_connections
            close_old_connections()
            from tracker.models import Employee
            name_map = {}
            for emp in Employee.all_objects.all():
                short_last = f"{emp.last_name[0]}." if emp.last_name else ""
                name_map[emp.id] = f"{emp.first_name} {short_last}"
            with self._name_lock:
                self._name_map = name_map
        except Exception as e:
            logger.warning("Failed to refresh name map: %s", e)

    # ------------------------------------------------------------------
    # Capture thread
    # ------------------------------------------------------------------

    def _capture_loop(self, camera_index: int):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            logger.error("Cannot open camera index=%d", camera_index)
            self._running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Warm up
        time.sleep(2)
        for _ in range(30):
            cap.read()

        logger.info("Camera capture started")
        frame_count = 0

        while self._running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            frame_count += 1

            # Share raw frame with recognition thread
            with self._raw_lock:
                self._raw_frame = frame.copy()

            # Haar cascade every 3rd frame
            if self._haar is not None and frame_count % 3 == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self._haar.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=3, minSize=(50, 50))
                with self._fast_lock:
                    self._fast_faces = [tuple(f) for f in faces] if len(faces) > 0 else []

            # Read current state
            with self._fast_lock:
                fast_faces = list(self._fast_faces)
            with self._id_lock:
                identified = list(self._identified)

            # Draw and encode
            annotated = self._draw_frame(frame, fast_faces, identified)
            _, jpeg = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])

            with self._jpeg_lock:
                self._jpeg_frame = jpeg.tobytes()

        cap.release()
        logger.info("Camera capture stopped")

    # ------------------------------------------------------------------
    # Recognition thread (DeepFace)
    # ------------------------------------------------------------------

    def _load_smoothing_settings(self):
        """Load temporal smoothing settings from DB."""
        global _SMOOTHING_ENABLED, _SMOOTHING_WINDOW
        try:
            from django.db import close_old_connections
            close_old_connections()
            from tracker.models import RecognitionSettings
            s = RecognitionSettings.load()
            _SMOOTHING_ENABLED = s.temporal_smoothing
            _SMOOTHING_WINDOW = s.smoothing_window
        except Exception:
            pass

    def _recognition_loop(self):
        from deepface import DeepFace

        dist_col = f"{MODEL_NAME}_{DISTANCE_METRIC}"
        col_resolved = False
        last_name_refresh = 0.0
        last_settings_refresh = 0.0

        # Temporal smoothing buffer: deque of per-frame identification lists
        history = deque(maxlen=10)

        logger.info("Recognition thread started (model: %s)", MODEL_NAME)

        while self._running:
            time.sleep(RECOGNITION_INTERVAL)

            # Refresh name map every 60 seconds
            now = time.time()
            if now - last_name_refresh > 60:
                self._refresh_name_map()
                last_name_refresh = now

            # Refresh smoothing settings every 30 seconds
            if now - last_settings_refresh > 30:
                self._load_smoothing_settings()
                last_settings_refresh = now

            with self._raw_lock:
                if self._raw_frame is None:
                    continue
                frame = self._raw_frame.copy()

            # Skip DeepFace if Haar found no faces — avoids false positives on empty frames
            with self._fast_lock:
                haar_count = len(self._fast_faces)
            if haar_count == 0:
                with self._id_lock:
                    self._identified = []
                continue

            if not _has_face_db():
                continue

            # CLAHE: improve contrast for low-light / uneven lighting
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            frame_enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

            try:
                results = DeepFace.find(
                    img_path=frame_enhanced,
                    db_path=FACE_DB_PATH,
                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR_BACKEND,
                    distance_metric=DISTANCE_METRIC,
                    enforce_detection=False,
                    silent=True,
                )

                identified = []
                for df in results:
                    if df.empty:
                        continue

                    col = dist_col
                    if col not in df.columns and not col_resolved:
                        candidates = [c for c in df.columns if 'distance' in c.lower()]
                        if not candidates:
                            candidates = [c for c in df.columns if DISTANCE_METRIC in c.lower()]
                        col = candidates[0] if candidates else df.columns[-1]
                        dist_col = col
                        col_resolved = True
                        logger.info("Using distance column: '%s'", col)

                    try:
                        region = (
                            int(df.iloc[0]['source_x']), int(df.iloc[0]['source_y']),
                            int(df.iloc[0]['source_w']), int(df.iloc[0]['source_h']),
                        )
                    except (KeyError, ValueError):
                        region = None

                    # Reject full-frame regions (DeepFace fallback when no face found)
                    if region:
                        fh, fw = frame.shape[:2]
                        rx, ry, rw, rh = region
                        if rw * rh > fw * fh * 0.7:
                            continue

                    row = df.loc[df[col].idxmin()]
                    distance = float(row[col])
                    threshold = float(row.get('threshold', 0.40))

                    if distance < threshold:
                        emp_id = _get_employee_id_from_path(str(row['identity']))
                        confidence = _distance_to_confidence(distance, threshold)
                        with self._name_lock:
                            name = self._name_map.get(emp_id, f"ID {emp_id}")
                        label = f"{name}  {confidence}%"

                        self._send_detection(emp_id, confidence, frame, region)
                    else:
                        emp_id = None
                        confidence = 0.0
                        label = "Unknown"

                    identified.append({
                        'region': region,
                        'employee_id': emp_id,
                        'label': label,
                        'confidence': confidence,
                        'updated_at': time.time(),
                    })

                # Temporal smoothing: majority vote over last N frames
                if _SMOOTHING_ENABLED and _SMOOTHING_WINDOW > 1:
                    history.append(identified)
                    # Keep only last N frames
                    while len(history) > _SMOOTHING_WINDOW:
                        history.popleft()
                    smoothed = self._smooth_results(history)
                else:
                    history.clear()
                    smoothed = identified

                with self._id_lock:
                    self._identified[:] = smoothed

            except Exception as e:
                logger.error("DeepFace error: %s", e)

    # ------------------------------------------------------------------
    # Temporal smoothing — majority vote
    # ------------------------------------------------------------------

    @staticmethod
    def _smooth_results(history: deque) -> list:
        """Majority vote across recent frames. Returns the latest frame's
        regions but with employee_id/label chosen by most frequent vote."""
        if not history:
            return []
        latest = history[-1]
        if not latest:
            return []

        # Collect all employee_id votes across frames
        all_votes = Counter()
        all_confidences = {}
        all_labels = {}
        for frame_results in history:
            for face in frame_results:
                eid = face.get('employee_id')
                all_votes[eid] += 1
                # Track best confidence per employee
                conf = face.get('confidence', 0)
                if eid not in all_confidences or conf > all_confidences[eid]:
                    all_confidences[eid] = conf
                    all_labels[eid] = face.get('label', 'Unknown')

        # Winner = most voted employee (excluding None unless it dominates)
        winner_id, winner_count = all_votes.most_common(1)[0]
        total_frames = len(history)

        # If a known employee appears in ≥50% of frames, use that identity
        known_votes = [(eid, cnt) for eid, cnt in all_votes.most_common() if eid is not None]
        if known_votes:
            best_id, best_count = known_votes[0]
            if best_count >= total_frames * 0.5:
                winner_id = best_id

        # Apply winner to latest frame's regions
        smoothed = []
        for face in latest:
            entry = dict(face)
            if winner_id is not None:
                entry['employee_id'] = winner_id
                entry['label'] = all_labels.get(winner_id, face.get('label', 'Unknown'))
                entry['confidence'] = all_confidences.get(winner_id, face.get('confidence', 0))
            smoothed.append(entry)
        return smoothed

    # ------------------------------------------------------------------
    # Send detection to DB (direct ORM, no HTTP)
    # ------------------------------------------------------------------

    _last_detection = {}  # emp_id -> timestamp

    def _send_detection(self, employee_id: int, confidence: float, frame=None, region=None):
        now = time.time()
        if now - self._last_detection.get(employee_id, 0) < 10:
            return
        self._last_detection[employee_id] = now

        try:
            from django.db import close_old_connections
            close_old_connections()
            from django.core.files.base import ContentFile
            from tracker.models import Employee, Camera, DetectionLog
            from django.utils import timezone
            from datetime import timedelta, datetime

            employee = Employee.all_objects.get(id=employee_id)
            camera = Camera.objects.filter(is_active=True).first()
            if not camera:
                return

            one_minute_ago = timezone.now() - timedelta(minutes=1)
            if DetectionLog.objects.filter(
                employee=employee, camera=camera, timestamp__gte=one_minute_ago
            ).exists():
                return

            # Crop face region from frame for snapshot
            snapshot_file = None
            if frame is not None:
                try:
                    if region:
                        rx, ry, rw, rh = region
                        pad = 20
                        h, w = frame.shape[:2]
                        x1 = max(0, rx - pad)
                        y1 = max(0, ry - pad)
                        x2 = min(w, rx + rw + pad)
                        y2 = min(h, ry + rh + pad)
                        crop = frame[y1:y2, x1:x2]
                    else:
                        crop = frame

                    _, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                    snapshot_file = ContentFile(buf.tobytes(), name=f'snap_{ts}.jpg')
                except Exception as e:
                    logger.warning("Snapshot encode error: %s", e)

            log = DetectionLog(employee=employee, camera=camera, confidence=confidence)
            if snapshot_file:
                log.snapshot.save(snapshot_file.name, snapshot_file, save=False)
            log.save()
            logger.info("Detection: %s conf=%.1f%%", employee, confidence)
        except Exception as e:
            logger.error("Detection save error: %s", e)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _draw_frame(self, frame, fast_faces, identified):
        now = time.time()
        h, w = frame.shape[:2]

        # Drop stale identified results so they don't persist
        active_identified = [f for f in identified if now - f['updated_at'] <= RESULT_TTL]

        # Regions covered by DeepFace results (don't double-draw)
        id_regions = [f['region'] for f in active_identified if f['region']]

        # Collect text labels to draw: (x, y, text, rgb_color)
        text_labels = []

        # Haar boxes (gray, thin) for faces not yet identified
        for (fx, fy, fw, fh) in fast_faces:
            cx, cy = fx + fw // 2, fy + fh // 2
            covered = any(
                rx <= cx <= rx + rw and ry <= cy <= ry + rh
                for (rx, ry, rw, rh) in id_regions
            )
            if not covered:
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (160, 160, 160), 1)
                text_labels.append((fx + 3, max(fy - 22, 2), "Scanning...", (200, 200, 0)))

        # Identity boxes from DeepFace
        for face in active_identified:
            if face['employee_id']:
                bgr_color = (0, 220, 0)
                rgb_color = (0, 220, 0)
                label = face['label']
            else:
                bgr_color = (220, 60, 60)
                rgb_color = (220, 60, 60)
                label = "Unknown"

            if face['region']:
                rx, ry, rw, rh = face['region']
                cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), bgr_color, 2)
                text_labels.append((rx + 3, max(ry - 22, 2), label, rgb_color))

        # Draw all text with PIL (supports Cyrillic)
        if text_labels:
            font = _get_pil_font(17)
            img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            for (tx, ty, text, rgb_color) in text_labels:
                # Black shadow for readability
                draw.text((tx + 1, ty + 1), text, font=font, fill=(0, 0, 0))
                draw.text((tx, ty), text, font=font, fill=rgb_color)
            frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        return frame

    # ------------------------------------------------------------------
    # MJPEG generator
    # ------------------------------------------------------------------

    def generate_mjpeg(self):
        while self._running:
            frame = self.get_jpeg()
            if frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.033)  # ~30fps


# Module-level singleton
camera_service = CameraService()
