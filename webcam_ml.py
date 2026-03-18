"""
Office Monitor — Face Recognition via Webcam
=============================================
Architecture: two threads + two-stage detection

Stage 1 — Main thread (every frame, ~30fps):
  Haar cascade: fast face detection → draws boxes in real-time

Stage 2 — Background thread (every RECOGNITION_INTERVAL seconds):
  DeepFace.find(): identifies each detected face → labels the boxes

Supports multiple people in frame simultaneously.
Photo DB: media/employee_photos/emp_<id>/
Django API receives results (employee_id, camera_id, confidence).
"""

import os
import sys
import time
import threading
import re

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import requests

# ============================================================
# Settings
# ============================================================

DJANGO_API_URL       = "http://127.0.0.1:8000/api/detect/"
CAMERA_ID_IN_DB      = 1
WEBCAM_INDEX         = 0

MEDIA_ROOT           = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'media')
FACE_DB_PATH         = os.path.join(MEDIA_ROOT, 'employee_photos')

MODEL_NAME           = "Facenet"
DISTANCE_METRIC      = "cosine"

RECOGNITION_INTERVAL = 2.0   # seconds between DeepFace runs
RESULT_TTL           = 6.0   # seconds before identity label fades
API_SEND_INTERVAL    = 10.0  # min seconds between API calls per person

# ============================================================
# Shared state between threads (thread-safe)
# ============================================================

# Fast detector results (Haar cascade, updated every frame)
_fast_lock  = threading.Lock()
_fast_faces = []   # [(x, y, w, h), ...]

# DeepFace identification results (updated every RECOGNITION_INTERVAL)
_id_lock    = threading.Lock()
_identified = []   # [{'region': (x,y,w,h), 'employee_id': int|None,
                   #   'label': str, 'confidence': float, 'updated_at': float}, ...]

_frame_lock    = threading.Lock()
_latest_frame  = None

# ============================================================
# Helpers
# ============================================================

def get_employee_id_from_path(path: str):
    match = re.search(r'emp_(\d+)', path.replace('\\', '/'))
    return int(match.group(1)) if match else None


def distance_to_confidence(distance: float, threshold: float) -> float:
    if threshold <= 0:
        return 0.0
    return round(max(0.0, min(100.0, (1.0 - distance / threshold) * 100.0)), 1)


def has_face_db() -> bool:
    if not os.path.isdir(FACE_DB_PATH):
        return False
    for entry in os.listdir(FACE_DB_PATH):
        if entry.startswith('emp_') and os.path.isdir(os.path.join(FACE_DB_PATH, entry)):
            if any(f.lower().endswith(('.jpg', '.jpeg', '.png'))
                   for f in os.listdir(os.path.join(FACE_DB_PATH, entry))):
                return True
    return False


def send_to_api(employee_id: int, confidence: float):
    try:
        r = requests.post(DJANGO_API_URL, json={
            'employee_id': employee_id,
            'camera_id': CAMERA_ID_IN_DB,
            'confidence': confidence,
        }, timeout=3)
        print(f"[API] employee_id={employee_id} conf={confidence}% → {r.json().get('status', '?')}")
    except Exception as e:
        print(f"[API] Error: {e}")

# ============================================================
# Background thread — DeepFace identification
# ============================================================

def recognition_worker():
    from deepface import DeepFace

    last_api_send = {}   # employee_id → timestamp
    dist_col = f"{MODEL_NAME}_{DISTANCE_METRIC}"
    col_resolved = False

    print(f"[ML] Recognition thread started (model: {MODEL_NAME})")

    while True:
        time.sleep(RECOGNITION_INTERVAL)

        with _frame_lock:
            if _latest_frame is None:
                continue
            frame = _latest_frame.copy()

        if not has_face_db():
            continue

        try:
            results = DeepFace.find(
                img_path=frame,
                db_path=FACE_DB_PATH,
                model_name=MODEL_NAME,
                distance_metric=DISTANCE_METRIC,
                enforce_detection=False,
                silent=True,
            )

            now = time.time()
            identified = []

            for df in results:
                if df.empty:
                    continue

                # Resolve distance column name (once)
                col = dist_col
                if col not in df.columns and not col_resolved:
                    candidates = [c for c in df.columns if 'distance' in c.lower()]
                    if not candidates:
                        candidates = [c for c in df.columns if DISTANCE_METRIC in c.lower()]
                    col = candidates[0] if candidates else df.columns[-1]
                    dist_col = col
                    col_resolved = True
                    print(f"[ML] Using column: '{col}'")

                # Face region in source frame
                try:
                    region = (
                        int(df.iloc[0]['source_x']), int(df.iloc[0]['source_y']),
                        int(df.iloc[0]['source_w']), int(df.iloc[0]['source_h']),
                    )
                except (KeyError, ValueError):
                    region = None

                row       = df.loc[df[col].idxmin()]
                distance  = float(row[col])
                threshold = float(row.get('threshold', 0.40))

                print(f"[ML] Face: dist={distance:.3f} threshold={threshold:.3f} "
                      f"{'MATCH' if distance < threshold else 'no match'}")

                if distance < threshold:
                    emp_id     = get_employee_id_from_path(str(row['identity']))
                    confidence = distance_to_confidence(distance, threshold)
                    label      = f"ID {emp_id}  {confidence}%"

                    # Send to API (throttled per employee)
                    if now - last_api_send.get(emp_id, 0) >= API_SEND_INTERVAL:
                        threading.Thread(
                            target=send_to_api, args=(emp_id, confidence), daemon=True
                        ).start()
                        last_api_send[emp_id] = now
                else:
                    emp_id     = None
                    confidence = 0.0
                    label      = "Unknown"

                identified.append({
                    'region':      region,
                    'employee_id': emp_id,
                    'label':       label,
                    'confidence':  confidence,
                    'updated_at':  now,
                })

            with _id_lock:
                _identified[:] = identified

        except Exception as e:
            print(f"[ML] DeepFace error: {e}")

# ============================================================
# Drawing
# ============================================================

def draw_frame(frame, fast_faces, identified, now):
    h, w = frame.shape[:2]

    # --- Fast face boxes (Haar cascade, every frame) ---
    # Draw only if no DeepFace result covers this area
    id_regions = [f['region'] for f in identified if f['region']]
    for (fx, fy, fw, fh) in fast_faces:
        cx, cy = fx + fw // 2, fy + fh // 2
        covered = any(
            rx <= cx <= rx + rw and ry <= cy <= ry + rh
            for (rx, ry, rw, rh) in id_regions
        )
        if not covered:
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (160, 160, 160), 1)

    # --- DeepFace identity boxes ---
    for face in identified:
        age   = now - face['updated_at']
        stale = age > RESULT_TTL
        color = (180, 180, 0) if stale else ((0, 220, 0) if face['employee_id'] else (0, 80, 220))
        label = face['label'] if not stale else 'Scanning...'

        if face['region']:
            rx, ry, rw, rh = face['region']
            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, 2)
            # Label above the box
            cv2.putText(frame, label, (rx, max(ry - 8, 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    # --- Bottom status bar ---
    if identified:
        known   = [f for f in identified if f['employee_id'] and now - f['updated_at'] <= RESULT_TTL]
        unknown = [f for f in identified if not f['employee_id'] and now - f['updated_at'] <= RESULT_TTL]
        if known:
            bar_color = (0, 220, 0)
            bar_text  = f"Recognized: {len(known)}"
        elif unknown:
            bar_color = (0, 80, 220)
            bar_text  = f"Unknown faces: {len(unknown)}"
        else:
            bar_color = (180, 180, 0)
            bar_text  = "Scanning..."
    elif fast_faces:
        bar_color = (180, 180, 0)
        bar_text  = "Scanning..."
    else:
        bar_color = (100, 100, 100)
        bar_text  = "No face detected"

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 50), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, bar_text, (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, bar_color, 2, cv2.LINE_AA)

    # Top info line
    info = f"Model: {MODEL_NAME} | Faces: {len(fast_faces)}"
    cv2.putText(frame, info, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)

    return frame

# ============================================================
# main
# ============================================================

def main():
    print("=" * 55)
    print("  Office Monitor — Face Recognition")
    print("=" * 55)
    print(f"  DB     : {FACE_DB_PATH}")
    print(f"  Model  : {MODEL_NAME} / {DISTANCE_METRIC}")
    print(f"  API    : {DJANGO_API_URL}")
    print(f"  Camera : /dev/video{WEBCAM_INDEX}")
    print("  [Q] to quit")
    print("=" * 55)

    if not has_face_db():
        print("\n[!] WARNING: photo DB is empty!")
        print(f"    Add photos via the web interface.")
        print(f"    Expected: {FACE_DB_PATH}/emp_<id>/photo.jpg\n")

    # Load Haar cascade (built into OpenCV, no extra install)
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("[!] Failed to load Haar cascade — fast detection disabled")
        face_cascade = None

    # Start background recognition thread
    threading.Thread(target=recognition_worker, daemon=True).start()

    # Open camera
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print(f"[!] Cannot open camera (index {WEBCAM_INDEX})")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[*] Warming up camera (2 sec)...")
    time.sleep(2)
    for _ in range(30):
        cap.read()

    print("[*] Camera ready. Press Q to quit.\n")

    win_name = 'Office Monitor — Face Recognition'
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 800, 600)

    global _latest_frame
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Camera signal lost.")
            break

        frame_count += 1

        # Share frame with background thread
        with _frame_lock:
            _latest_frame = frame.copy()

        # Stage 1: fast face detection (every 3rd frame to save CPU)
        if face_cascade is not None and frame_count % 3 == 0:
            gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces  = face_cascade.detectMultiScale(gray, scaleFactor=1.1,
                                                   minNeighbors=5, minSize=(60, 60))
            with _fast_lock:
                _fast_faces[:] = [tuple(f) for f in faces] if len(faces) > 0 else []

        # Read current state
        with _fast_lock:
            fast_faces = list(_fast_faces)
        with _id_lock:
            identified = list(_identified)

        # Draw and display
        frame = draw_frame(frame, fast_faces, identified, time.time())
        cv2.imshow(win_name, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[*] Done.")


if __name__ == '__main__':
    main()
