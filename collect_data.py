from pathlib import Path
from urllib.request import urlretrieve
import argparse
import csv
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np


CLASSES = [
    "Pataka",
    "Mushti",
    "Shikhara",
    "Suchi",
    "Mrigashirsha",
    "Alapadma",
]

DEFAULT_CSV_PATH = Path("data") / "mudra_landmarks.csv"
HAND_MODEL_PATH = Path("checkpoints") / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
RECORD_INTERVAL_SEC = 0.15

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def build_header() -> list[str]:
    header = ["person_id", "session_id", "label", "handedness"]
    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    return header


def ensure_hand_model(path: Path = HAND_MODEL_PATH) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading HandLandmarker model to {path}...")
    urlretrieve(HAND_MODEL_URL, path)
    return path


def ensure_csv_header(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(build_header())


def load_counts(csv_path: Path) -> dict[str, int]:
    counts = {name: 0 for name in CLASSES}
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return counts
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "")
            if label in counts:
                counts[label] += 1
    return counts


def append_sample(
    csv_path: Path,
    person_id: str,
    session_id: str,
    label: str,
    handedness: str,
    landmarks,
) -> None:
    row: list[str] = [person_id, session_id, label, handedness]
    for lm in landmarks:
        row.extend([f"{lm.x:.6f}", f"{lm.y:.6f}", f"{lm.z:.6f}"])
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def next_session_id(current: str) -> str:
    digits = ""
    for ch in reversed(current):
        if ch.isdigit():
            digits = ch + digits
        else:
            break
    if digits:
        prefix = current[: len(current) - len(digits)]
        return f"{prefix}{int(digits) + 1}"
    return f"{current}_2"


def extract_handedness(result) -> str:
    if result.handedness and len(result.handedness) > 0 and len(result.handedness[0]) > 0:
        category = result.handedness[0][0]
        return getattr(category, "category_name", "Unknown") or "Unknown"
    return "Unknown"


def draw_hand_skeleton(frame: np.ndarray, landmarks) -> None:
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (200, 200, 200), 2, cv2.LINE_AA)
    for idx, pt in enumerate(points):
        color = (0, 255, 255) if idx == 0 else (0, 255, 120)
        cv2.circle(frame, pt, 4, color, -1, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray,
    selected_idx: int,
    counts: dict[str, int],
    person_id: str,
    session_id: str,
    handedness: str,
    recording: bool,
    hand_visible: bool,
    status_msg: str,
) -> None:
    h, w = frame.shape[:2]
    panel_w = 240

    top = frame.copy()
    cv2.rectangle(top, (0, 0), (w, 42), (20, 20, 20), -1)
    cv2.addWeighted(top, 0.72, frame, 0.28, 0, frame)

    total = sum(counts.values())
    rec_text = "REC ON" if recording else "PAUSED"
    rec_color = (60, 60, 255) if recording else (200, 200, 200)
    cv2.putText(
        frame,
        f"Person: {person_id} | Session: {session_id} | Total: {total}",
        (12, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        rec_text,
        (w - 105, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        rec_color,
        2,
        cv2.LINE_AA,
    )

    side = frame.copy()
    cv2.rectangle(side, (0, 42), (panel_w, 42 + len(CLASSES) * 30 + 36), (20, 20, 20), -1)
    cv2.addWeighted(side, 0.72, frame, 0.28, 0, frame)

    for idx, name in enumerate(CLASSES):
        y = 70 + idx * 30
        is_sel = idx == selected_idx
        color = (80, 255, 140) if is_sel else (225, 225, 225)
        prefix = "> " if is_sel else "  "
        cv2.putText(
            frame,
            f"{prefix}{idx + 1}: {name} ({counts[name]})",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2 if is_sel else 1,
            cv2.LINE_AA,
        )

    hand_text = f"Hand: {handedness}" if hand_visible else "Hand: not detected"
    hand_color = (80, 230, 255) if hand_visible else (120, 120, 255)
    cv2.putText(
        frame,
        hand_text,
        (12, 68 + len(CLASSES) * 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        hand_color,
        1,
        cv2.LINE_AA,
    )

    bot = frame.copy()
    cv2.rectangle(bot, (0, h - 52), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(bot, 0.72, frame, 0.28, 0, frame)

    cv2.putText(
        frame,
        "1-6: Class | SPACE: Save 1 | R: Toggle Rec | S: Next Session | Q: Quit",
        (12, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    if status_msg:
        cv2.putText(
            frame,
            status_msg,
            (12, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (120, 255, 180),
            1,
            cv2.LINE_AA,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", type=str, default=None)
    parser.add_argument("--session", type=str, default=None)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV_PATH)
    args = parser.parse_args()

    person_id = args.person
    if not person_id:
        person_id = input("Person ID [Dhanush]: ").strip() or "Dhanush"

    session_id = args.session
    if not session_id:
        session_id = input("Session ID [s1]: ").strip() or "s1"

    csv_path = args.output
    ensure_csv_header(csv_path)
    counts = load_counts(csv_path)
    hand_model_path = ensure_hand_model(HAND_MODEL_PATH)

    base_options = mp_python.BaseOptions(model_asset_path=str(hand_model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}.")

    selected_idx = 0
    recording = False
    last_record_time = 0.0
    start_time = time.monotonic()
    last_timestamp_ms = -1
    status_msg = f"Ready. Selected {CLASSES[selected_idx]}."

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp_ms = int((time.monotonic() - start_time) * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                hand_visible = bool(result.hand_landmarks)
                landmarks = result.hand_landmarks[0] if hand_visible else None
                handedness = extract_handedness(result) if hand_visible else "None"

                if landmarks is not None:
                    draw_hand_skeleton(frame, landmarks)
                    now = time.monotonic()
                    if recording and (now - last_record_time) >= RECORD_INTERVAL_SEC:
                        label = CLASSES[selected_idx]
                        append_sample(csv_path, person_id, session_id, label, handedness, landmarks)
                        counts[label] += 1
                        last_record_time = now
                        status_msg = f"Saved {label} ({counts[label]}) [{handedness}]"

                draw_overlay(
                    frame,
                    selected_idx,
                    counts,
                    person_id,
                    session_id,
                    handedness,
                    recording,
                    hand_visible,
                    status_msg,
                )
                cv2.imshow("Mudra Mirror - Collect Data", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                elif ord("1") <= key <= ord("6"):
                    selected_idx = key - ord("1")
                    status_msg = f"Selected {CLASSES[selected_idx]} ({counts[CLASSES[selected_idx]]} samples)"
                elif key in (ord("r"), ord("R")):
                    recording = not recording
                    last_record_time = 0.0
                    status_msg = "Continuous recording ON" if recording else "Continuous recording OFF"
                elif key in (ord("s"), ord("S")):
                    recording = False
                    session_id = next_session_id(session_id)
                    status_msg = f"Switched to session {session_id}"
                elif key == ord(" "):
                    if landmarks is not None:
                        label = CLASSES[selected_idx]
                        append_sample(csv_path, person_id, session_id, label, handedness, landmarks)
                        counts[label] += 1
                        status_msg = f"Saved {label} ({counts[label]}) [{handedness}]"
                    else:
                        status_msg = "No hand detected - sample not saved"
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nSaved data to: {csv_path}")
    print(f"Total samples: {sum(counts.values())}")
    for name in CLASSES:
        print(f"  {name:<14s}: {counts[name]}")


if __name__ == "__main__":
    main()
