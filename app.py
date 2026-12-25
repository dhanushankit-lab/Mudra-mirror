from collections import deque
from pathlib import Path
import argparse
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import torch

from collect_data import (
    HAND_MODEL_PATH,
    draw_hand_skeleton,
    ensure_hand_model,
    extract_handedness,
)
from train import BEST_MODEL_PATH, MudraMLP, preprocess_landmarks


def load_classifier(model_path: Path, device: torch.device) -> tuple[MudraMLP, list[str]]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run train.py first."
        )
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    classes = list(checkpoint["classes"])
    model = MudraMLP(input_dim=int(checkpoint["input_dim"]), num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes


def predict_probs(
    model: MudraMLP,
    landmarks,
    handedness: str,
    device: torch.device,
) -> np.ndarray:
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    features = preprocess_landmarks(coords, handedness)
    tensor = torch.from_numpy(features).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return probs


def smooth_prediction(
    buffer: deque[np.ndarray],
    classes: list[str],
    threshold: float,
) -> tuple[str, float]:
    avg_probs = np.mean(np.stack(list(buffer), axis=0), axis=0)
    best_idx = int(np.argmax(avg_probs))
    confidence = float(avg_probs[best_idx])
    if confidence < threshold:
        return "Unknown", confidence
    return classes[best_idx], confidence


def draw_hud(
    frame: np.ndarray,
    label: str,
    confidence: float,
    hand_visible: bool,
    handedness: str,
    threshold: float,
) -> None:
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 84), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    if not hand_visible:
        title = "Show one hand"
        color = (200, 200, 200)
        sub = f"Threshold: {threshold * 100:.0f}% | Press Q to quit"
    elif label == "Unknown":
        title = f"Unknown ({confidence * 100:.1f}%)"
        color = (80, 190, 255)
        sub = f"Hand: {handedness} | Below {threshold * 100:.0f}% threshold | Press Q to quit"
    else:
        title = f"{label} ({confidence * 100:.1f}%)"
        color = (80, 255, 140)
        sub = f"Hand: {handedness} | Press Q to quit"

    cv2.putText(frame, title, (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.05, color, 2, cv2.LINE_AA)
    cv2.putText(frame, sub, (16, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)

    bar_w = min(280, w - 32)
    bar_x = 16
    bar_y = h - 28
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 12), (45, 45, 45), -1)
    if hand_visible:
        fill = int(bar_w * max(0.0, min(1.0, confidence)))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + 12), color, -1)
    thresh_x = bar_x + int(bar_w * max(0.0, min(1.0, threshold)))
    cv2.line(frame, (thresh_x, bar_y - 3), (thresh_x, bar_y + 15), (255, 255, 255), 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--smooth-window", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_classifier(args.model, device)
    hand_model_path = ensure_hand_model(HAND_MODEL_PATH)

    print(f"Loaded MudraMLP on {device} for classes: {', '.join(classes)}")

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

    prob_buffer: deque[np.ndarray] = deque(maxlen=max(1, args.smooth_window))
    start_time = time.monotonic()
    last_timestamp_ms = -1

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

                if hand_visible:
                    landmarks = result.hand_landmarks[0]
                    handedness = extract_handedness(result)
                    draw_hand_skeleton(frame, landmarks)
                    probs = predict_probs(model, landmarks, handedness, device)
                    prob_buffer.append(probs)
                    label, confidence = smooth_prediction(prob_buffer, classes, args.threshold)
                else:
                    prob_buffer.clear()
                    handedness = "None"
                    label, confidence = "Unknown", 0.0

                draw_hud(frame, label, confidence, hand_visible, handedness, args.threshold)
                cv2.imshow("Mudra Mirror", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
