#!/usr/bin/env python3
"""
Gesture Scroll - Control scrolling with hand gestures via webcam.
Uses MediaPipe for hand tracking and PyAutoGUI for scroll simulation.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import numpy as np
from collections import deque
import argparse
import urllib.request
import os
import time

# Model URL and path
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmarker model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")


class GestureScroll:
    def __init__(
        self,
        camera_index: int = 0,
        sensitivity: float = 0.8,
        smoothing: int = 5,
        preview_size: tuple = (200, 150),
        preview_position: str = "bottom-right",
        preferred_hand: str = "right",
    ):
        self.camera_index = camera_index
        self.sensitivity = sensitivity
        self.smoothing = smoothing
        self.preview_size = preview_size
        self.preview_position = preview_position
        self.preferred_hand = preferred_hand.lower()

        download_model()

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(options)

        # Landmark indices
        self.WRIST = 0
        self.MIDDLE_FINGER_MCP = 9

        # Tracking
        self.prev_y = None
        self.y_history = deque(maxlen=smoothing)
        self.tracking = False

        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0

    def select_hand(self, result):
        if not result.hand_landmarks:
            return None, None

        if len(result.hand_landmarks) == 1:
            handedness = result.handedness[0][0].category_name.lower() if result.handedness else "unknown"
            return result.hand_landmarks[0], handedness

        for i, hand_landmarks in enumerate(result.hand_landmarks):
            if result.handedness and i < len(result.handedness):
                handedness = result.handedness[i][0].category_name.lower()
                if handedness == self.preferred_hand:
                    return hand_landmarks, handedness

        handedness = result.handedness[0][0].category_name.lower() if result.handedness else "unknown"
        return result.hand_landmarks[0], handedness

    def get_palm_center(self, landmarks):
        wrist = landmarks[self.WRIST]
        mcp = landmarks[self.MIDDLE_FINGER_MCP]
        return (wrist.x + mcp.x) / 2, (wrist.y + mcp.y) / 2

    def smooth(self, y):
        self.y_history.append(y)
        return np.mean(self.y_history)

    def draw_hand(self, frame, landmarks, dim=False):
        h, w = frame.shape[:2]
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17),
        ]
        line_color = (0, 80, 0) if dim else (0, 200, 0)
        point_color = (0, 100, 0) if dim else (0, 255, 0)
        thickness = 1 if dim else 2

        for s, e in connections:
            x1, y1 = int(landmarks[s].x * w), int(landmarks[s].y * h)
            x2, y2 = int(landmarks[e].x * w), int(landmarks[e].y * h)
            cv2.line(frame, (x1, y1), (x2, y2), line_color, thickness)
        for lm in landmarks:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3 if dim else 4, point_color, -1)

    def process_frame(self, frame):
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.hand_landmarker.detect(mp_image)

        status = "Show hand to scroll"
        hand_info = ""
        h, w = frame.shape[:2]

        # Draw non-preferred hands dimmed
        if result.hand_landmarks and len(result.hand_landmarks) > 1:
            for lm in result.hand_landmarks:
                self.draw_hand(frame, lm, dim=True)

        landmarks, handedness = self.select_hand(result)

        if landmarks is not None:
            self.draw_hand(frame, landmarks, dim=False)
            hand_info = f"[{handedness.upper()}]"

            tx, ty = self.get_palm_center(landmarks)
            smooth_y = self.smooth(ty)

            # Draw tracking point
            px, py = int(tx * w), int(ty * h)
            cv2.circle(frame, (px, py), 12, (0, 255, 255), -1)

            if not self.tracking:
                self.tracking = True
                self.prev_y = smooth_y
                status = "Tracking..."
            else:
                delta = smooth_y - self.prev_y

                if abs(delta) > 0.001:
                    scroll = int(delta * 500 * self.sensitivity)
                    if scroll != 0:
                        pyautogui.scroll(-scroll)
                        status = f"Scroll: {scroll}"
                    else:
                        status = "Moving..."
                else:
                    status = "Hold steady"

                self.prev_y = smooth_y
        else:
            self.tracking = False
            self.prev_y = None
            self.y_history.clear()

        cv2.rectangle(frame, (5, 5), (280, 65), (0, 0, 0), -1)
        cv2.putText(frame, f"{status} {hand_info}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Sens: {self.sensitivity:.1f} | Hand: {self.preferred_hand}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        return frame

    def run(self):
        print("Gesture Scroll", flush=True)
        print(f"Using {self.preferred_hand.upper()} hand (press 'h' to switch)", flush=True)
        print("Move palm UP/DOWN to scroll", flush=True)
        print("Keys: q=quit, +/-=sensitivity, r=reset, h=switch hand", flush=True)
        print(flush=True)

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"Error: Could not open camera {self.camera_index}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        cv2.namedWindow("Gesture Scroll", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Gesture Scroll", *self.preview_size)
        cv2.setWindowProperty("Gesture Scroll", cv2.WND_PROP_TOPMOST, 1)

        sw, sh = pyautogui.size()
        positions = {
            "top-left": (10, 10),
            "top-right": (sw - self.preview_size[0] - 10, 10),
            "bottom-left": (10, sh - self.preview_size[1] - 50),
            "bottom-right": (sw - self.preview_size[0] - 10, sh - self.preview_size[1] - 50),
        }
        cv2.moveWindow("Gesture Scroll", *positions.get(self.preview_position, (10, 10)))

        print("Ready!", flush=True)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = self.process_frame(frame)
            cv2.imshow("Gesture Scroll", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key in [ord('+'), ord('=')]:
                self.sensitivity = min(3.0, self.sensitivity + 0.2)
                print(f"Sensitivity: {self.sensitivity:.1f}")
            elif key in [ord('-'), ord('_')]:
                self.sensitivity = max(0.2, self.sensitivity - 0.2)
                print(f"Sensitivity: {self.sensitivity:.1f}")
            elif key == ord('r'):
                self.tracking = False
                self.prev_y = None
                self.y_history.clear()
            elif key == ord('h'):
                self.preferred_hand = "left" if self.preferred_hand == "right" else "right"
                self.tracking = False
                self.prev_y = None
                self.y_history.clear()
                print(f"Switched to {self.preferred_hand} hand", flush=True)

        cap.release()
        cv2.destroyAllWindows()
        self.hand_landmarker.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", "-c", type=int, default=0)
    parser.add_argument("--sensitivity", "-s", type=float, default=0.8)
    parser.add_argument("--smoothing", type=int, default=5)
    parser.add_argument("--preview-size", type=int, nargs=2, default=[200, 150])
    parser.add_argument("--position", "-p", default="bottom-right",
                        choices=["top-left", "top-right", "bottom-left", "bottom-right"])
    parser.add_argument("--hand", "-H", default="right", choices=["left", "right"])
    args = parser.parse_args()

    GestureScroll(
        camera_index=args.camera,
        sensitivity=args.sensitivity,
        smoothing=args.smoothing,
        preview_size=tuple(args.preview_size),
        preview_position=args.position,
        preferred_hand=args.hand,
    ).run()


if __name__ == "__main__":
    main()
