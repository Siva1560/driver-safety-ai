"""
detect_mediapipe.py - Core drowsiness detection module (MediaPipe Face Mesh version)
"""

import os
import time
import math

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

EAR_THRESHOLD       = 0.21
MAR_THRESHOLD       = 0.60

EYE_CLOSED_FRAMES_LIMIT = 20
YAWN_FRAMES_LIMIT       = 15

# Head-nod: how far (as a fraction of face height) the nose tip must drop
# below its rolling baseline before we call it a "head down" frame, and how
# many consecutive such frames make it a sustained nod (vs. just glancing
# down briefly).
NOD_DROP_THRESHOLD = 0.09
NOD_FRAMES_LIMIT    = 10
# How quickly the baseline "normal head position" adapts when the head is
# NOT currently nodded down. Small value = slow drift, so a real nod (a
# fast, large deviation) still gets caught before the baseline chases it.
NOD_BASELINE_SMOOTHING = 0.05

CONFIDENCE_THRESHOLD = 0.50

DEFAULT_MODEL_PATH = os.path.join("models", "face_landmarker.task")

LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

MOUTH_TOP    = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT   = 61
MOUTH_RIGHT  = 291

NOSE_TIP = 1


def _euclidean(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _eye_aspect_ratio(landmarks, eye_idx, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_idx]
    p1, p2, p3, p4, p5, p6 = pts
    vertical1  = _euclidean(p2, p6)
    vertical2  = _euclidean(p3, p5)
    horizontal = _euclidean(p1, p4)
    if horizontal == 0:
        return 0.3
    return (vertical1 + vertical2) / (2.0 * horizontal)


def _mouth_aspect_ratio(landmarks, w, h):
    top    = landmarks[MOUTH_TOP]
    bottom = landmarks[MOUTH_BOTTOM]
    left   = landmarks[MOUTH_LEFT]
    right  = landmarks[MOUTH_RIGHT]
    vertical   = _euclidean((top.x * w, top.y * h), (bottom.x * w, bottom.y * h))
    horizontal = _euclidean((left.x * w, left.y * h), (right.x * w, right.y * h))
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


class DrowsinessDetector:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"FaceLandmarker model not found at '{model_path}'.\n"
                "Download it from:\n"
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/1/face_landmarker.task\n"
                f"and save it to: {model_path}"
            )

        base_options = BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=CONFIDENCE_THRESHOLD,
            min_face_presence_confidence=CONFIDENCE_THRESHOLD,
            min_tracking_confidence=CONFIDENCE_THRESHOLD,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

        self.eye_closed_count   = 0
        self.yawn_count         = 0
        self.nod_count          = 0
        self._nose_baseline     = None  # rolling "head level" nose position
        self._baseline_samples  = []    # frames collected during calibration
        self._BASELINE_CALIB_FRAMES = 15  # avg over ~1s at 15fps before locking baseline

        self.alert_triggered = False
        self.last_alert_time = 0

        # Frame-skip: run MediaPipe only every 2nd frame to halve CPU load.
        # On skipped frames we reuse the cached result (landmarks/metrics
        # stay valid since faces don't move significantly in one frame at
        # 15 FPS), but still reapply the frame-counter logic so alert
        # thresholds keep accumulating correctly.
        self._skip_counter   = 0
        self._cached_result  = None   # last full MediaPipe output dict

    def process_frame(self, frame: np.ndarray) -> dict:
        h, w = frame.shape[:2]

        self._skip_counter += 1
        run_mediapipe = (self._skip_counter % 2 == 1)  # odd frames only

        if run_mediapipe:
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            mp_result = self.landmarker.detect(mp_image)

            face_detected = bool(mp_result.face_landmarks)
            eye_status    = "unknown"
            yawn_detected = False
            nod_detected  = False
            ear_avg = mar = None
            face_bbox_out = None

            if face_detected:
                landmarks = mp_result.face_landmarks[0]

                # ── EAR (eyes) ────────────────────────────────────────────────
                left_ear  = _eye_aspect_ratio(landmarks, LEFT_EYE,  w, h)
                right_ear = _eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                ear_avg   = (left_ear + right_ear) / 2.0
                eye_status = "closed" if ear_avg < EAR_THRESHOLD else "open"

                # ── MAR (yawn) ────────────────────────────────────────────────
                mar           = _mouth_aspect_ratio(landmarks, w, h)
                yawn_detected = mar > MAR_THRESHOLD

                # ── Face bounding box (needed for nod calc below too) ──────────
                xs = [lm.x * w for lm in landmarks]
                ys = [lm.y * h for lm in landmarks]
                face_top    = min(ys)
                face_height = max(ys) - min(ys)
                face_bbox_out = (
                    int(min(xs)), int(face_top),
                    int(max(xs) - min(xs)), int(face_height)
                )

                # ── Head nod (pitch) ─────────────────────────────────────────
                # Track the nose tip's vertical position as a fraction of face
                # height. A driver's head nodding forward/down makes the nose
                # tip drop sharply relative to its normal resting position.
                nose_pt   = landmarks[NOSE_TIP]
                nose_y_px = nose_pt.y * h
                nose_ratio = ((nose_y_px - face_top) / face_height
                              if face_height > 0 else 0.0)

                if self._nose_baseline is None:
                    # Calibration phase: collect a handful of frames and
                    # average them instead of trusting frame 1 alone (frame 1
                    # could catch you mid-glance-down and lock in a bad
                    # baseline that then causes false nod alerts for a while).
                    self._baseline_samples.append(nose_ratio)
                    if len(self._baseline_samples) >= self._BASELINE_CALIB_FRAMES:
                        self._nose_baseline = (
                            sum(self._baseline_samples) / len(self._baseline_samples)
                        )
                        self._baseline_samples = []
                    nod_deviation = 0.0
                    nod_detected  = False
                else:
                    nod_deviation = nose_ratio - self._nose_baseline
                    nod_detected  = nod_deviation > NOD_DROP_THRESHOLD

                    if not nod_detected:
                        # Head is roughly level - slowly let the baseline track
                        # natural posture drift (leaning back, seat adjustment...).
                        self._nose_baseline += (
                            (nose_ratio - self._nose_baseline) * NOD_BASELINE_SMOOTHING
                        )

                # ── Landmark dots ─────────────────────────────────────────────
                eye_color = (0, 255, 0) if eye_status == "open" else (0, 0, 255)
                for idx in LEFT_EYE + RIGHT_EYE:
                    pt = landmarks[idx]
                    cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 2, eye_color, -1)

                mouth_color = (0, 165, 255) if yawn_detected else (200, 200, 200)
                for idx in [MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT]:
                    pt = landmarks[idx]
                    cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 2, mouth_color, -1)

                nose_color = (0, 0, 255) if nod_detected else (0, 255, 255)
                cv2.circle(frame, (int(nose_pt.x * w), int(nose_y_px)), 3, nose_color, -1)

            # Cache the raw detection values for use on skipped frames
            self._cached_result = dict(
                face_detected = face_detected,
                eye_status    = eye_status,
                yawn_detected = yawn_detected,
                nod_detected  = nod_detected,
                ear_avg       = ear_avg,
                mar           = mar,
                face_bbox_out = face_bbox_out,
            )

        else:
            # Skipped frame: reuse cached detection values
            if self._cached_result is None:
                # Very first frame was supposed to run but somehow we're here;
                # return a safe empty result.
                return {
                    "frame": frame, "face_detected": False,
                    "eye_status": "unknown", "yawn_detected": False,
                    "nod_detected": False,
                    "drowsiness_alert": False,
                    "alert": False, "eye_closed_frames": 0,
                    "yawn_frames": 0, "nod_frames": 0,
                    "eye_alert": False, "yawn_alert": False, "nod_alert": False,
                    "ear": None, "mar": None, "face_bbox": None,
                }
            c             = self._cached_result
            face_detected = c["face_detected"]
            eye_status    = c["eye_status"]
            yawn_detected = c["yawn_detected"]
            nod_detected  = c["nod_detected"]
            ear_avg       = c["ear_avg"]
            mar           = c["mar"]
            face_bbox_out = c["face_bbox_out"]

            # Redraw dots on the new frame using cached values
            # (face hasn't moved significantly in one frame at 15 FPS)
            if face_bbox_out is not None and self._cached_result.get("landmarks_pts"):
                for pt, color in self._cached_result["landmarks_pts"]:
                    cv2.circle(frame, pt, 2, color, -1)

        # ── Frame counter logic (runs every frame, not just on MediaPipe frames)
        if eye_status == "closed":
            self.eye_closed_count += 1
        else:
            self.eye_closed_count = 0

        if yawn_detected:
            self.yawn_count += 1
        else:
            self.yawn_count = max(0, self.yawn_count - 1)

        if nod_detected:
            self.nod_count += 1
        else:
            self.nod_count = max(0, self.nod_count - 1)

        eye_alert = self.eye_closed_count >= EYE_CLOSED_FRAMES_LIMIT
        yawn_alert = self.yawn_count       >= YAWN_FRAMES_LIMIT
        nod_alert  = self.nod_count        >= NOD_FRAMES_LIMIT

        drowsiness_alert = eye_alert or yawn_alert or nod_alert

        # ── Alert text only ───────────────────────────────────────────────────
        if drowsiness_alert:
            alert_text = "HEAD NOD ALERT" if (nod_alert and not (eye_alert or yawn_alert)) else "DROWSINESS ALERT"
            cv2.putText(frame, alert_text,
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 0, 255), 3)

        return {
            "frame":             frame,
            "face_detected":     face_detected,
            "eye_status":        eye_status,
            "yawn_detected":     yawn_detected,
            "nod_detected":      nod_detected,
            "drowsiness_alert":  drowsiness_alert,
            "alert":             drowsiness_alert,
            "eye_alert":         eye_alert,
            "yawn_alert":        yawn_alert,
            "nod_alert":         nod_alert,
            "eye_closed_frames": self.eye_closed_count,
            "yawn_frames":       self.yawn_count,
            "nod_frames":        self.nod_count,
            "ear":               ear_avg,
            "mar":               mar,
            "face_bbox":         face_bbox_out,
        }

    def reset(self):
        self.eye_closed_count   = 0
        self.yawn_count         = 0
        self.nod_count          = 0
        self._nose_baseline     = None
        self._baseline_samples  = []
        self.alert_triggered    = False
        self._skip_counter      = 0
        self._cached_result     = None