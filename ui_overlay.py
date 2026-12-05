import cv2
import numpy as np
import time


class DashboardOverlay:
    def __init__(self):
        self.start_time = time.time()

    def render(self, frame, result):
        h, w = frame.shape[:2]

        panel_w = 280

        panel = np.zeros((h, panel_w, 3), dtype=np.uint8)
        panel[:] = (25, 25, 25)

        eye_status = result.get("eye_status", "Unknown")
        ear = result.get("ear", 0.0)
        mar = result.get("mar", 0.0)
        alert = result.get("alert", False)

        elapsed = int(time.time() - self.start_time)
        mins = elapsed // 60
        secs = elapsed % 60

        color = (0, 255, 0)

        if alert:
            color = (0, 0, 255)

        cv2.putText(
            panel,
            "DriverSafetyAI",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.line(panel, (10, 60), (260, 60), (100, 100, 100), 1)

        cv2.putText(
            panel,
            f"Eye: {eye_status}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        cv2.putText(
            panel,
            f"EAR: {ear:.2f}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            panel,
            f"MAR: {mar:.2f}",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            panel,
            f"Session: {mins:02d}:{secs:02d}",
            (20, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        score = 100

        if alert:
            score = 40

        cv2.putText(
            panel,
            f"Driver Score: {score}",
            (20, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.rectangle(panel, (20, 300), (240, 320), (80, 80, 80), -1)

        fill = int(score * 2.2)

        cv2.rectangle(
            panel,
            (20, 300),
            (20 + fill, 320),
            color,
            -1
        )

        if alert:
            cv2.putText(
                panel,
                "DROWSINESS ALERT!",
                (20, 380),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        output = np.hstack((frame, panel))

        return output