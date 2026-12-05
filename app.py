"""
app.py - DriverSafetyAI desktop dashboard (PyQt5 + pyqtgraph) with Driver Tracking
"""

import sys
import argparse
import time
import os
import threading
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import os


from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyttsx3

from detect import DrowsinessDetector
from database import init_db, log_event, start_session, end_session
from alert import AlertManager
from telegram_notify import TelegramNotifier
from dotenv import load_dotenv

load_dotenv()
# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Real - Time Driver Drowsiness Monitering Using Computer Vision In Python")
parser.add_argument("--source", default="0",
                    help="Camera index (int) or video file path")
parser.add_argument("--model", default="models/face_landmarker.task",
                    help="Path to MediaPipe FaceLandmarker .task model file")
parser.add_argument("--no-save", action="store_true",
                    help="Skip saving annotated output video")
# Advanced Feature: Added driver identity tracking arg
parser.add_argument("--driver-id", default="SYSTEM_DEFAULT",
                    help="The unique ID of the currently authenticated driver profile")
args = parser.parse_args()

SOURCE = int(args.source) if args.source.isdigit() else args.source
ACTIVE_DRIVER_ID = args.driver_id  # Track the driver globally for DB transactions

# ── Theme ─────────────────────────────────────────────────────────────────────
BG_WINDOW          = "#0B0D10"
BG_PANEL           = "#111318"
BG_CARD            = "#181B21"
BG_VIDEO           = "#000000"
TEXT_PRIMARY       = "#E8E6DF"
TEXT_SECONDARY     = "#7A7870"
TEXT_DIM           = "#46443F"
ACCENT_GREEN       = "#3DD68C"
ACCENT_GREEN_DIM   = "#1A5C3C"
ACCENT_GREEN_LIGHT = "#7EEDB8"
ACCENT_RED         = "#F04747"
ACCENT_RED_DIM     = "#5C1E1E"
ACCENT_AMBER       = "#F5A623"
ACCENT_BLUE        = "#4A9EFF"
CARD_RADIUS        = 8
PANEL_WIDTH        = 300


def card_style():
    return (
        "QFrame {"
        "background-color: " + BG_CARD + ";"
        "border-radius: " + str(CARD_RADIUS) + "px;"
        "border: 1px solid rgba(255,255,255,4%);"
        "}"
    )


LABEL_SMALL = "color: " + TEXT_SECONDARY + "; font-size: 11px; letter-spacing: 0.8px;"
LABEL_VALUE = "color: " + TEXT_PRIMARY   + "; font-size: 22px; font-weight: 700; letter-spacing: -0.5px;"
LABEL_SUB   = "color: " + TEXT_DIM       + "; font-size: 10px;"


class VoiceAlert:
    def __init__(self, cooldown_sec: float = 5.0):
        self._cooldown = cooldown_sec
        self._last_spoke = 0

    def speak(self, message="Driver is drowsy! Please stop the vehicle safely!"):
        now = time.time()

        if now - self._last_spoke < self._cooldown:
            return

        self._last_spoke = now

        def _run():
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", 150)
                engine.setProperty("volume", 1.0)
                engine.say(message)
                engine.runAndWait()
                engine.stop()
            except Exception as e:
                print("[voice]", e)

        threading.Thread(target=_run, daemon=True).start()

    def reset(self):
        self._last_spoke = 0


# ── Stat Card ─────────────────────────────────────────────────────────────────
class StatCard(QtWidgets.QFrame):
    """Compact horizontal stat card: icon + label left, value + sub right."""

    def __init__(self, title: str, icon: str = "●", parent=None):
        super().__init__(parent)
        self.setStyleSheet(card_style())
        self.setFixedHeight(72)

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(12)

        left = QtWidgets.QVBoxLayout()
        left.setSpacing(2)
        self.dot_label = QtWidgets.QLabel(icon)
        self.dot_label.setStyleSheet(
            "color: " + ACCENT_GREEN + "; font-size: 10px;")
        title_lbl = QtWidgets.QLabel(title.upper())
        title_lbl.setStyleSheet(LABEL_SMALL)
        left.addWidget(self.dot_label)
        left.addWidget(title_lbl)
        root.addLayout(left)
        root.addStretch()

        right = QtWidgets.QVBoxLayout()
        right.setSpacing(1)
        right.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.value_label = QtWidgets.QLabel("--")
        self.value_label.setStyleSheet(LABEL_VALUE)
        self.value_label.setAlignment(QtCore.Qt.AlignRight)
        self.sub_label = QtWidgets.QLabel("")
        self.sub_label.setStyleSheet(LABEL_SUB)
        self.sub_label.setAlignment(QtCore.Qt.AlignRight)
        right.addWidget(self.value_label)
        right.addWidget(self.sub_label)
        root.addLayout(right)

        self._accent = QtWidgets.QFrame(self)
        self._accent.setFixedWidth(3)
        self._accent.setStyleSheet(
            "background-color: " + ACCENT_GREEN + "; border-radius: 2px;")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._accent.setGeometry(0, 12, 3, self.height() - 24)

    def update_card(self, value_text: str, sub_text: str,
                    alert: bool, neutral: bool = False):
        self.value_label.setText(value_text)
        self.sub_label.setText(sub_text)
        if alert:
            self.dot_label.setStyleSheet(
                "color: " + ACCENT_RED + "; font-size: 10px;")
            self.value_label.setStyleSheet(
                "color: " + ACCENT_RED + "; font-size: 22px; font-weight: 700;")
            self._accent.setStyleSheet(
                "background-color: " + ACCENT_RED + "; border-radius: 2px;")
        elif neutral:
            self.dot_label.setStyleSheet(
                "color: " + TEXT_DIM + "; font-size: 10px;")
            self.value_label.setStyleSheet(
                "color: " + TEXT_SECONDARY + "; font-size: 22px; font-weight: 700;")
            self._accent.setStyleSheet(
                "background-color: " + TEXT_DIM + "; border-radius: 2px;")
        else:
            self.dot_label.setStyleSheet(
                "color: " + ACCENT_GREEN + "; font-size: 10px;")
            self.value_label.setStyleSheet(
                "color: " + ACCENT_GREEN_LIGHT + "; font-size: 22px; font-weight: 700;")
            self._accent.setStyleSheet(
                "background-color: " + ACCENT_GREEN + "; border-radius: 2px;")


# ── Video Widget with overlays ────────────────────────────────────────────────
class VideoWidget(QtWidgets.QWidget):
    """Full-height camera display with absolutely-positioned overlay banners."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            "background-color: " + BG_VIDEO + ";"
            "border-radius: " + str(CARD_RADIUS) + "px;")

        base_layout = QtWidgets.QVBoxLayout(self)
        base_layout.setContentsMargins(0, 0, 0, 0)
        self.video_label = QtWidgets.QLabel()
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: transparent;")
        base_layout.addWidget(self.video_label)

        self.face_warning = QtWidgets.QLabel(
            "⚠   NO FACE DETECTED — ADJUST CAMERA", self)
        self.face_warning.setAlignment(QtCore.Qt.AlignCenter)
        self.face_warning.setStyleSheet(
            "background-color: rgba(245,166,35,93%);"
            "color: white;"
            "font-size: 12px;"
            "font-weight: 700;"
            "letter-spacing: 1px;"
            "padding: 10px;"
        )
        self.face_warning.setVisible(False)
        self.face_warning.raise_()

        self.alert_banner = QtWidgets.QLabel(
            "⚠   DROWSINESS DETECTED — PULL OVER SAFELY", self)
        self.alert_banner.setAlignment(QtCore.Qt.AlignCenter)
        self.alert_banner.setStyleSheet(
            "background-color: rgba(240,71,71,95%);"
            "color: white;"
            "font-size: 14px;"
            "font-weight: 800;"
            "letter-spacing: 2px;"
            "padding: 16px;"
        )
        self.alert_banner.setVisible(False)
        self.alert_banner.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        w = self.width()
        self.face_warning.setGeometry(0, 0, w, 38)
        self.alert_banner.setGeometry(0, self.height() - 52, w, 52)

    def set_frame(self, frame_bgr: np.ndarray):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            self.video_label.width(), self.video_label.height(),
            QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)
        self.face_warning.raise_()
        self.alert_banner.raise_()


# ── Helpers ───────────────────────────────────────────────────────────────────
def _hsep():
    line = QtWidgets.QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet("background-color: rgba(255,255,255,5%); border: none;")
    return line


# ── Main Dashboard ────────────────────────────────────────────────────────────
class DashboardWindow(QtWidgets.QMainWindow):
    def __init__(self, model_path: str, source, save_video: bool):
        super().__init__()
        self.setWindowTitle("Real - Time Driver Drowsiness Monitering Using Computer Vision In Python")
        self.setMinimumSize(1280, 760)
        self.showMaximized()
        self.setStyleSheet("background-color: " + BG_WINDOW + ";")

        self.detector = DrowsinessDetector(model_path=model_path)
        self.cap      = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        # Cap at 15 FPS — directly cuts CPU in proportion to frame rate.
        # The webcam may not honour this exactly, but it limits how fast
        # _tick() is asked to process and display frames.
        self.cap.set(cv2.CAP_PROP_FPS, 15)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # Modified session registration to pass down driver_id configuration
        self.session_id         = start_session(driver_id=ACTIVE_DRIVER_ID)
        self.session_start_time = time.time()
        self.break_interval_sec = 45 * 60   # remind every 45 min of driving
        self.last_break_time    = time.time()
        self.break_reminder_sent = False
        self.alert_count        = 0
        self.blink_count        = 0
        self._prev_eye_status   = "open"
        self.ear_history        = deque(maxlen=300)
        self.alarm_playing      = False
        self._gui_frame         = 0      # for throttling graph / card updates
        self._last_card_vals    = {}     # cache: skip stat-card updates when value unchanged

        self.alert_manager = AlertManager()
        self.telegram_notifier = TelegramNotifier()
        self.voice_alert = VoiceAlert(cooldown_sec=10)

        self.reports_dir   = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "reports")
        self.snapshots_dir = os.path.join(self.reports_dir, "snapshots")
        os.makedirs(self.snapshots_dir, exist_ok=True)

        self.video_writer = None
        if save_video:
            fourcc     = cv2.VideoWriter_fourcc(*"mp4v")
            w          = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 640
            h          = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_path = os.path.join(
                self.reports_dir, f"session_{session_ts}.mp4")
            self.video_writer = cv2.VideoWriter(
                video_path, fourcc, 20.0, (w, h))
            print(f"[video] saving to -> {video_path}")

        self._build_ui()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self._tick)
        self.timer.start(67)   # ≈15 FPS — matches camera cap above

        self.session_timer = QtCore.QTimer()
        self.session_timer.timeout.connect(self._update_session_stats)
        self.session_timer.start(1000)

        self._alert_pulse_state = False
        self.pulse_timer = QtCore.QTimer()
        self.pulse_timer.timeout.connect(self._pulse_alert_banner)
        self.pulse_timer.start(500)

    # ── UI construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top bar ───────────────────────────────────────────────────────────
        topbar = QtWidgets.QWidget()
        topbar.setFixedHeight(52)
        topbar.setStyleSheet(
            "background-color: " + BG_PANEL + ";"
            "border-bottom: 1px solid rgba(255,255,255,5%);"
        )
        tb = QtWidgets.QHBoxLayout(topbar)
        tb.setContentsMargins(20, 0, 20, 0)

        logo = QtWidgets.QLabel(
            "<span style='color:" + TEXT_PRIMARY  + "; font-size:14px;"
            " font-weight:800; letter-spacing:2px;'>DRIVER</span>"
            "<span style='color:" + ACCENT_GREEN  + "; font-size:14px;"
            " font-weight:800; letter-spacing:2px;'>SAFETY</span>"
            "<span style='color:" + TEXT_PRIMARY  + "; font-size:14px;"
            " font-weight:800; letter-spacing:2px;'>AI</span>"
        )
        logo.setStyleSheet("background-color: transparent;")
        tb.addWidget(logo)
        
        # Displaying the active identity context in the application header
        driver_badge = QtWidgets.QLabel(f"ID: {ACTIVE_DRIVER_ID}")
        driver_badge.setStyleSheet(
            "color: " + TEXT_SECONDARY + "; font-size: 11px; font-weight: 600;"
            "margin-left: 20px; background: rgba(255,255,255,4%); padding: 3px 8px; border-radius: 4px;"
        )
        tb.addWidget(driver_badge)
        
        tb.addStretch()

        self.status_pill = QtWidgets.QLabel("● MONITORING")
        self.status_pill.setStyleSheet(
            "color: " + ACCENT_GREEN_LIGHT + ";"
            "background-color: " + ACCENT_GREEN_DIM + ";"
            "padding: 4px 14px; border-radius: 10px;"
            "font-size: 11px; font-weight: 700; letter-spacing: 1px;"
        )
        tb.addWidget(self.status_pill)

        self.clock_label = QtWidgets.QLabel()
        self.clock_label.setStyleSheet(
            "color: " + TEXT_DIM + "; font-size: 12px; margin-left: 16px;")
        tb.addWidget(self.clock_label)
        self._update_clock()
        clock_tick = QtCore.QTimer(self)
        clock_tick.timeout.connect(self._update_clock)
        clock_tick.start(1000)

        root.addWidget(topbar)

        # ── Body: video (left) + right panel ─────────────────────────────────
        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self.video_widget = VideoWidget()
        body.addWidget(self.video_widget, stretch=1)

        # Right panel
        right_panel = QtWidgets.QWidget()
        right_panel.setFixedWidth(PANEL_WIDTH)
        right_panel.setStyleSheet(
            "background-color: " + BG_PANEL + ";"
            "border-left: 1px solid rgba(255,255,255,5%);"
        )
        rp = QtWidgets.QVBoxLayout(right_panel)
        rp.setContentsMargins(14, 16, 14, 16)
        rp.setSpacing(10)

        # ── Stat cards ────────────────────────────────────────────────────────
        sec_lbl = QtWidgets.QLabel("LIVE METRICS")
        sec_lbl.setStyleSheet(
            "color: " + TEXT_DIM + "; font-size: 10px; letter-spacing: 1.5px;")
        rp.addWidget(sec_lbl)

        self.eye_card      = StatCard("Eye State",  "👁")
        self.yawn_card     = StatCard("Yawn",        "👄")
        self.break_card    = StatCard("Next Break",  "☕")
        self.nod_card      = StatCard("Head Nod",    "🙇")
        rp.addWidget(self.eye_card)
        rp.addWidget(self.yawn_card)
        rp.addWidget(self.break_card)
        rp.addWidget(self.nod_card)

        rp.addWidget(_hsep())

        # ── Drowsiness level meter ────────────────────────────────────────────
        meter_lbl = QtWidgets.QLabel("DROWSINESS LEVEL")
        meter_lbl.setStyleSheet(
            "color: " + TEXT_DIM + "; font-size: 10px; letter-spacing: 1.5px;")
        rp.addWidget(meter_lbl)

        self.level_label = QtWidgets.QLabel("● ALERT")
        self.level_label.setStyleSheet(
            "color: " + ACCENT_GREEN + "; font-size: 13px;"
            " font-weight: 800; letter-spacing: 1px;")
        rp.addWidget(self.level_label)

        self.drowsiness_bar = QtWidgets.QProgressBar()
        self.drowsiness_bar.setRange(0, 100)
        self.drowsiness_bar.setValue(0)
        self.drowsiness_bar.setFixedHeight(8)
        self.drowsiness_bar.setTextVisible(False)
        self._set_meter_color(ACCENT_GREEN)
        rp.addWidget(self.drowsiness_bar)

        rp.addWidget(_hsep())

        # ── EAR graph ─────────────────────────────────────────────────────────
        ear_lbl = QtWidgets.QLabel("EAR OVER TIME")
        ear_lbl.setStyleSheet(
            "color: " + TEXT_DIM + "; font-size: 10px; letter-spacing: 1.5px;")
        rp.addWidget(ear_lbl)

        pg.setConfigOption("background", BG_CARD)
        pg.setConfigOption("foreground", TEXT_DIM)
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setFixedHeight(90)
        self.plot_widget.showGrid(x=False, y=False)
        self.plot_widget.getAxis("left").setStyle(showValues=False)
        self.plot_widget.getAxis("bottom").setStyle(showValues=False)
        self.plot_widget.setMouseEnabled(x=False, y=False)
        self.plot_widget.setYRange(0, 0.5)
        self.plot_widget.setStyleSheet(
            "border-radius: " + str(CARD_RADIUS) + "px;")
        self.ear_curve = self.plot_widget.plot(
            pen=pg.mkPen(color=ACCENT_GREEN, width=1.5))
        threshold_line = pg.InfiniteLine(
            pos=0.21, angle=0,
            pen=pg.mkPen(color=ACCENT_RED, width=1,
                         style=QtCore.Qt.DashLine))
        self.plot_widget.addItem(threshold_line)
        rp.addWidget(self.plot_widget)

        rp.addWidget(_hsep())

        # ── Session footer tiles ──────────────────────────────────────────────
        sess_lbl = QtWidgets.QLabel("SESSION")
        sess_lbl.setStyleSheet(
            "color: " + TEXT_DIM + "; font-size: 10px; letter-spacing: 1.5px;")
        rp.addWidget(sess_lbl)

        stats_row = QtWidgets.QHBoxLayout()
        stats_row.setSpacing(6)
        self.alerts_tile   = self._mini_tile("ALERTS")
        self.duration_tile = self._mini_tile("TIME")
        self.blink_tile    = self._mini_tile("BPM")
        stats_row.addWidget(self.alerts_tile)
        stats_row.addWidget(self.duration_tile)
        stats_row.addWidget(self.blink_tile)
        rp.addLayout(stats_row)

        rp.addStretch()

        self.reports_path_label = QtWidgets.QLabel("📁 reports/")
        self.reports_path_label.setStyleSheet(
            "color: " + TEXT_DIM + "; font-size: 9px; padding: 4px 0;")
        rp.addWidget(self.reports_path_label)

        body.addWidget(right_panel)
        root.addLayout(body, stretch=1)

    # ── Mini tile ─────────────────────────────────────────────────────────────
    def _mini_tile(self, label: str) -> QtWidgets.QFrame:
        frame = QtWidgets.QFrame()
        frame.setStyleSheet(card_style())
        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(6, 8, 6, 8)
        layout.setSpacing(2)
        val = QtWidgets.QLabel("0")
        val.setAlignment(QtCore.Qt.AlignCenter)
        val.setStyleSheet(
            "color: " + TEXT_PRIMARY + "; font-size: 15px; font-weight: 700;")
        lbl = QtWidgets.QLabel(label)
        lbl.setAlignment(QtCore.Qt.AlignCenter)
        lbl.setStyleSheet(
            "color: " + TEXT_DIM + "; font-size: 9px; letter-spacing: 1px;")
        layout.addWidget(val)
        layout.addWidget(lbl)
        frame.value_widget = val
        return frame

    def _update_clock(self):
        self.clock_label.setText(datetime.now().strftime("%H:%M:%S"))

    def _set_meter_color(self, color: str):
        self.drowsiness_bar.setStyleSheet(
            "QProgressBar {"
            "background-color: rgba(255,255,255,6%);"
            "border-radius: 4px; border: none;"
            "}"
            "QProgressBar::chunk {"
            "background-color: " + color + ";"
            "border-radius: 4px;"
            "}"
        )

    # ── Main frame loop ───────────────────────────────────────────────────────
    def _tick(self):
        ret, frame = self.cap.read()
        if not ret:
            self.timer.stop()
            return

        self._frame_count = getattr(self, '_frame_count', 0) + 1

        result = self.detector.process_frame(frame)

        annotated = result["frame"]

        self.video_widget.set_frame(annotated)

        if self.video_writer is not None:
            self.video_writer.write(annotated)

        face_detected = result.get("face_detected", True)
        self.video_widget.face_warning.setVisible(not face_detected)

        if (self._prev_eye_status == "closed"
                and result["eye_status"] == "open"
                and result["eye_closed_frames"] < 8):
            self.blink_count += 1
        self._prev_eye_status = result["eye_status"]

        self._gui_frame += 1

        if result["ear"] is not None:
            self.ear_history.append(result["ear"])
            # Update graph only every 5 frames — pyqtgraph redraws are expensive
            if self._gui_frame % 5 == 0:
                self.ear_curve.setData(list(self.ear_history))

        # ── Update stat cards (skip if value hasn't changed) ──────────────────
        eye_alert = result["eye_closed_frames"] >= 20
        ear_val   = result["ear"] or 0.0
        _eye_key  = (result["eye_status"], round(ear_val, 3), eye_alert)
        if self._last_card_vals.get("eye") != _eye_key:
            self._last_card_vals["eye"] = _eye_key
            self.eye_card.update_card(
                value_text=result["eye_status"],
                sub_text=f"EAR {ear_val:.3f}",
                alert=eye_alert,
            )

        yawn_alert = result["yawn_frames"] >= 15
        mar_val    = result["mar"] or 0.0
        _yawn_key  = (result["yawn_detected"], round(mar_val, 3), yawn_alert)
        if self._last_card_vals.get("yawn") != _yawn_key:
            self._last_card_vals["yawn"] = _yawn_key
            self.yawn_card.update_card(
                value_text="yawning" if result["yawn_detected"] else "none",
                sub_text=f"MAR {mar_val:.3f}",
                alert=yawn_alert,
                neutral=not result["yawn_detected"],
            )

        # ── Break reminder (pure timer math — no CPU cost) ────────────────────
        remaining = max(0, int(self.break_interval_sec - (time.time() - self.last_break_time)))
        mins, secs = divmod(remaining, 60)
        break_due  = remaining == 0
        _break_key = (mins, secs, break_due)
        if self._last_card_vals.get("break") != _break_key:
            self._last_card_vals["break"] = _break_key
            self.break_card.update_card(
                value_text="take a break!" if break_due else f"{mins:02d}:{secs:02d}",
                sub_text="45-min interval",
                alert=break_due,
                neutral=not break_due,
            )
        if break_due and not self.break_reminder_sent:
            self.break_reminder_sent = True
            self.voice_alert.speak("You have been driving for a while. Consider taking a short break.")
            self.telegram_notifier.send_alert(
                snapshot_path=None,
                event_type="break_reminder",
                timestamp_str=datetime.now().strftime("%I:%M %p"),
            )
        elif not break_due:
            self.break_reminder_sent = False

        _nod_key = (result["nod_detected"], result["nod_frames"])
        if self._last_card_vals.get("nod") != _nod_key:
            self._last_card_vals["nod"] = _nod_key
            self.nod_card.update_card(
                value_text="nodding" if result["nod_detected"] else "steady",
                sub_text=f"{result['nod_frames']} frames" if result["nod_detected"] else "head level",
                alert=result["nod_alert"],
                neutral=not result["nod_detected"],
            )

        # ── Drowsiness level meter ────────────────────────────────────────────
        eye_score    = min(100, result["eye_closed_frames"] * 4)
        yawn_score   = min(100, result["yawn_frames"] * 5)
        drowsy_score = int(eye_score * 0.6 + yawn_score * 0.4)
        self.drowsiness_bar.setValue(drowsy_score)

        if drowsy_score < 30:
            self.level_label.setText("● ALERT")
            self.level_label.setStyleSheet(
                "color: " + ACCENT_GREEN + "; font-size: 13px;"
                " font-weight: 800; letter-spacing: 1px;")
            self._set_meter_color(ACCENT_GREEN)
        elif drowsy_score < 60:
            self.level_label.setText("⚠  CAUTION")
            self.level_label.setStyleSheet(
                "color: " + ACCENT_AMBER + "; font-size: 13px;"
                " font-weight: 800; letter-spacing: 1px;")
            self._set_meter_color(ACCENT_AMBER)
        else:
            self.level_label.setText("🔴  DANGER")
            self.level_label.setStyleSheet(
                "color: " + ACCENT_RED + "; font-size: 13px;"
                " font-weight: 800; letter-spacing: 1px;")
            self._set_meter_color(ACCENT_RED)

        # ── Alert handling ────────────────────────────────────────────────────
        if result["alert"]:
            # Head-nod-only alert gets its own banner/voice line; eye-closure
            # or yawning (even alongside a nod) keeps the general message.
            nod_only = result["nod_alert"] and not (result["eye_alert"] or result["yawn_alert"])

            if nod_only:
                self.video_widget.alert_banner.setText(
                    "⚠   HEAD NOD DETECTED — WAKE UP!")
                event_type = "head_nod_alert"
            else:
                self.video_widget.alert_banner.setText(
                    "⚠   DROWSINESS DETECTED — PULL OVER SAFELY")
                event_type = "drowsiness_alert"

            self.video_widget.alert_banner.setVisible(True)
            fired = self.alert_manager.trigger()

            if nod_only:
                self.voice_alert.speak("Please stay alert, your head is nodding off!")
            else:
                self.voice_alert.speak()

            if not self.alarm_playing:
                self.alarm_playing = True
                self.alert_count  += 1

            # Save a fresh snapshot on the very first frame of the alert,
            # AND every time the cooldown re-fires during a sustained alert
            # (roughly every 5s), instead of only once per alert episode.
            if fired:
                timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
                snapshot_path = os.path.join(
                    self.snapshots_dir, f"alert_{timestamp}.jpg")
                cv2.imwrite(snapshot_path, annotated)
                print(f"[snapshot] saved -> {snapshot_path}")

                self.telegram_notifier.send_alert(
                    snapshot_path=snapshot_path,
                    event_type=event_type,
                    timestamp_str=datetime.now().strftime("%I:%M %p"),
                )

                log_event(
                    driver_id=ACTIVE_DRIVER_ID,
                    event_type=event_type,
                    eye_status=result["eye_status"],
                    yawn_detected=result["yawn_detected"],
                    eye_frames=result["eye_closed_frames"],
                    yawn_frames=result["yawn_frames"],
                    nod_frames=result["nod_frames"],
                    location=result.get("location", "NH-44 km 142"),
                )
        else:
            self.video_widget.alert_banner.setVisible(False)
            if self.alarm_playing:
                self.alert_manager.stop()
                self.alarm_playing = False
                self.voice_alert.reset()

    def _pulse_alert_banner(self):
        banner = self.video_widget.alert_banner
        if not banner.isVisible():
            return
        self._alert_pulse_state = not self._alert_pulse_state
        opacity = 0.95 if self._alert_pulse_state else 0.60
        effect  = QtWidgets.QGraphicsOpacityEffect(banner)
        effect.setOpacity(opacity)
        banner.setGraphicsEffect(effect)

    def _update_session_stats(self):
        elapsed    = int(time.time() - self.session_start_time)
        mins, secs = divmod(elapsed, 60)
        self.duration_tile.value_widget.setText(f"{mins:02d}:{secs:02d}")
        self.alerts_tile.value_widget.setText(str(self.alert_count))
        bpm = self.blink_count / max(1, elapsed / 60)
        self.blink_tile.value_widget.setText(f"{bpm:.0f}")

    def closeEvent(self, event):
        self.timer.stop()
        self.session_timer.stop()
        self.pulse_timer.stop()
        if self.cap is not None:
            self.cap.release()
        if self.video_writer is not None:
            self.video_writer.release()
        end_session(
            self.session_id,
            total_alerts=self.alert_count,
            duration_sec=time.time() - self.session_start_time,
        )
        event.accept()


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    init_db()
    app    = QtWidgets.QApplication(sys.argv)
    window = DashboardWindow(
        model_path=args.model,
        source=SOURCE,
        save_video=not args.no_save,
    )
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()