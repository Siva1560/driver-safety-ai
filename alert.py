"""
alert.py - Audio and visual alert manager.
Plays alarm.wav when drowsiness is detected; debounces repeated triggers.
"""

import os
import time
import threading

try:
    import pygame
    _PYGAME_OK = True
except ImportError:
    _PYGAME_OK = False
    print("[alert] pygame not found – audio alerts disabled. "
          "Install with: pip install pygame")

ALERT_COOLDOWN_SEC = 5   # minimum seconds between repeated alerts
ALARM_FILE         = os.path.join("sounds", "alarm.wav")


class AlertManager:
    def __init__(self, sound_path: str = ALARM_FILE):
        self.sound_path       = sound_path
        self._last_alert_time = 0
        self._playing         = False

        if _PYGAME_OK:
            pygame.mixer.init()
            if os.path.exists(sound_path):
                self._sound = pygame.mixer.Sound(sound_path)
            else:
                self._sound = None
                print(f"[alert] Sound file not found: {sound_path}")
        else:
            self._sound = None

    # ── Public API ───────────────────────────────────────────────────────────
    def trigger(self):
        """Fire an alert if the cooldown period has elapsed.
        Returns True if the alert actually fired (cooldown elapsed),
        False if it was suppressed by the cooldown."""
        now = time.time()
        if now - self._last_alert_time < ALERT_COOLDOWN_SEC:
            return False
        self._last_alert_time = now
        threading.Thread(target=self._play, daemon=True).start()
        return True

    def stop(self):
        if _PYGAME_OK and self._playing:
            pygame.mixer.stop()
            self._playing = False

    # ── Internal ─────────────────────────────────────────────────────────────
    def _play(self):
        if self._sound is None:
            print("[ALERT] ⚠  DROWSINESS DETECTED – no audio (missing file/pygame)")
            return
        self._playing = True
        self._sound.play()
        time.sleep(self._sound.get_length())
        self._playing = False
