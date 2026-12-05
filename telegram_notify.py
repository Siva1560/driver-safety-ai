"""
telegram_notify.py - Sends drowsiness/head-nod alert snapshots to Telegram.

Reads bot_token and chat_id from .env file.
Runs each send in a background thread so it never blocks the video loop.
"""

import os
import time
import threading

from dotenv import load_dotenv

load_dotenv()

try:
    import requests
    _REQUESTS_OK = True
except ImportError:
    _REQUESTS_OK = False
    print("[telegram] requests not found – Install with: pip install requests")


class TelegramNotifier:
    def __init__(self):
        self.enabled = _REQUESTS_OK
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.cooldown_sec = 15
        self._last_sent = 0

        if not self.bot_token or not self.chat_id:
            print("[telegram] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in .env")
            self.enabled = False

    # ─────────────────────────────────────────────────────────────
    def send_alert(self, snapshot_path: str, event_type: str, timestamp_str: str):
        """Send photo/message in background thread."""
        if not self.enabled:
            return

        now = time.time()
        if now - self._last_sent < self.cooldown_sec:
            return

        self._last_sent = now

        threading.Thread(
            target=self._send,
            args=(snapshot_path, event_type, timestamp_str),
            daemon=True,
        ).start()

    # ─────────────────────────────────────────────────────────────
    def _send(self, snapshot_path: str, event_type: str, timestamp_str: str):
        label = {
            "drowsiness_alert": "⚠ Drowsiness detected",
            "head_nod_alert": "⚠ Head nodding detected",
            "break_reminder": "☕ Break reminder",
        }.get(event_type, "⚠ Alert")

        caption = f"{label} — {timestamp_str}"

        try:
            if snapshot_path and os.path.exists(snapshot_path):
                url = f"https://api.telegram.org/bot{self.bot_token}/sendPhoto"

                with open(snapshot_path, "rb") as photo:
                    response = requests.post(
                        url,
                        data={
                            "chat_id": self.chat_id,
                            "caption": caption,
                        },
                        files={
                            "photo": photo,
                        },
                        timeout=10,
                    )
            else:
                url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"

                response = requests.post(
                    url,
                    data={
                        "chat_id": self.chat_id,
                        "text": caption,
                    },
                    timeout=10,
                )

            if not response.ok:
                print(f"[telegram] Error {response.status_code}: {response.text}")

        except Exception as e:
            print(f"[telegram] Send error: {e}")