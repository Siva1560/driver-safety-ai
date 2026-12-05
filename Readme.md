# DriverSafetyAI — Driver Drowsiness Monitor

A webcam-based driver drowsiness monitor. A PyQt5 desktop app (`app.py`)
watches your face in real time, and a separate Streamlit page
(`dashboard.py`) shows historical stats from a local SQLite database.

## What it actually does

**Live detection (`app.py` + `detect.py`)**
- Uses **MediaPipe FaceLandmarker** on alternating frames (runs detection
  every other frame and reuses the previous result, to save CPU).
- **Eye closure (EAR)** — eyes closed for ≥20 consecutive frames triggers
  a drowsiness alert.
- **Yawning (MAR)** — mouth-open ratio over threshold for ≥15 frames
  triggers an alert.
- **Head nod** — nose-tip position tracked against a slowly adapting
  baseline; a sustained drop for ≥10 frames counts as nodding off.
- On alert: plays `sounds/alarm.wav` (via `alert.py`/pygame), speaks a
  warning out loud (`pyttsx3`), shows a red banner over the video, saves a
  JPG snapshot to `reports/snapshots/`, records the annotated session to
  an MP4 in `reports/`, logs the event to `data/logs.db`, and optionally
  pushes the snapshot to Telegram (`telegram_notify.py`).
- A 45-minute break timer nags you with a voice reminder and Telegram
  message if it elapses.
- Simple driver-ID tagging via `--driver-id` on the command line, stored
  alongside each event/session in the DB.

**Analytics dashboard (`dashboard.py`, Streamlit)**
- Reads `data/logs.db` and shows KPI cards, a safety score, and
  event/session history with Plotly charts. Purely a viewer — it doesn't
  run any detection itself.

## Project structure

```
dr/
├── app.py                 # PyQt5 desktop app — main entry point
├── detect.py              # EAR / MAR / head-nod detection (MediaPipe)
├── alert.py               # Audio alarm playback (pygame)
├── telegram_notify.py      # Telegram photo/text alert sender
├── database.py             # SQLite schema + read/write helpers
├── dashboard.py             # Streamlit analytics viewer
├── ui_overlay.py
├── config.json             # EAR/MAR thresholds, Telegram bot config
├── requirements.txt
├── run.txt                 # Local run notes (Windows paths, for reference)
├── models/face_landmarker.task
├── sounds/alarm.wav
├── data/logs.db            # SQLite DB (created on first run)
└── reports/                # Saved session videos + alert snapshots
```

## Setup

```bash
pip install -r requirements.txt
```

Requires a working webcam. `models/face_landmarker.task` is already
included in this repo.

## Running

```bash
python app.py                       # default camera, default driver
python app.py --driver-id D001      # tag events with a driver ID
python app.py --source path/to.mp4  # run against a video file instead of a webcam
python app.py --no-save             # skip writing the annotated session video

streamlit run dashboard.py          # view historical analytics
```

## Configuration (`config.json`)

```json
{
  "ear_threshold": 0.21,
  "mar_threshold": 0.7,
  "telegram": {
    "enabled": true,
    "bot_token": "",
    "chat_id": "...",
    "cooldown_sec": 15
  }
}
```
Telegram alerts stay silently disabled unless both `bot_token` and
`chat_id` are filled in.

## Known gaps / things to fix

- `run.txt` still has hardcoded local Windows paths from development —
  useful as a personal note, not meant to be a setup guide for others.
- No automated test suite.
- Single-face assumption (`num_faces=1`) — won't handle multiple people
  in frame.
- Thresholds (EAR/MAR/nod) are fixed constants, not calibrated per-user —
  they'll work differently depending on lighting, camera angle, and face
  shape.