# Driver Safety AI: Driver Drowsiness Monitor

A webcam-based driver drowsiness monitor. A PyQt5 desktop app (`app.py`) watches the driver's face in real time and raises alerts, and a separate Streamlit dashboard (`dashboard.py`) shows historical statistics from a local SQLite database.

## Features

**Live detection (`app.py` + `detect.py`)**
- **MediaPipe FaceLandmarker** runs on alternating frames and reuses the previous result in between, to save CPU.
- **Eye closure (EAR):** eyes closed for 20 or more consecutive frames triggers a drowsiness alert.
- **Yawning (MAR):** mouth-open ratio over the threshold for 15 or more frames triggers an alert.
- **Head nod:** nose-tip position is tracked against a slowly adapting baseline. A sustained drop for 10 or more frames counts as nodding off.
- **On every alert** the app:
  - plays `sounds/alarm.wav` (`alert.py`, pygame)
  - speaks a warning (`pyttsx3`)
  - shows a red banner over the video
  - saves a JPG snapshot to `reports/snapshots/`
  - records the annotated session to an MP4 in `reports/`
  - logs the event to `data/logs.db`
  - optionally sends the snapshot to Telegram (`telegram_notify.py`)
- **Break reminder:** after 45 minutes, a voice reminder (and a Telegram message, if enabled) tells the driver to take a break.
- **Driver tagging:** `--driver-id` stores a driver ID with each event and session.

**Analytics dashboard (`dashboard.py`, Streamlit)**
- Reads `data/logs.db` and shows KPI cards, a safety score, and event and session history with Plotly charts.
- It is only a viewer and does not run detection.

## Project Structure

```
Driver_Safety_AI/
├── app.py               # PyQt5 desktop app (main entry point)
├── detect.py            # EAR / MAR / head-nod detection (MediaPipe)
├── alert.py             # Audio alarm playback (pygame)
├── telegram_notify.py   # Telegram photo/text alert sender
├── database.py          # SQLite schema and read/write helpers
├── dashboard.py         # Streamlit analytics viewer
├── ui_overlay.py        # Video overlay drawing
├── config.json          # Detection thresholds and settings
├── requirements.txt
├── .env.example         # Template for your private .env
├── models/face_landmarker.task
├── sounds/alarm.wav
├── data/                # SQLite DB, created on first run (not committed)
└── reports/             # Session videos and snapshots (not committed)
```

## Setup

1. Install Python 3.10 or newer and make sure a webcam is connected.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Enable Telegram alerts:
   - Copy `.env.example` to `.env`.
   - Fill in your bot token (from @BotFather) and your chat ID.
   - If these are missing, Telegram alerts stay disabled and the rest of the app works normally.

`models/face_landmarker.task` is included in the repository.

## Usage

```bash
python app.py                       # default camera, default driver
python app.py --driver-id D001      # tag events with a driver ID
python app.py --source path/to.mp4  # use a video file instead of a webcam
python app.py --no-save             # don't record the annotated session video

streamlit run dashboard.py          # open the analytics dashboard
```

## Configuration

Detection thresholds (for example `ear_threshold` and `mar_threshold`) live in `config.json`. Secrets such as the Telegram token and chat ID live in `.env`, which is never committed.

## Security Note

Never commit `.env`. It is listed in `.gitignore`. If a token is ever exposed, revoke it with @BotFather (`/revoke`) and create a new one.

## Known Limitations

- Only one face is tracked (`num_faces=1`).
- EAR, MAR and head-nod thresholds are fixed, not calibrated per user. Results vary with lighting, camera angle and face shape.
- There is no automated test suite.
- It is an assistive tool and does not replace rest or safe driving.

## Author

Sivaranjani Eswaran
