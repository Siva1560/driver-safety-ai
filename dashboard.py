"""
dashboard.py - DriverSafetyAI Intelligence Center
Run with:   streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import os

st.set_page_config(page_title="Real - Time Driver Drowsiness Monitering Using Computer Vision In Python", page_icon="🛡️", layout="wide")

# ── 0. GLOBAL STYLE / ANIMATION LAYER ─────────────────────────────────────────
# Pure CSS (no external libraries besides a Google Font) so this stays
# lightweight and doesn't affect the actual detection logic - purely
# presentational. Everything below the CSS block is unchanged application logic.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500&display=swap');

:root{
  --bg:            #0b0f1a;
  --bg-soft:       #10192b;
  --surface:       #121b2e;
  --surface-2:     #16223a;
  --border:        #1f2c47;
  --text:          #f1f5f9;
  --text-dim:      #8a96ab;
  --accent:        #38bdf8;
  --accent-2:      #818cf8;
  --good:          #22c55e;
  --warn:          #f59e0b;
  --bad:           #ef4444;
}

/* ---------- animations ---------- */
@keyframes fadeInUp { from{opacity:0;transform:translateY(14px);} to{opacity:1;transform:translateY(0);} }
@keyframes pulseDot { 0%{box-shadow:0 0 0 0 rgba(34,197,94,.55);} 70%{box-shadow:0 0 0 8px rgba(34,197,94,0);} 100%{box-shadow:0 0 0 0 rgba(34,197,94,0);} }
@keyframes barFill  { from{width:0%;} }
@keyframes glow      { 0%,100%{opacity:.55;} 50%{opacity:1;} }

.fade-in   { animation:fadeInUp .55s ease both; }
.fade-in-1 { animation:fadeInUp .55s ease both; animation-delay:.05s; }
.fade-in-2 { animation:fadeInUp .55s ease both; animation-delay:.15s; }
.fade-in-3 { animation:fadeInUp .55s ease both; animation-delay:.25s; }

/* ---------- base page ---------- */
html, body, [class*="css"]  { font-family:'Manrope', sans-serif; }
.stApp {
  background:
    radial-gradient(1100px 500px at 15% -10%, rgba(56,189,248,0.10), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(129,140,248,0.08), transparent 55%),
    var(--bg);
}
h1,h2,h3,h4,h5 { font-family:'Manrope', sans-serif; color:var(--text) !important; font-weight:800 !important; }
p, span, label, div { color:var(--text); }

/* hide default Streamlit chrome so it reads as a custom product, not a demo */
#MainMenu, header[data-testid="stHeader"], footer, .stDeployButton { visibility:hidden; height:0; }
.block-container { padding-top:2rem; max-width:1200px; }

/* ---------- live status dot ---------- */
.live-dot { display:inline-block; width:9px; height:9px; border-radius:50%;
  background:var(--good); margin-right:6px; animation:pulseDot 1.6s infinite; }

/* ---------- KPI cards ---------- */
.kpi-card {
  background:linear-gradient(160deg, var(--surface) 0%, var(--surface-2) 100%);
  border:1px solid var(--border); border-radius:16px; padding:20px 22px;
  text-align:left; position:relative; overflow:hidden;
  box-shadow:0 8px 24px rgba(0,0,0,.25);
  transition:transform .18s ease, border-color .18s ease;
}
.kpi-card:hover { transform:translateY(-3px); border-color:var(--accent); }
.kpi-card::before {
  content:""; position:absolute; top:0; left:0; width:4px; height:100%;
  background:linear-gradient(180deg, var(--accent), var(--accent-2));
}
.kpi-icon { font-size:1.3rem; opacity:.85; }
.kpi-label { color:var(--text-dim); font-size:.74rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; margin-top:6px; }
.kpi-value { color:var(--text); font-size:2rem; font-weight:800; margin-top:2px; font-family:'JetBrains Mono', monospace; }

/* ---------- generic glass panel (login card, profile card) ---------- */
.glass-card {
  background:linear-gradient(160deg, var(--surface) 0%, var(--surface-2) 100%);
  border:1px solid var(--border); border-radius:18px; padding:28px;
  box-shadow:0 10px 30px rgba(0,0,0,.3);
}

/* ---------- score bar ---------- */
.score-track { background:var(--bg-soft); border-radius:8px; height:10px; width:100%; overflow:hidden; margin-top:8px; border:1px solid var(--border); }
.score-fill  { height:100%; border-radius:8px; animation:barFill 1s ease-out both; }

/* ---------- header badge / pill ---------- */
.brand-row { display:flex; align-items:center; gap:16px; margin-bottom:28px; }
.brand-badge {
  width:52px; height:52px; border-radius:14px; display:flex; align-items:center; justify-content:center;
  font-size:1.6rem; background:linear-gradient(150deg, var(--accent), var(--accent-2));
  box-shadow:0 6px 20px rgba(56,189,248,.35);
}
.brand-title { font-size:1.55rem; font-weight:800; color:var(--text); line-height:1.1; letter-spacing:-.02em; }
.brand-sub   { font-size:.82rem; color:var(--text-dim); margin-top:3px; }

/* ---------- buttons ---------- */
.stButton>button {
  background:var(--surface-2) !important; color:var(--text) !important;
  border:1px solid var(--border) !important; border-radius:10px !important;
  font-weight:600 !important; transition:transform .15s ease, box-shadow .15s ease, border-color .15s ease;
}
.stButton>button:hover { transform:translateY(-1px); border-color:var(--accent) !important; box-shadow:0 4px 14px rgba(56,189,248,.25); }
.stFormSubmitButton>button {
  background:linear-gradient(150deg, var(--accent), var(--accent-2)) !important; color:#04121f !important;
  border:none !important; border-radius:10px !important; font-weight:700 !important;
}

/* ---------- inputs ---------- */
.stTextInput>div>div>input, .stSelectbox>div>div, .stTextArea textarea {
  background:var(--bg-soft) !important; border:1px solid var(--border) !important;
  border-radius:10px !important; color:var(--text) !important;
}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background:var(--bg-soft); border-right:1px solid var(--border); }
section[data-testid="stSidebar"] .stRadio > label { display:none; }
section[data-testid="stSidebar"] div[role="radiogroup"] label {
  background:var(--surface); border:1px solid var(--border); border-radius:10px;
  padding:9px 12px; margin-bottom:6px; width:100%; font-weight:600; transition:.15s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { border-color:var(--accent); }

/* ---------- dataframe / table polish ---------- */
[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:12px; overflow:hidden; }

/* ---------- section captions ---------- */
.section-caption { color:var(--text-dim); font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; margin:26px 0 8px 0; }
</style>
""", unsafe_allow_html=True)


def animated_counter(value, suffix="", color="#22c55e", height=70):
    """Small vanilla-JS count-up number, used for the safety score display."""
    st.components.v1.html(f"""
    <div style="font-family:sans-serif;">
      <span id="cnt" style="font-size:2.2rem;font-weight:800;color:{color};"></span>
      <span style="font-size:1.1rem;color:{color};">{suffix}</span>
    </div>
    <script>
      let el = document.getElementById("cnt");
      let target = {value};
      let cur = 0;
      let step = Math.max(target / 30, 0.5);
      let iv = setInterval(() => {{
        cur += step;
        if (cur >= target) {{ cur = target; clearInterval(iv); }}
        el.innerText = Math.round(cur);
      }}, 16);
    </script>
    """, height=height)


# ── 1. GLOBAL SESSION STATE INITIALIZATION ────────────────────────────────────
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "user_role" not in st.session_state:
    st.session_state["user_role"] = None
if "user_id" not in st.session_state:
    st.session_state["user_id"] = None

# ── 2. AUTHENTICATION GATING ──────────────────────────────────────────────────
def check_password():
    if st.session_state["authenticated"]:
        return True
    _, mid, _ = st.columns([1, 1.1, 1])
    with mid:
        st.markdown('<div class="fade-in glass-card" style="margin-top:60px;">', unsafe_allow_html=True)
        st.markdown(
            "<div style='text-align:center;font-size:2.2rem;'>🛡️</div>"
            "<div style='text-align:center;font-size:1.35rem;font-weight:800;color:#f1f5f9;margin-top:6px;'>Real - Time Driver Drowsiness Monitering Using Computer Vision In Python</div>"
            "<div style='text-align:center;color:#8a96ab;font-size:.82rem;margin-bottom:18px;'>Sign in to your safety dashboard</div>",
            unsafe_allow_html=True,
        )
        with st.form("Credentials"):
            user = st.text_input("Username / Driver ID", placeholder="admin or D001")
            password = st.text_input("Password", type="password", placeholder="••••••••")
            submitted = st.form_submit_button("Authenticate", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        if submitted:
            if user.lower() == "admin" and password == "admin123":
                st.session_state["authenticated"] = True
                st.session_state["user_role"] = "admin"
                st.session_state["user_id"] = "ADMIN"
                st.rerun()
            elif user.upper() in ["D001", "D002", "D003", "D004", "D005"] and password == "driver123":
                st.session_state["authenticated"] = True
                st.session_state["user_role"] = "driver"
                st.session_state["user_id"] = user.upper()
                st.rerun()
            else:
                st.error("❌ Invalid Username or Password")
    return False

if not check_password():
    st.stop()

# ── 3. DATABASE LAYER INTEGRATION ────────────────────────────────────────────
with st.spinner("Connecting to detection database..."):
    try:
        from database import init_db, fetch_recent_events, fetch_sessions, fetch_leaderboard_stats
        init_db()
        _USE_DEMO = False
    except Exception:
        _USE_DEMO = True

# Driver roster is static "master data" (name/license/vehicle) - a real fleet
# app would pull this from an HR/fleet system. Safety scores, alerts, and
# session stats below are computed from the real database, not this table.
@st.cache_data
def _driver_roster():
    return pd.DataFrame([
        {"driver_id": "D001", "name": "Sivaranjani",  "license": "TN09-2021-00123", "vehicle": "KA-01-AB-1234"},
        {"driver_id": "D002", "name": "Shwetha",  "license": "MH12-2019-88741", "vehicle": "MH-12-CD-5678"},
        {"driver_id": "D003", "name": "Karthik Raj",   "license": "TN07-2020-45612", "vehicle": "TN-07-EF-9012"},
        {"driver_id": "D004", "name": "Meena Pillai",  "license": "KL05-2018-30021", "vehicle": "KL-05-GH-3456"},
        {"driver_id": "D005", "name": "Rahul Desai",   "license": "GJ01-2022-71100", "vehicle": "GJ-01-IJ-7890"},
    ])

def _demo_events():
    return pd.DataFrame([{
        "driver_id": "D001", "timestamp": datetime.now().isoformat(), "event_type": "alert",
        "eye_frames": 35, "yawn_detected": 1, "location": "NH-44 km 142",
    }])

# ── 4. LOAD REAL (OR DEMO) DATA ───────────────────────────────────────────────
df_roster = _driver_roster()

with st.spinner("Loading fatigue events..."):
    if _USE_DEMO:
        raw_events = _demo_events()
        df_sessions = pd.DataFrame()
        leaderboard_raw = pd.DataFrame(columns=["driver_id", "total_infractions", "total_alerts"])
    else:
        raw_events = pd.DataFrame(fetch_recent_events(500))
        df_sessions = pd.DataFrame(fetch_sessions())
        leaderboard_raw = pd.DataFrame(fetch_leaderboard_stats())

if not raw_events.empty:
    raw_events["timestamp"] = pd.to_datetime(raw_events["timestamp"])
    raw_events["driver_name"] = raw_events["driver_id"].map(dict(zip(df_roster["driver_id"], df_roster["name"])))
    raw_events["hour"] = raw_events["timestamp"].dt.hour
    raw_events["circadian_factor"] = raw_events["hour"].apply(
        lambda h: 1.6 if h <= 5 else (1.3 if 13 <= h <= 16 else 1.0))
    eye_col = "eye_frames" if "eye_frames" in raw_events.columns else None
    yawn_col = "yawn_detected" if "yawn_detected" in raw_events.columns else None
    raw_events["fatigue_points"] = (
        (raw_events[eye_col].fillna(0) * 1.5 if eye_col else 0)
        + (raw_events[yawn_col].fillna(0) * 12 if yawn_col else 0)
    ) * raw_events["circadian_factor"]
    raw_events["fatigue_points"] = raw_events["fatigue_points"].round(1)

# ── 5. REAL SAFETY SCORE — derived from actual infractions/alerts, not fake data
# Score starts at 100 and is docked per infraction/alert, floored at 0.
if not leaderboard_raw.empty:
    df_drivers = df_roster.merge(leaderboard_raw, on="driver_id", how="left")
    df_drivers["total_infractions"] = df_drivers["total_infractions"].fillna(0).astype(int)
    df_drivers["total_alerts"] = df_drivers["total_alerts"].fillna(0).astype(int)
    df_drivers["safety_score"] = (
        100 - df_drivers["total_infractions"] * 2 - df_drivers["total_alerts"] * 5
    ).clip(lower=0, upper=100).astype(int)
    _scores_are_real = True
else:
    # No events logged yet for anyone - nothing to compute a real score from.
    df_drivers = df_roster.copy()
    df_drivers["total_infractions"] = 0
    df_drivers["total_alerts"] = 0
    df_drivers["safety_score"] = 100
    _scores_are_real = False

# Role-gated subsets
if st.session_state["user_role"] == "driver":
    tid = st.session_state["user_id"]
    df_drivers_view = df_drivers[df_drivers["driver_id"] == tid]
    events_view = raw_events[raw_events["driver_id"] == tid] if not raw_events.empty else raw_events
else:
    df_drivers_view = df_drivers
    events_view = raw_events

# ── 6. SIDEBAR ─────────────────────────────────────────────────────────────
with st.sidebar:
    status_text = "Demo mode" if _USE_DEMO else "Live"
    st.markdown(
        f"<div class='fade-in'><span class='live-dot'></span>"
        f"<span style='color:#94a3b8;font-size:0.8rem;font-weight:600;'>{status_text}</span></div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"### 👤 Active Context\n**User ID:** `{st.session_state['user_id']}` | **Role:** `{st.session_state['user_role'].upper()}`")
    if st.button("🚪 Log Out", use_container_width=True):
        st.session_state["authenticated"] = False
        st.rerun()
    st.markdown("---")

    st.markdown("🧭 **Navigate**")
    page = st.radio(
        "Navigate",
        ["📊 Fatigue Analytics", "🏆 Leaderboard", "👤 Driver Info"],
        label_visibility="collapsed",
    )
    st.markdown("---")

    if st.session_state["user_role"] == "admin":
        st.markdown("⚙️ **Edge Device Threshold Tuner**")
        ear_thresh = st.slider("EAR Drowsiness Trigger", 0.15, 0.30, 0.21, 0.01)
        yawn_thresh = st.slider("Mouth Opening Aspect Ratio (MAR)", 0.40, 0.80, 0.55, 0.05)
        if st.button("💾 Save Thresholds"):
            cfg_path = "config.json"
            # Read the existing config first and only update the two keys we own
            # here - overwriting the whole file would wipe out the telegram
            # settings that live in the same config.json.
            cfg = {}
            if os.path.exists(cfg_path):
                try:
                    with open(cfg_path, "r") as f:
                        cfg = json.load(f)
                except (json.JSONDecodeError, OSError):
                    cfg = {}
            cfg["ear_threshold"] = ear_thresh
            cfg["mar_threshold"] = yawn_thresh
            with open(cfg_path, "w") as f:
                json.dump(cfg, f, indent=2)
            st.toast("Thresholds saved — restart app.py to apply them.", icon="💾")

if _USE_DEMO:
    st.warning("⚠️ Running in demo mode — no database connection. All figures below are placeholder data.")
elif not _scores_are_real:
    st.info("ℹ️ No events logged yet. Safety scores will populate once app.py records real sessions.")

# ── 7. HEADER ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="fade-in brand-row">
  <div class="brand-badge">🛡️</div>
  <div>
    <div class="brand-title">Real - Time Driver Drowsiness Monitering Using Computer Vision In Python</div>
    <div class="brand-sub"><span class="live-dot"></span>Real-Time Driver Monitoring &amp; Analytics</div>
  </div>
</div>
""", unsafe_allow_html=True)

tab_analytics = page == "📊 Fatigue Analytics"
tab_leaderboard = page == "🏆 Leaderboard"
tab_profile = page == "👤 Driver Info"


def kpi_card(label, value, delay_class="fade-in-1", icon="📊"):
    st.markdown(f"""
    <div class="kpi-card {delay_class}">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# ── PAGE: ANALYTICS ────────────────────────────────────────────────────────
if tab_analytics:
    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card("Monitored Drivers", len(df_drivers_view), "fade-in-1", "🧑\u200d✈️")
    with k2:
        kpi_card("Total Events Logged", len(events_view), "fade-in-2", "⚠️")
    with k3:
        avg_score = int(df_drivers_view['safety_score'].mean()) if not df_drivers_view.empty else 100
        kpi_card("Fleet Avg Safety Score", f"{avg_score}/100", "fade-in-3", "🛡️")

    st.markdown('<div class="section-caption">Fatigue Events Over Time</div>', unsafe_allow_html=True)
    if not events_view.empty:
        fig = px.scatter(events_view, x="timestamp", y="fatigue_points", color="event_type",
                          size="fatigue_points", height=320)
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0a0f1e", font_color="#94a3b8",
            transition_duration=400,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No events yet.")

    st.markdown('<div class="section-caption">Fatigue Severity by Hour of Day</div>', unsafe_allow_html=True)
    if not events_view.empty:
        hourly = events_view.groupby("hour")["fatigue_points"].mean().reset_index()
        fig2 = px.bar(hourly, x="hour", y="fatigue_points", height=280,
                      color="fatigue_points", color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"])
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0a0f1e", font_color="#94a3b8",
            coloraxis_showscale=False, transition_duration=400,
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No events yet.")

# ── PAGE: LEADERBOARD (real data) ─────────────────────────────────────────
if tab_leaderboard:
    st.markdown("### 🏆 Driver Leaderboard")
    if st.session_state["user_role"] == "admin":
        if not _scores_are_real:
            st.info("Scores will be real once events start logging - showing roster with default scores for now.")
        board = df_drivers.sort_values(by="safety_score", ascending=False)
        st.dataframe(
            board[["driver_id", "name", "vehicle", "total_infractions", "total_alerts", "safety_score"]],
            column_config={
                "safety_score": st.column_config.ProgressColumn(
                    "Safety Score", format="%d pts", min_value=0, max_value=100,
                ),
            },
            use_container_width=True,
            hide_index=True,
        )
    else:
        myrow = df_drivers[df_drivers["driver_id"] == st.session_state["user_id"]]
        myscore = int(myrow["safety_score"].iloc[0]) if not myrow.empty else 100
        color = "#22c55e" if myscore >= 80 else ("#f59e0b" if myscore >= 50 else "#ef4444")
        st.markdown("<div class='fade-in'>", unsafe_allow_html=True)
        animated_counter(myscore, suffix="/ 100", color=color)
        st.markdown(f"""
        <div class="score-track"><div class="score-fill" style="width:{myscore}%;background:{color};"></div></div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        if myscore >= 80:
            st.success("🌟 Great job staying alert on the road!")
        else:
            st.warning("⚠️ Recent events suggest fatigue or distraction. Consider more frequent breaks.")

# ── PAGE: DRIVER INFO ──────────────────────────────────────────────────────
if tab_profile:
    st.markdown("### 👤 Driver Profile")

    if st.session_state["user_role"] == "admin":
        picked = st.selectbox("Select driver", df_roster["driver_id"] + " — " + df_roster["name"])
        driver_id = picked.split(" — ")[0]
    else:
        driver_id = st.session_state["user_id"]

    prow = df_drivers[df_drivers["driver_id"] == driver_id]
    if prow.empty:
        st.info("No profile data for this driver.")
    else:
        p = prow.iloc[0]

        # Profile card
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f"""
            <div class="fade-in-1 glass-card" style="text-align:center;">
              <div style="font-size:3rem;">🧑‍✈️</div>
              <div style="font-size:1.3rem;font-weight:700;color:#f1f5f9;margin-top:6px;">{p['name']}</div>
              <div style="color:#8a96ab;font-size:0.85rem;">{p['driver_id']}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"**License:** `{p['license']}`")
            st.markdown(f"**Vehicle:** `{p['vehicle']}`")
            score_color = "#22c55e" if p["safety_score"] >= 80 else ("#f59e0b" if p["safety_score"] >= 50 else "#ef4444")
            st.markdown(
                f"**Safety Score:** <span style='color:{score_color};font-weight:700;'>{p['safety_score']} / 100</span>"
                + ("" if _scores_are_real else "  *(default - no events logged yet)*"),
                unsafe_allow_html=True,
            )
            st.markdown(f"""
            <div class="score-track"><div class="score-fill" style="width:{p['safety_score']}%;background:{score_color};"></div></div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Real session history for this driver
        st.markdown("#### 🕐 Session History")
        if not df_sessions.empty and "driver_id" in df_sessions.columns:
            dsess = df_sessions[df_sessions["driver_id"] == driver_id].copy()
            if not dsess.empty:
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Sessions", len(dsess))
                m2.metric("Total Drive Time", f"{dsess['duration_sec'].fillna(0).sum() / 60:.0f} min")
                m3.metric("Total Alerts", int(dsess["total_alerts"].fillna(0).sum()))
                st.dataframe(
                    dsess[["start_time", "end_time", "duration_sec", "total_alerts"]].head(10),
                    use_container_width=True, hide_index=True,
                )
            else:
                st.info("No sessions recorded for this driver yet.")
        else:
            st.info("No session data available.")

        # Real per-driver fatigue trend - shows whether alertness is improving
        # or worsening across their own logged sessions (not a fake heatmap,
        # just a resampled view of the same fatigue_points already computed above).
        st.markdown("#### 📈 Fatigue Trend")
        if not raw_events.empty:
            dtrend = raw_events[raw_events["driver_id"] == driver_id].sort_values("timestamp")
            if not dtrend.empty:
                fig3 = go.Figure()
                fig3.add_trace(go.Scatter(
                    x=dtrend["timestamp"], y=dtrend["fatigue_points"],
                    mode="lines+markers", line=dict(color="#f59e0b", width=2),
                    marker=dict(size=6, color=dtrend["fatigue_points"], colorscale=["#22c55e", "#ef4444"]),
                    fill="tozeroy", fillcolor="rgba(245,158,11,0.08)",
                ))
                fig3.update_layout(
                    height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0a0f1e",
                    font_color="#94a3b8", margin=dict(l=10, r=10, t=10, b=10),
                    transition_duration=400,
                )
                st.plotly_chart(fig3, use_container_width=True)
            else:
                st.info("No events recorded for this driver yet — trend will appear once sessions are logged.")
        else:
            st.info("No event data available.")

        # Real recent alerts for this driver
        st.markdown("#### ⚠️ Recent Events")
        if not raw_events.empty:
            devents = raw_events[raw_events["driver_id"] == driver_id].sort_values("timestamp", ascending=False)
            if not devents.empty:
                st.dataframe(
                    devents[["timestamp", "event_type", "fatigue_points", "location"]].head(10),
                    use_container_width=True, hide_index=True,
                )
            else:
                st.info("No events recorded for this driver yet.")
        else:
            st.info("No event data available.")