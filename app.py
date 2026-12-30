import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import base64
from pathlib import Path
import streamlit.components.v1 as streamlit_components

from sklearn.ensemble import IsolationForest
from datetime import datetime


# =========================================================
# AEROSENSE | AIRCRAFT ENGINE INTELLIGENCE
# AI monitoring + interactive 3D turbofan models
# =========================================================

st.set_page_config(
    page_title="AEROSENSE | Engine Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Orbitron:wght@500;600;700;800&display=swap');

.stApp {
    background: #070D18;
    color: #EAF4FF;
}

header, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3rem;
    max-width: 1600px;
}

[data-testid="stSidebar"] {
    background: #0B1424;
    border-right: 1px solid #203751;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg,#122238,#0B1525);
    border: 1px solid #203751;
    padding: 17px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #55D8F5;
}

.aero-logo {
    font-family: 'Orbitron', sans-serif;
    font-size: 28px;
    font-weight: 800;
    letter-spacing: 4px;
    color: #60DDF8;
}

.aero-sub {
    font-size: 10px;
    letter-spacing: 3px;
    color: #829DB8;
}

.section-label {
    color: #60DDF8;
    font-size: 11px;
    letter-spacing: 3px;
    font-weight: 700;
}

.hero {
    background: radial-gradient(circle at 80% 15%,#1C4263,#101E34 45%,#0B1424 85%);
    border: 1px solid #294766;
    border-radius: 18px;
    padding: 45px;
    margin: 18px 0;
}

.hero-title {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(36px,5vw,66px);
    color: #EAF8FF;
    letter-spacing: 4px;
    line-height: 1.2;
}

.hero-text {
    color: #A1B9D0;
    font-size: 15px;
    line-height: 1.8;
    max-width: 700px;
}

.panel {
    background: #101C2D;
    border: 1px solid #203751;
    border-radius: 12px;
    padding: 18px;
}

.muted {
    color: #829BB4;
    font-size: 12px;
}

div.stButton > button {
    background: linear-gradient(90deg,#087FA8,#16B8D6);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    min-height: 43px;
}

div.stButton > button:hover {
    border: 1px solid #75E5FA;
    color: white;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #203751;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3D ENGINE VIEWER
# =========================================================

def render_engine(model_file, title):

    model_path = Path(__file__).parent / "models" / model_file

    if not model_path.exists():
        st.error(f"Model not found: {model_path}")
        st.info(
            "Check that the model is inside the models folder "
            "and that its filename is correct."
        )
        return

    try:
        model_bytes = base64.b64encode(
            model_path.read_bytes()
        ).decode("utf-8")

    except Exception as error:
        st.error(f"Could not read model: {error}")
        return

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>

        <meta name="viewport" content="width=device-width, initial-scale=1">

        <script type="module"
        src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js">
        </script>

        <style>

            * {{
                box-sizing: border-box;
            }}

            body {{
                margin: 0;
                padding: 0;
                background: #07111f;
                font-family: Arial, sans-serif;
            }}

            model-viewer {{
                width: 100%;
                height: 680px;

                background: radial-gradient(
                    circle at center,
                    #193653,
                    #07111f 80%
                );

                border-radius: 16px;
                border: 1px solid #294766;

                --poster-color: transparent;
            }}

        </style>

    </head>

    <body>

        <model-viewer

            src="data:model/gltf-binary;base64,{model_bytes}"

            alt="{title}"

            camera-controls

            auto-rotate

            rotation-per-second="12deg"

            shadow-intensity="1"

            exposure="1"

            autoplay

            interaction-prompt="auto"

            touch-action="pan-y">

        </model-viewer>

    </body>
    </html>
    """

    streamlit_components.html(
        html,
        height=700,
        scrolling=False
    )


# =========================================================
# LIVE ENVIRONMENTAL SENSOR — SUPABASE CLOUD READER
# =========================================================
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone


def read_cloud_sensor_reading():
    """Fetch the newest DHT11 reading sent by the laptop bridge."""
    try:
        supabase_url = st.secrets["supabase"]["url"].rstrip("/")
        publishable_key = st.secrets["supabase"]["publishable_key"]

        query = urllib.parse.urlencode({
            "select": "temperature,humidity,recorded_at",
            "order": "recorded_at.desc",
            "limit": "1"
        })
        endpoint = f"{supabase_url}/rest/v1/sensor_readings?{query}"
        request = urllib.request.Request(
            endpoint,
            headers={
                "apikey": publishable_key,
                "Accept": "application/json"
            },
            method="GET"
        )

        with urllib.request.urlopen(request, timeout=8) as response:
            rows = json.loads(response.read().decode("utf-8"))

        if not rows:
            return None, "No sensor readings have reached the cloud yet. Start sensor_bridge.py on your laptop."

        row = rows[0]
        recorded_at = datetime.fromisoformat(
            row["recorded_at"].replace("Z", "+00:00")
        )
        age_seconds = max(
            0,
            (datetime.now(timezone.utc) - recorded_at).total_seconds()
        )

        return {
            "temperature": float(row["temperature"]),
            "humidity": float(row["humidity"]),
            "recorded_at": recorded_at,
            "age_seconds": age_seconds,
            "online": age_seconds <= 15
        }, None

    except KeyError:
        return None, "Supabase settings are missing. Check the Streamlit Secrets configuration."
    except urllib.error.HTTPError as error:
        return None, f"Supabase returned HTTP {error.code}. Check the project URL, publishable key and table read policy."
    except urllib.error.URLError:
        return None, "Could not reach Supabase. Check the app's internet connection."
    except Exception as error:
        return None, f"Could not load cloud sensor data: {error}"


@st.fragment(run_every="2s")
def render_live_sensor_panel():
    """Refresh the cloud-connected DHT11 display independently every two seconds."""
    st.markdown("### LIVE ENVIRONMENTAL SENSOR")
    reading, error = read_cloud_sensor_reading()

    if reading is None:
        st.warning("LIVE SENSOR: WAITING / NOT CONNECTED")
        st.caption(error)
        return

    temp_col, humidity_col, status_col = st.columns(3)
    temp_col.metric("AMBIENT TEMPERATURE", f"{reading['temperature']:.1f} °C")
    humidity_col.metric("RELATIVE HUMIDITY", f"{reading['humidity']:.1f} %")
    status_col.metric(
        "SENSOR STATUS",
        "ONLINE" if reading["online"] else "OFFLINE"
    )

    local_time = reading["recorded_at"].astimezone().strftime("%H:%M:%S")
    st.caption(
        "Source: Arduino Nano + DHT11 · "
        f"Last reading: {local_time}"
    )

    if not reading["online"]:
        st.warning(
            "The latest reading is more than 15 seconds old. "
            "Check that the Arduino and sensor_bridge.py are running."
        )

    st.info(
        "The DHT11 measures surrounding air temperature and humidity. "
        "It does not measure the inside of the motor or engine."
    )


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "entered": False,
    "page": "Mission Control",
    "history": [],
    "last_test": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# AI MODEL
# =========================================================

@st.cache_resource
def train_ai_model():

    rng = np.random.default_rng(42)

    training_data = pd.DataFrame({

        "RPM": rng.normal(2400, 45, 1500),

        "Vibration": rng.normal(0.30, 0.035, 1500),

        "Temperature": rng.normal(29, 1.2, 1500)

    })

    model = IsolationForest(
        n_estimators=150,
        contamination=0.04,
        random_state=42
    )

    model.fit(training_data)

    return model


model = train_ai_model()


# =========================================================
# DATA GENERATION
# =========================================================

def generate_normal_data(count=60):

    rng = np.random.default_rng()

    return pd.DataFrame({

        "Sample": np.arange(count),

        "RPM": rng.normal(2400, 45, count),

        "Vibration": rng.normal(0.30, 0.035, count),

        "Temperature": rng.normal(29, 1.2, count)

    })


def get_test_conditions(test_name):

    conditions = {

        "Normal operation": {
            "RPM": 2410,
            "Vibration": 0.31,
            "Temperature": 29.4
        },

        "Unusual vibration": {
            "RPM": 2390,
            "Vibration": 0.78,
            "Temperature": 29.6
        },

        "Temperature increase": {
            "RPM": 2380,
            "Vibration": 0.32,
            "Temperature": 40.5
        },

        "RPM fluctuation": {
            "RPM": 1650,
            "Vibration": 0.34,
            "Temperature": 29.8
        },

        "Combined unusual pattern": {
            "RPM": 1750,
            "Vibration": 0.72,
            "Temperature": 39.5
        }

    }

    return conditions[test_name]


# =========================================================
# AI ANALYSIS
# =========================================================

def analyse_readings(readings):

    values = pd.DataFrame([{

        "RPM": readings["RPM"],

        "Vibration": readings["Vibration"],

        "Temperature": readings["Temperature"]

    }])

    prediction = model.predict(values)[0]

    anomaly_score = model.decision_function(values)[0]

    is_anomaly = prediction == -1

    explanations = []

    if readings["RPM"] < 2200 or readings["RPM"] > 2600:

        explanations.append(
            "RPM differs from the learned normal range."
        )

    if readings["Vibration"] > 0.45:

        explanations.append(
            "Vibration is unusually elevated."
        )

    if readings["Temperature"] > 33:

        explanations.append(
            "Temperature is above the demonstration baseline."
        )

    if not explanations:

        explanations.append(
            "The measured combination is consistent "
            "with the model's learned normal pattern."
        )

    return {

        "anomaly": is_anomaly,

        "score": float(anomaly_score),

        "explanations": explanations

    }


# =========================================================
# CHART FUNCTIONS
# =========================================================

def create_chart(data, column, title, colour, unit):

    fig = go.Figure()

    fig.add_trace(go.Scatter(

        x=data["Sample"],

        y=data[column],

        mode="lines",

        line=dict(color=colour, width=2.5),

        fill="tozeroy",

        fillcolor="rgba(65,190,230,0.06)",

        name=column

    ))

    fig.update_layout(

        title=dict(
            text=title,
            font=dict(size=14, color="#DDEEFF")
        ),

        height=270,

        paper_bgcolor="#101C2D",

        plot_bgcolor="#101C2D",

        margin=dict(l=15, r=15, t=45, b=15),

        font=dict(color="#829BB4"),

        xaxis=dict(
            title="Sample",
            gridcolor="#1D3045"
        ),

        yaxis=dict(
            title=unit,
            gridcolor="#1D3045"
        ),

        showlegend=False

    )

    return fig


# =========================================================
# SIDEBAR
# =========================================================

def render_sidebar():

    with st.sidebar:

        st.markdown(
            '<div class="aero-logo">AERO</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="aero-sub">SENSE INTELLIGENCE</div>',
            unsafe_allow_html=True
        )

        st.divider()

        st.markdown("**SYSTEM NAVIGATION**")

        pages = [

            "Mission Control",

            "Engine Intelligence",

            "Test Laboratory",

            "Performance History",

            "System Architecture",

            "3D Engine Lab"

        ]

        selected = st.radio(

            "Navigation",

            pages,

            label_visibility="collapsed",

            index=pages.index(st.session_state.page)

        )

        st.session_state.page = selected

        st.divider()

        st.markdown("**ENGINE INFORMATION**")

        st.caption("UNIT: AERO-01")

        st.caption("TYPE: MINIATURE TURBOFAN MODEL")

        st.caption("STATUS: SOFTWARE PROTOTYPE")

        st.caption("DATA: LIVE DHT11 + SIMULATED ENGINE TELEMETRY")

        st.divider()

        if st.button(
            "← Return to Welcome",
            use_container_width=True
        ):

            st.session_state.entered = False

            st.rerun()

        st.markdown(
            '<div class="muted">AEROSENSE · VERSION 2.1</div>',
            unsafe_allow_html=True
        )


# =========================================================
# WELCOME PAGE
# =========================================================

def welcome_screen():

    st.markdown("""

    <div style="text-align:center;padding:35px 0 20px;">

        <div class="aero-logo">AEROSENSE</div>

        <div class="aero-sub">
            AIRCRAFT ENGINE INTELLIGENCE SYSTEM
        </div>

    </div>

    <div class="hero">

        <div class="section-label">
            NEXT GENERATION ENGINE MONITORING
        </div>

        <br>

        <div class="hero-title">
            ENGINE<br>INTELLIGENCE.
        </div>

        <p class="hero-text">

            An AI-powered aircraft engine health monitoring
            demonstrator combining mechanical engineering,
            sensor technology, connected data and machine learning.

        </p>

        <br>

        <div style="color:#60DDF8;letter-spacing:3px;font-size:12px;">

            MONITOR &nbsp; / &nbsp; ANALYSE &nbsp; / &nbsp; DETECT

        </div>

    </div>

    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("### ◈ ENGINE TELEMETRY")

        st.caption("Monitor operating measurements.")

    with c2:

        st.markdown("### ◈ AI INTELLIGENCE")

        st.caption("Identify unusual operating patterns.")

    with c3:

        st.markdown("### ◈ PERFORMANCE ANALYTICS")

        st.caption("Explore tests and historical data.")

    st.write("")

    _, center, _ = st.columns([1, 1, 1])

    with center:

        if st.button(
            "ENTER MISSION CONTROL  →",
            use_container_width=True
        ):

            st.session_state.entered = True

            st.rerun()

    st.markdown(

        '<p class="muted" style="text-align:center;margin-top:25px;">'
        'A STUDENT ENGINEERING PROTOTYPE · NOT FOR AIRCRAFT USE'
        '</p>',

        unsafe_allow_html=True

    )


# =========================================================
# PAGE 1: MISSION CONTROL
# =========================================================

def mission_control():

    data = generate_normal_data()

    st.markdown(
        '<div class="section-label">SYSTEM OVERVIEW / 01</div>',
        unsafe_allow_html=True
    )

    st.title("Mission Control")

    st.caption("Engine monitoring and telemetry overview.")

    render_live_sensor_panel()
    st.divider()

    st.markdown("""

    <div class="panel">

        <span class="muted">SYSTEM MODE</span><br><br>

        <span style="color:#55D8F5;font-weight:700;">
        ● HYBRID MODE — LIVE SENSOR + SIMULATED ENGINE DATA
        </span><br><br>

        <span class="muted">
        AERO-01 · Miniature turbofan demonstrator
        </span>

    </div>

    """, unsafe_allow_html=True)

    st.write("")

    latest = data.iloc[-1]

    a, b, c = st.columns(3)

    a.metric("ROTATIONAL SPEED", f"{latest['RPM']:,.0f} RPM")

    b.metric("VIBRATION", f"{latest['Vibration']:.3f}")

    c.metric("MOTOR TEMPERATURE", f"{latest['Temperature']:.1f} °C")

    st.write("")

    st.markdown("### Engine telemetry")

    left, right = st.columns(2)

    with left:

        st.plotly_chart(

            create_chart(
                data,
                "RPM",
                "ROTATIONAL SPEED",
                "#55D8F5",
                "RPM"
            ),

            use_container_width=True

        )

    with right:

        st.plotly_chart(

            create_chart(
                data,
                "Vibration",
                "VIBRATION PROFILE",
                "#A78BFA",
                "Relative vibration"
            ),

            use_container_width=True

        )

    st.plotly_chart(

        create_chart(
            data,
            "Temperature",
            "MOTOR TEMPERATURE",
            "#F5B65D",
            "°C"
        ),

        use_container_width=True

    )

    st.info(
        "The DHT11 environmental readings above are live from the Arduino Nano. "
        "RPM, vibration and the engine telemetry charts remain simulated."
    )


# =========================================================
# PAGE 2: ENGINE INTELLIGENCE
# =========================================================

def engine_intelligence():

    st.markdown(
        '<div class="section-label">MACHINE LEARNING / 02</div>',
        unsafe_allow_html=True
    )

    st.title("Engine Intelligence")

    st.write(
        "The Isolation Forest model learns a baseline of normal "
        "demonstration measurements and identifies unusual combinations."
    )

    st.markdown("### AI model information")

    a, b, c = st.columns(3)

    a.metric("MODEL", "Isolation Forest")

    b.metric("TRAINING SAMPLES", "1,500")

    c.metric("FEATURES", "3")

    st.divider()

    st.markdown("### Analyse a measurement")

    st.caption(
        "Enter a set of readings to test the machine-learning model."
    )

    left, right = st.columns(2)

    with left:

        rpm = st.number_input(
            "Rotational speed (RPM)",
            min_value=0,
            max_value=10000,
            value=2400
        )

        vibration = st.number_input(
            "Vibration reading",
            min_value=0.0,
            max_value=10.0,
            value=0.30,
            step=0.01
        )

    with right:

        temperature = st.number_input(
            "Motor temperature (°C)",
            min_value=-20.0,
            max_value=150.0,
            value=29.0,
            step=0.5
        )

        st.markdown("**Analysis method**")

        st.info(
            "Unsupervised machine-learning anomaly detection"
        )

    if st.button(
        "ANALYSE ENGINE CONDITION",
        use_container_width=True
    ):

        readings = {

            "RPM": rpm,

            "Vibration": vibration,

            "Temperature": temperature

        }

        result = analyse_readings(readings)

        st.session_state.last_test = {

            "readings": readings,

            "result": result

        }

    if st.session_state.last_test:

        last = st.session_state.last_test

        result = last["result"]

        readings = last["readings"]

        st.divider()

        st.markdown("### AI analysis result")

        if result["anomaly"]:

            st.error("ANOMALY DETECTED — UNUSUAL PATTERN")

        else:

            st.success("NORMAL PATTERN — NO ANOMALY DETECTED")

        st.metric(
            "MODEL ANOMALY SCORE",
            f"{result['score']:.4f}"
        )

        st.caption(
            "The score is a model decision score, not a probability "
            "or a measure of aircraft safety."
        )

        st.markdown("**Measurements analysed**")

        st.dataframe(

            pd.DataFrame([readings]),

            use_container_width=True,

            hide_index=True

        )

        st.markdown("**AI explanation**")

        for explanation in result["explanations"]:

            st.write("• " + explanation)

        st.warning(
            "This model demonstrates anomaly detection using simulated "
            "data. It cannot diagnose actual aircraft engine faults."
        )


# =========================================================
# PAGE 3: TEST LABORATORY
# =========================================================

def test_laboratory():

    st.markdown(
        '<div class="section-label">EXPERIMENTAL TESTING / 03</div>',
        unsafe_allow_html=True
    )

    st.title("Test Laboratory")

    st.write(
        "Run controlled software simulations to demonstrate "
        "how the AI model responds to different measurement patterns."
    )

    st.info(
        "All abnormal conditions below are simulated in software. "
        "No physical engine fault is created."
    )

    test_names = [

        "Normal operation",

        "Unusual vibration",

        "Temperature increase",

        "RPM fluctuation",

        "Combined unusual pattern"

    ]

    selected_test = st.selectbox(
        "Select a demonstration test",
        test_names
    )

    descriptions = {

        "Normal operation":
            "Tests whether the model recognises a normal measurement pattern.",

        "Unusual vibration":
            "Simulates an elevated vibration reading.",

        "Temperature increase":
            "Simulates a higher motor temperature reading.",

        "RPM fluctuation":
            "Simulates a rotational speed change.",

        "Combined unusual pattern":
            "Simulates multiple unusual measurements together."

    }

    st.markdown(

        f'<div class="panel">{descriptions[selected_test]}</div>',

        unsafe_allow_html=True

    )

    st.write("")

    if st.button(
        "RUN SELECTED TEST",
        use_container_width=True
    ):

        readings = get_test_conditions(selected_test)

        result = analyse_readings(readings)

        record = {

            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

            "Test": selected_test,

            "RPM": readings["RPM"],

            "Vibration": readings["Vibration"],

            "Temperature": readings["Temperature"],

            "AI Result": "Anomaly" if result["anomaly"] else "Normal",

            "Anomaly Score": round(result["score"], 4)

        }

        st.session_state.history.append(record)

        st.session_state.last_test = {

            "readings": readings,

            "result": result

        }

        st.rerun()

    if st.session_state.last_test:

        last = st.session_state.last_test

        readings = last["readings"]

        result = last["result"]

        st.divider()

        st.markdown("### Test output")

        a, b, c = st.columns(3)

        a.metric("RPM", f"{readings['RPM']:,}")

        b.metric("VIBRATION", f"{readings['Vibration']:.3f}")

        c.metric(
            "TEMPERATURE",
            f"{readings['Temperature']:.1f} °C"
        )

        if result["anomaly"]:

            st.error("AI RESULT: ANOMALY DETECTED")

        else:

            st.success("AI RESULT: NORMAL PATTERN")

        st.markdown("**Model explanation**")

        for explanation in result["explanations"]:

            st.write("• " + explanation)

        st.caption(
            f"Model decision score: {result['score']:.4f}"
        )


# =========================================================
# PAGE 4: PERFORMANCE HISTORY
# =========================================================

def performance_history():

    st.markdown(
        '<div class="section-label">DATA & PERFORMANCE / 04</div>',
        unsafe_allow_html=True
    )

    st.title("Performance History")

    history = st.session_state.history

    if not history:

        st.info(
            "No test records yet. Visit the Test Laboratory "
            "and run your first demonstration."
        )

        return

    data = pd.DataFrame(history)

    a, b, c = st.columns(3)

    a.metric("TOTAL TESTS", len(data))

    b.metric(
        "ANOMALIES DETECTED",
        int((data["AI Result"] == "Anomaly").sum())
    )

    c.metric(
        "NORMAL RESULTS",
        int((data["AI Result"] == "Normal").sum())
    )

    st.divider()

    st.markdown("### Recorded test results")

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Test comparison")

    chart_data = data.reset_index().rename(
        columns={"index": "Test Number"}
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(

        x=chart_data["Test Number"] + 1,

        y=chart_data["RPM"],

        mode="lines+markers",

        name="RPM",

        line=dict(color="#55D8F5", width=2)

    ))

    fig.update_layout(

        title="Rotational speed across recorded tests",

        paper_bgcolor="#101C2D",

        plot_bgcolor="#101C2D",

        font=dict(color="#DDEEFF"),

        xaxis=dict(
            title="Test number",
            gridcolor="#203751"
        ),

        yaxis=dict(
            title="RPM",
            gridcolor="#203751"
        ),

        height=330

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    csv = data.to_csv(index=False).encode("utf-8")

    st.download_button(

        "DOWNLOAD TEST RECORDS (CSV)",

        data=csv,

        file_name="aerosense_test_history.csv",

        mime="text/csv",

        use_container_width=True

    )

    if st.button("CLEAR TEST HISTORY"):

        st.session_state.history = []

        st.session_state.last_test = None

        st.rerun()


# =========================================================
# PAGE 5: SYSTEM ARCHITECTURE
# =========================================================

def system_architecture():

    st.markdown(
        '<div class="section-label">ENGINEERING OVERVIEW / 05</div>',
        unsafe_allow_html=True
    )

    st.title("System Architecture")

    st.caption("The laptop reads the Arduino over USB serial and securely relays DHT11 readings to Supabase. The deployed dashboard retrieves the latest cloud reading.")

    st.write(
        "AEROSENSE combines mechanical hardware, electronic "
        "measurements, data transmission and machine learning."
    )

    architecture_components = [

        (
            "01",
            "PHYSICAL ENGINE MODEL",
            "Miniature turbofan-inspired casing, fan, DC motor, "
            "switch and battery."
        ),

        (
            "02",
            "SENSOR LAYER",
            "Live ambient temperature and humidity from the DHT11. "
            "RPM and vibration remain simulated."
        ),

        (
            "03",
            "CONTROLLER",
            "Collects sensor readings and prepares the data "
            "for transmission."
        ),

        (
            "04",
            "DATA COMMUNICATION",
            "The laptop sends readings securely to Supabase, "
            "then the deployed dashboard retrieves them."
        ),

        (
            "05",
            "AI ANALYSIS",
            "Isolation Forest analyses measurement patterns "
            "and identifies unusual behaviour."
        ),

        (
            "06",
            "MONITORING DASHBOARD",
            "Displays telemetry, AI results, explanations "
            "and recorded tests."
        )

    ]

    for number, title, description in architecture_components:

        st.markdown(f"""

        <div class="panel" style="margin-bottom:10px;">

            <span style="color:#60DDF8;font-family:Orbitron;">
            {number}
            </span>

            <strong style="margin-left:15px;">
            {title}
            </strong>

            <p class="muted" style="margin-top:10px;">
            {description}
            </p>

        </div>

        """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Technology integration")

    technologies = pd.DataFrame({

        "Technology": [

            "Mechanical engineering",

            "Electronics",

            "IoT / Connectivity",

            "Machine learning",

            "Data visualisation"

        ],

        "Role": [

            "Physical engine demonstrator",

            "Sensors and controller",

            "Measurement transmission",

            "Anomaly detection",

            "Monitoring and reporting"

        ]

    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "The Arduino Nano sends live DHT11 ambient temperature and humidity "
        "to the laptop over USB serial. The laptop relays those readings to Supabase "
        "for the deployed dashboard. RPM and vibration are still demonstration data; "
        "the DHT11 is not an engine-internal temperature sensor."
    )


# =========================================================
# PAGE 6: 3D ENGINE LAB
# =========================================================

def engine_3d_lab():

    st.markdown(
        '<div class="section-label">INTERACTIVE ENGINE VISUALISATION / 06</div>',
        unsafe_allow_html=True
    )

    st.title("3D Engine Laboratory")

    st.caption(
        "Explore two turbofan models in an interactive 3D environment."
    )

    st.markdown("""
    <div class="panel">
        <span style="color:#60DDF8;font-weight:700;">
        INTERACTIVE VIEWER
        </span>
        <br><br>
        Drag your mouse to rotate the engine.
        Scroll to zoom in and out.
        Each viewer has independent camera controls.
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # ENGINE ONE

    st.markdown("## ENGINE 01")

    st.caption("ENGINE-X · ASSEMBLED MODEL")

    render_engine(
        "engine_x.glb",
        "Engine-X Turbofan"
    )

    st.write("")

    st.divider()

    # ENGINE TWO

    st.markdown("## ENGINE 02")

    st.caption("GRAB3D · INTERNAL CUTAWAY")

    render_engine(
        "grab3d.glb",
        "Grab3D Turbofan"
    )

    st.divider()

    st.markdown("### ENGINE VISUALISATION")

    st.info(
        "Both models can be independently rotated and zoomed. "
        "Embedded animations will play when available. "
        "Separate fan control depends on the model's animation structure."
    )

    st.caption(
        "These are visual 3D models. Their movement does not control "
        "the physical engine or represent live sensor measurements."
    )


# =========================================================
# APPLICATION ROUTER
# =========================================================

if not st.session_state.entered:

    welcome_screen()

else:

    render_sidebar()

    page = st.session_state.page

    if page == "Mission Control":

        mission_control()

    elif page == "Engine Intelligence":

        engine_intelligence()

    elif page == "Test Laboratory":

        test_laboratory()

    elif page == "Performance History":

        performance_history()

    elif page == "System Architecture":

        system_architecture()

    elif page == "3D Engine Lab":

        engine_3d_lab()
