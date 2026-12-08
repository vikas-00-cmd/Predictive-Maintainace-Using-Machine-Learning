"""Streamlit Dashboard for Hierarchical Motor Fault Prediction & Maintenance Advisor."""

import base64
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from predictor import DATASHEET, engineer_features, parse_sensor_stream, predict_hierarchical

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "motor_fault_model_hierarchical.joblib"
DATASET_PATH = BASE_DIR / "hierarchical_motor_fault_dataset.csv"
FLOWCHART_PATH = BASE_DIR / "AIPM_ml_model_flow_chart.png"
GROQ_MODEL = "qwen/qwen3.8-27b"

ADVISOR_PROMPT = """You are a motor maintenance expert. Analyze the motor image (if provided) and prediction data below.
Provide:
1. What this motor condition/fault means in simple terms
2. Urgency level (Low / Medium / High / Critical)
3. Immediate actions to take
4. Recommended maintenance schedule
5. Preventive measures for the future

Prediction Data:
{json_data}"""

st.set_page_config(
    page_title="Motor fault predictor",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
)


@st.cache_resource
def load_model(path: Path) -> dict:
    """Load the serialized hierarchical Random Forest bundle once per server."""
    return joblib.load(path)


@st.cache_data
def load_dataset(path: Path) -> pd.DataFrame:
    """Load the reference motor fault dataset."""
    return pd.read_csv(path)


def get_api_key(override_key: str) -> str:
    """Resolve Gemini API key from user override, Streamlit secrets, or env."""
    if override_key.strip():
        return override_key.strip()
    try:
        secret_val = st.secrets.get("MY_API_KEY", "")
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return os.environ.get("MY_API_KEY", "")


def condition_badge(condition: str) -> None:
    """Render a color-coded status badge for motor condition."""
    if condition == "Healthy":
        st.badge("Healthy", icon=":material/check_circle:", color="green")
    elif condition == "Warning":
        st.badge("Warning", icon=":material/warning:", color="orange")
    else:
        st.badge("Fault", icon=":material/error:", color="red")


def render_prediction_results(pred: dict, vib: float, curr: float, temp: float) -> None:
    """Display KPI metrics, status badge, and probability breakdown charts."""
    with st.container(border=True):
        header_cols = st.columns([3, 1], vertical_alignment="center")
        with header_cols[0]:
            st.subheader("Diagnosis result")
            st.caption(
                f"Evaluated reading: Vibration {vib:.2f} mm/s · Current {curr:.2f} A · Temperature {temp:.2f} °C"
            )
        with header_cols[1]:
            with st.container(horizontal_alignment="right"):
                condition_badge(pred["motor_condition"])

        with st.container(horizontal=True):
            st.metric("Motor condition", pred["motor_condition"], border=True)
            st.metric(
                "Condition confidence",
                f"{pred['condition_confidence'] * 100:.1f}%",
                border=True,
            )
            st.metric(
                "Fault type",
                pred["fault_type"] if pred["fault_type"] else "None",
                border=True,
            )
            st.metric(
                "Fault confidence",
                f"{pred['fault_confidence'] * 100:.1f}%"
                if pred["fault_confidence"] is not None
                else "N/A",
                border=True,
            )

    chart_cols = st.columns(2)
    with chart_cols[0]:
        with st.container(border=True):
            st.markdown("**Condition probabilities**")
            cond_df = pd.DataFrame(
                {
                    "Condition": list(pred["all_condition_probs"].keys()),
                    "Probability": list(pred["all_condition_probs"].values()),
                }
            )
            st.bar_chart(cond_df, x="Condition", y="Probability", height=240)

    with chart_cols[1]:
        with st.container(border=True):
            st.markdown("**Fault type probabilities**")
            if pred["all_fault_probs"]:
                fault_df = pd.DataFrame(
                    {
                        "Fault type": list(pred["all_fault_probs"].keys()),
                        "Probability": list(pred["all_fault_probs"].values()),
                    }
                )
                st.bar_chart(fault_df, x="Fault type", y="Probability", height=240)
            else:
                st.caption("Fault classification runs only when condition is Fault.")


if not MODEL_PATH.exists():
    st.error(f"Model file not found at `{MODEL_PATH.name}`.")
    st.stop()

model_data = load_model(MODEL_PATH)
datasheet = model_data.get("datasheet", DATASHEET)

with st.sidebar:
    st.markdown("### :material/settings: Motor specs")
    st.caption("Kirloskar 1.5 kW · ISO 10816-3 Group 2")
    st.markdown(
        f"- **Rated current:** {datasheet.get('rated_current_a', 3.10):.2f} A\n"
        f"- **Thermal limit:** {datasheet.get('max_thermal_limit_c', 120.0):.0f} °C\n"
        f"- **Healthy vib:** ≤ {datasheet.get('vib_healthy_max', 2.8):.1f} mm/s\n"
        f"- **Warning vib:** ≤ {datasheet.get('vib_warning_max', 4.5):.1f} mm/s\n"
        f"- **Healthy temp:** ≤ {datasheet.get('temp_healthy_max', 65.0):.0f} °C"
    )
    st.markdown("### :material/key: Groq API key")
    api_key_override = st.text_input(
        "Optional override (uses `MY_API_KEY` secret by default)",
        type="password",
        placeholder="Configured via Streamlit secrets",
    )

st.title("Hierarchical motor fault predictor")
st.caption("Two-stage Random Forest diagnostics and Qwen 3.8 27B maintenance advisor for 3-sensor motor telemetry.")

tab_predict, tab_advisor, tab_insights = st.tabs(
    [
        ":material/analytics: Predict & diagnose",
        ":material/build: AI maintenance advisor",
        ":material/bar_chart: Dataset & model insights",
    ]
)

with tab_predict:
    mode = st.segmented_control(
        "Input mode",
        ["Single reading", "Multi-reading stream", "Batch CSV"],
        default="Single reading",
    )

    if mode == "Single reading":
        with st.form("single_reading_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                vib = st.number_input(
                    "Vibration (mm/s, MPU6050)",
                    min_value=0.0,
                    max_value=50.0,
                    value=6.4,
                    step=0.1,
                )
            with c2:
                curr = st.number_input(
                    "Current (A, ACS712)",
                    min_value=0.0,
                    max_value=50.0,
                    value=3.9,
                    step=0.1,
                )
            with c3:
                temp = st.number_input(
                    "Temperature (°C, MLX90640)",
                    min_value=0.0,
                    max_value=200.0,
                    value=72.0,
                    step=0.5,
                )
            submitted = st.form_submit_button(
                "Run diagnosis",
                type="primary",
                icon=":material/play_arrow:",
            )

        if submitted or "last_prediction" not in st.session_state:
            sample_df = pd.DataFrame(
                [{"Vibration_mm_s": vib, "Current_A": curr, "Motor_Temp_C": temp}]
            )
            feats = engineer_features(sample_df, datasheet)
            pred = predict_hierarchical(model_data, feats)[0]
            st.session_state["last_prediction"] = {
                "vibration_mm_s": round(vib, 2),
                "current_A": round(curr, 2),
                "temperature_C": round(temp, 2),
                "motor_condition": pred["motor_condition"],
                "condition_confidence": pred["condition_confidence"],
                "fault_type": pred["fault_type"],
                "fault_confidence": pred["fault_confidence"],
            }
            st.session_state["last_full_pred"] = pred
            st.session_state["last_inputs"] = (vib, curr, temp)

        render_prediction_results(
            st.session_state["last_full_pred"],
            *st.session_state["last_inputs"],
        )

    elif mode == "Multi-reading stream":
        with st.form("stream_form"):
            raw_stream = st.text_area(
                "Paste sensor triples (vibration current temperature)",
                value="1.8 2.9 52.0  2.1 3.0 54.0  6.4 3.9 72.0",
                height=110,
                help="Groups of 3 numbers in order: Vibration (mm/s), Current (A), Temperature (°C). Up to the last 10 complete samples are averaged.",
            )
            submitted_stream = st.form_submit_button(
                "Average & diagnose",
                type="primary",
                icon=":material/play_arrow:",
            )

        if submitted_stream:
            try:
                samples, dropped = parse_sensor_stream(raw_stream, max_samples=10)
            except ValueError:
                st.error("Please enter only numeric values separated by spaces or commas.")
                samples = []
                dropped = 0

            if not samples:
                st.warning("Need at least 3 numeric values (vibration, current, temperature).")
            else:
                if dropped:
                    st.caption(f"Dropped first {dropped} value(s) to keep complete 3-sensor groups.")
                avg_vib = round(float(np.mean([s["Vibration_mm_s"] for s in samples])), 2)
                avg_curr = round(float(np.mean([s["Current_A"] for s in samples])), 2)
                avg_temp = round(float(np.mean([s["Motor_Temp_C"] for s in samples])), 2)
                avg_df = pd.DataFrame(
                    [{"Vibration_mm_s": avg_vib, "Current_A": avg_curr, "Motor_Temp_C": avg_temp}]
                )
                feats = engineer_features(avg_df, datasheet)
                pred = predict_hierarchical(model_data, feats)[0]
                st.session_state["last_prediction"] = {
                    "vibration_mm_s": avg_vib,
                    "current_A": avg_curr,
                    "temperature_C": avg_temp,
                    "motor_condition": pred["motor_condition"],
                    "condition_confidence": pred["condition_confidence"],
                    "fault_type": pred["fault_type"],
                    "fault_confidence": pred["fault_confidence"],
                }
                st.session_state["last_full_pred"] = pred
                st.session_state["last_inputs"] = (avg_vib, avg_curr, avg_temp)
                st.caption(f"Averaged {len(samples)} sample(s).")
                render_prediction_results(pred, avg_vib, avg_curr, avg_temp)

    else:
        uploaded_csv = st.file_uploader(
            "Upload CSV with columns: Motor_Temp_C, Vibration_mm_s, Current_A",
            type=["csv"],
        )
        if uploaded_csv is not None:
            batch_df = pd.read_csv(uploaded_csv)
            needed = ["Motor_Temp_C", "Vibration_mm_s", "Current_A"]
            if not all(col in batch_df.columns for col in needed):
                st.error(f"CSV must contain columns: {', '.join(needed)}")
            else:
                feats = engineer_features(batch_df[needed], datasheet)
                batch_preds = predict_hierarchical(model_data, feats)
                out_df = batch_df.copy()
                out_df["Motor_Condition"] = [p["motor_condition"] for p in batch_preds]
                out_df["Condition_Confidence"] = [p["condition_confidence"] for p in batch_preds]
                out_df["Fault_Type"] = [p["fault_type"] or "None" for p in batch_preds]
                out_df["Fault_Confidence"] = [p["fault_confidence"] for p in batch_preds]

                st.dataframe(out_df, width="stretch", hide_index=True)
                st.download_button(
                    "Download predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="motor_predictions.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

with tab_advisor:
    st.subheader("AI maintenance advisor")
    st.caption(f"Powered by Groq (`{GROQ_MODEL}` · multimodal)")
    active_pred = st.session_state.get("last_prediction")
    if active_pred is None:
        st.caption("Run a prediction in the first tab to populate telemetry data.")
    else:
        with st.expander("Current prediction payload", expanded=False):
            st.json(active_pred)

        uploaded_img = st.file_uploader(
            "Optional motor image (for visual inspection)",
            type=["png", "jpg", "jpeg"],
        )
        if uploaded_img is not None:
            st.image(uploaded_img, caption="Uploaded motor image", width=320)

        resolved_key = get_api_key(api_key_override)
        if not resolved_key:
            st.warning(
                "No `MY_API_KEY` found in Streamlit secrets or sidebar override. Add `MY_API_KEY` in Streamlit Community Cloud Secrets or enter it in the sidebar."
            )

        if st.button(
            "Generate maintenance report",
            type="primary",
            icon=":material/auto_awesome:",
            disabled=not bool(resolved_key),
        ):
            try:
                from groq import Groq

                client = Groq(api_key=resolved_key)
                prompt_text = ADVISOR_PROMPT.format(json_data=json.dumps(active_pred, indent=2))
                content_parts: list = [{"type": "text", "text": prompt_text}]

                if uploaded_img is not None:
                    img = Image.open(uploaded_img).convert("RGB")
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=85)
                    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                    content_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        }
                    )

                with st.spinner(f"Analyzing telemetry with {GROQ_MODEL}..."):
                    completion = client.chat.completions.create(
                        model=GROQ_MODEL,
                        messages=[{"role": "user", "content": content_parts}],
                        reasoning_effort="none",
                    )
                report_text = completion.choices[0].message.content
                with st.container(border=True):
                    st.markdown(report_text)
            except Exception as exc:
                st.error(f"Groq request failed: {exc}")

with tab_insights:
    if DATASET_PATH.exists():
        df_ref = load_dataset(DATASET_PATH)
        with st.container(horizontal=True):
            st.metric("Dataset rows", f"{len(df_ref):,}", border=True)
            st.metric(
                "Fault samples",
                f"{int((df_ref['Motor_Condition'] == 'Fault').sum()):,}",
                border=True,
            )
            st.metric(
                "Warning samples",
                f"{int((df_ref['Motor_Condition'] == 'Warning').sum()):,}",
                border=True,
            )
            st.metric(
                "Healthy samples",
                f"{int((df_ref['Motor_Condition'] == 'Healthy').sum()):,}",
                border=True,
            )

        c_left, c_right = st.columns(2)
        with c_left:
            with st.container(border=True):
                st.markdown("**Condition distribution**")
                cond_counts = (
                    df_ref["Motor_Condition"].value_counts().rename_axis("Condition").reset_index(name="Count")
                )
                st.bar_chart(cond_counts, x="Condition", y="Count", height=260)

        with c_right:
            with st.container(border=True):
                st.markdown("**Fault type distribution**")
                fault_only = df_ref[df_ref["Fault_Type"] != "None"]
                fault_counts = (
                    fault_only["Fault_Type"].value_counts().rename_axis("Fault type").reset_index(name="Count")
                )
                st.bar_chart(fault_counts, x="Fault type", y="Count", height=260)

        with st.container(border=True):
            st.markdown("**Sample telemetry records**")
            st.dataframe(df_ref.head(100), width="stretch", hide_index=True)

    if FLOWCHART_PATH.exists():
        with st.container(border=True):
            st.markdown("**Hierarchical ML pipeline architecture**")
            st.image(str(FLOWCHART_PATH), width="stretch")
