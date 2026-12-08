# AI-Driven Predictive Maintenance & Diagnostic System for Kirloskar 1.5 kW Motors

**Live Streamlit App:** [https://predictive-maintainace-using-machine-learning.streamlit.app/](https://predictive-maintainace-using-machine-learning.streamlit.app/)

An end-to-end industrial predictive maintenance and automated diagnostic system built specifically for the **Kirloskar 1.5 kW 3-Phase Induction Motor**. This repository combines physics-grounded telemetry generation, hierarchical machine learning models, an interactive Streamlit dashboard, automated PDF reporting, and a multimodal Generative AI maintenance advisor powered by **Groq (`qwen/qwen3.8-27b`)**.

---

## 📌 Project Overview

This system monitors three primary telemetry parameters—**Temperature**, **Vibration**, and **Current**—to detect anomaly severity and pinpoint specific root-cause motor faults before catastrophic failures occur. Grounded in ISO 10816 vibration standards and original Kirloskar motor manufacturer specifications, it provides automated risk categorization, diagnostic visual analytics, and natural-language corrective maintenance guidance.

---

## 🚀 Key Features

* **Physics-Grounded Data Generation**: Synthesizes multi-channel motor telemetry using real physical baseline constants (e.g., rated current, thermal limits, vibration severity zones).


* **Hierarchical Machine Learning Architecture**:
* **Level 1 Classifier**: Evaluates motor operational health state (*Healthy*, *Warning*, *Fault*).


* **Level 2 Classifier**: Identifies specific underlying fault mechanisms when Level 1 flags an operational anomaly (*Bearing Wear*, *Imbalance*, *Misalignment*, *Rotor Bar Fault*, *Overload*, *Overheating*).




* **Automated Feature Engineering**: Generates 15+ domain-specific derived features, including interaction terms, threshold flags, and normalized electrical/thermal ratios.


* **Automated Report Generation**: Produces multi-page PDF diagnostic reports containing health state distributions, feature importance breakdowns, confusion matrices, and maintenance roadmaps.


* **GenAI Maintenance Advisor**: Leverages the `groq` SDK (`qwen/qwen3.8-27b` multimodal) to process live telemetry JSON data and optional thermal/physical motor images to generate immediate corrective actions and urgency ratings.



---

## 📁 Repository Structure

| File Name | Category | Description |
| --- | --- | --- |
| **`streamlit_app.py`** | Web Dashboard | Interactive Streamlit app for single/stream/batch CSV prediction, Groq AI advisor, and dataset insights. |
| **`predictor.py`** | Inference Module | Shared feature engineering and two-stage hierarchical prediction helpers. |
| **`requirements.txt`** | Dependencies | Minimal runtime dependencies for local and Streamlit Community Cloud deployment. |
| **`dataset_generator_hierarchical.py`** | Data Generation | Synthesizes physical sensor telemetry based on Kirloskar specs and ISO 10816 standards. |
| **`Datasheet.pdf`** | Technical Reference | Ground-truth engineering datasheet for the Kirloskar 1.5 kW 3-Phase motor. |
| **`hierarchical_motor_fault_dataset.csv`** | Dataset | Synthesized historical sensor telemetry dataset with two-level labels. |
| **`ML_model_hierarchical.py`** | Machine Learning | Training pipeline for feature extraction, model fitting, validation, and PDF report generation. |
| **`motor_fault_model_hierarchical.joblib`** | Model Artifact | Compressed model bundle (`scikit-learn 1.9.0`) storing fitted Random Forest classifiers, encoders, and threshold metadata. |
| **`Model_Training_Report_final.pdf`** | Diagnostic Report | Multi-page executive and engineering report produced after model evaluation. |
| **`ml_model.json`** | Data Payload | Standardized JSON payload containing inference results for downstream AI advisor consumption. |
| **`motor_advisor.py`** | GenAI Advisor | Generative AI advisor script using Groq (`qwen/qwen3.8-27b`) for root-cause diagnosis and maintenance advice. |

---

## ⚙️ Hardware & Operating Specifications

The telemetry generation and ML model feature limits are directly derived from the official Kirloskar datasheet:

* **Motor Model**: Kirloskar 1.5 kW (2.0 HP) 3-Phase Induction Motor


* **Rated Voltage**: 415 V (± 10%)


* **Full Load Current (FLA)**: 3.13 A


* **Synchronous / Full Load Speed**: 3000 RPM / 2840 RPM


* **Enclosure / Bearing Types**: IP55 / 6205ZZ (Drive End), 6204ZZ (Non-Drive End)


* **Maximum Thermal Operating Limit**: 120°C


* **Vibration Standard**: ISO 10816-3 Group 2 Industrial Machinery



---

## 🛠️ Installation & Setup

### 1. Prerequisites

Ensure you have Python 3.10+ installed, then install the project dependencies:

```bash
pip install -r requirements.txt
```

### 2. Set Up Groq API Key (for GenAI Advisor)

Create `.streamlit/secrets.toml` (gitignored) from `.streamlit/secrets.toml.example` and add your **Groq API key**:

```toml
MY_API_KEY = "your_groq_api_key_here"
```

Alternatively, export `MY_API_KEY` as an environment variable (or enter it directly in the Streamlit sidebar):

```bash
# On Linux/macOS
export MY_API_KEY="your_groq_api_key_here"

# On Windows (PowerShell)
$env:MY_API_KEY="your_groq_api_key_here"
```

---

## 🌐 Running & Deploying with Streamlit

### Run Locally

```bash
streamlit run streamlit_app.py
```

The app includes three tabs:
1. **Predict & diagnose** — Single reading, multi-reading stream averaging, or batch CSV upload (`Motor_Temp_C`, `Vibration_mm_s`, `Current_A`).
2. **AI maintenance advisor** — Sends the latest prediction JSON (and optional motor image) to Groq (`qwen/qwen3.8-27b`).
3. **Dataset & model insights** — Visualizes condition/fault distributions and the ML pipeline architecture.

### Deploy to Streamlit Community Cloud

1. Push your repository to GitHub (ensure `streamlit_app.py`, `predictor.py`, `requirements.txt`, and `motor_fault_model_hierarchical.joblib` are committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **Create app**.
3. Select the repository (`vikas-00-cmd/Predictive-Maintainace-Using-Machine-Learning`), branch `main`, and set **Main file path** to `streamlit_app.py`.
4. Open **Advanced settings → Secrets** (or **App settings → Secrets** after deployment) and add:
   ```toml
   MY_API_KEY = "your_groq_api_key_here"
   ```
5. Click **Deploy**. Live deployment: [https://predictive-maintainace-using-machine-learning.streamlit.app/](https://predictive-maintainace-using-machine-learning.streamlit.app/)

---

## 🔄 Execution Workflow

Follow these steps to run the complete predictive maintenance pipeline:

### Step 1: Generate Telemetry Dataset

Creates the physical sensor dataset (`hierarchical_motor_fault_dataset.csv`) using rule-based motor parameters.

```bash
python dataset_generator_hierarchical.py

```

### Step 2: Train Machine Learning Models & Generate PDF Report

Processes telemetry, engineers derived features, trains the Level 1 and Level 2 Random Forest classifiers, saves the binary artifact (`motor_fault_model_hierarchical.pkl`), simulates real-time ESP32 edge predictions, updates `ml_model.json`, and exports the diagnostic PDF report.

```bash
python ML_model_hierarchical.py

```

### Step 3: Run GenAI Maintenance Advisor

Infers root-cause diagnosis from `ml_model.json` (and optional physical inspection images like `image.jpg`), outputting actionable maintenance recommendations.

```bash
python motor_advisor.py

```

---

## 🧠 Model Architecture & Methodology

```
                   ┌──────────────────────────────────┐
                   │     Raw Telemetry Ingestion      │
                   │ (Temp: °C, Vib: mm/s, Curr: A)   │
                   └────────────────┘─────────────────┘
                                    │
                                    ▼
                   ┌──────────────────────────────────┐
                   │       Feature Engineering        │
                   │ (15+ derived ratios & flags)     │
                   └────────────────┘─────────────────┘
                                    │
                                    ▼
                   ┌──────────────────────────────────┐
                   │    Level 1 RF Classifier         │
                   │ (Healthy / Warning / Fault)      │
                   └────────────────┬─────────────────┘
                                    │
                         [If State == "Fault"]
                                    │
                                    ▼
                   ┌──────────────────────────────────┐
                   │    Level 2 RF Classifier         │
                   │    (Specific Fault Type)         │
                   └────────────────┬─────────────────┘
                                    │
                                    ▼
                   ┌──────────────────────────────────┐
                   │   JSON Payload & GenAI Advisor   │
                   │  (Groq Qwen 3.8 27B Insights)    │
                   └──────────────────────────────────┘

```

* **Level 1 Classification**: Filters out normal operational noise and identifies early-stage degradation (`Warning`) or critical operating state (`Fault`).


* **Level 2 Classification**: Triggers upon a `Fault` classification to differentiate between electrical overload, thermal breakdown, mechanical misalignment, rotor bar cracks, or bearing failure.


* **Generative AI Diagnostics**: Ingests JSON predictions and output metrics to generate prioritized corrective action plans, required tooling checklists, and urgency ratings.
