"""Shared feature engineering and hierarchical motor fault inference."""

import numpy as np
import pandas as pd

DATASHEET = {
    "rated_current_a": 3.10,
    "max_thermal_limit_c": 120.0,
    "vib_healthy_max": 2.8,
    "vib_warning_max": 4.5,
    "curr_healthy_max": 3.10 * 1.10,
    "curr_warning_max": 3.10 * 1.30,
    "temp_healthy_max": 65.0,
    "temp_warning_max": 85.0,
}


def engineer_features(df: pd.DataFrame, datasheet: dict | None = None) -> pd.DataFrame:
    """Build the 15 datasheet-grounded features expected by the hierarchical models."""
    ds = {**DATASHEET, **(datasheet or {})}
    features = pd.DataFrame(index=df.index)
    features["temp"] = df["Motor_Temp_C"]
    features["vibration"] = df["Vibration_mm_s"]
    features["current"] = df["Current_A"]
    features["temp_ratio"] = df["Motor_Temp_C"] / ds["max_thermal_limit_c"]
    features["vib_ratio"] = df["Vibration_mm_s"] / ds["vib_healthy_max"]
    features["curr_ratio"] = df["Current_A"] / ds["rated_current_a"]
    features["temp_warning_flag"] = (df["Motor_Temp_C"] > ds["temp_healthy_max"]).astype(int)
    features["temp_fault_flag"] = (df["Motor_Temp_C"] > ds["temp_warning_max"]).astype(int)
    features["vib_warning_flag"] = (df["Vibration_mm_s"] > ds["vib_healthy_max"]).astype(int)
    features["vib_fault_flag"] = (df["Vibration_mm_s"] > ds["vib_warning_max"]).astype(int)
    features["curr_warning_flag"] = (df["Current_A"] > ds["curr_healthy_max"]).astype(int)
    features["curr_fault_flag"] = (df["Current_A"] > ds["curr_warning_max"]).astype(int)
    features["temp_x_vib"] = features["temp_ratio"] * features["vib_ratio"]
    features["curr_x_vib"] = features["curr_ratio"] * features["vib_ratio"]
    features["temp_x_curr"] = features["temp_ratio"] * features["curr_ratio"]
    return features


def predict_hierarchical(model_data: dict, feature_df: pd.DataFrame) -> list[dict]:
    """Run two-stage hierarchical prediction (Condition -> Fault Type if Fault)."""
    condition_model = model_data["condition_model"]
    fault_model = model_data["fault_model"]
    condition_encoder = model_data["condition_encoder"]
    fault_encoder = model_data["fault_encoder"]

    condition_pred = condition_model.predict(feature_df)
    condition_proba = condition_model.predict_proba(feature_df)
    condition_labels = condition_encoder.classes_

    fault_pred = fault_model.predict(feature_df)
    fault_proba = fault_model.predict_proba(feature_df)
    fault_labels = fault_encoder.classes_

    results = []
    for i in range(len(feature_df)):
        cond = str(condition_labels[condition_pred[i]])
        cond_conf = float(np.max(condition_proba[i]))
        cond_probs = {
            str(label): round(float(condition_proba[i][j]), 4)
            for j, label in enumerate(condition_labels)
        }

        if cond == "Fault":
            fault = str(fault_labels[fault_pred[i]])
            fault_conf = float(np.max(fault_proba[i]))
            fault_probs = {
                str(label): round(float(fault_proba[i][j]), 4)
                for j, label in enumerate(fault_labels)
            }
        else:
            fault = None
            fault_conf = None
            fault_probs = None

        results.append(
            {
                "motor_condition": cond,
                "condition_confidence": round(cond_conf, 4),
                "fault_type": fault,
                "fault_confidence": round(fault_conf, 4) if fault_conf is not None else None,
                "all_condition_probs": cond_probs,
                "all_fault_probs": fault_probs,
            }
        )
    return results


def parse_sensor_stream(raw_text: str, max_samples: int = 10) -> tuple[list[dict], int]:
    """Parse space/comma/newline-separated (vib, curr, temp) triples from the end."""
    tokens = raw_text.replace(",", " ").split()
    nums = [float(t) for t in tokens]
    num_complete = len(nums) // 3
    if num_complete == 0:
        return [], len(nums)

    start_idx = len(nums) - (num_complete * 3)
    samples = []
    for i in range(start_idx, len(nums), 3):
        samples.append(
            {
                "Vibration_mm_s": nums[i],
                "Current_A": nums[i + 1],
                "Motor_Temp_C": nums[i + 2],
            }
        )
    if len(samples) > max_samples:
        samples = samples[-max_samples:]
    return samples, start_idx
