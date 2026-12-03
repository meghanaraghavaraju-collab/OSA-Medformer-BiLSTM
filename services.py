import io
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure


SIGNAL_CHANNEL_ALIASES: Dict[str, Tuple[str, str, str]] = {
    "ecg": ("ECG", "mV", "#2f766d"),
    "ekg": ("ECG", "mV", "#2f766d"),
    "ecg_mv": ("ECG", "mV", "#2f766d"),
    "ecg_signal": ("ECG", "mV", "#2f766d"),
    "eeg": ("EEG", "µV", "#3b6e8c"),
    "eeg_uv": ("EEG", "µV", "#3b6e8c"),
    "eeg_c3": ("EEG", "µV", "#3b6e8c"),
    "eeg_c4": ("EEG", "µV", "#3b6e8c"),
    "eeg_signal": ("EEG", "µV", "#3b6e8c"),
    "spo2": ("SpO2", "%", "#c0564b"),
    "spo2_pct": ("SpO2", "%", "#c0564b"),
    "oxygen_saturation": ("SpO2", "%", "#c0564b"),
    "sao2": ("SpO2", "%", "#c0564b"),
    "respiratory": ("Respiratory", "a.u.", "#7d6b3c"),
    "resp": ("Respiratory", "a.u.", "#7d6b3c"),
    "airflow": ("Respiratory", "a.u.", "#7d6b3c"),
    "nasal_airflow": ("Respiratory", "a.u.", "#7d6b3c"),
    "thoracic": ("Respiratory", "a.u.", "#7d6b3c"),
    "respiration": ("Respiratory", "a.u.", "#7d6b3c"),
}

TIME_COLUMN_ALIASES = ("time_sec", "time", "timestamp_sec", "seconds", "sec", "sample", "index")


def classify_ahi_details(ahi: Optional[float]) -> Optional[Dict[str, str]]:
    """Return structured AASM AHI severity classification separate from model output."""
    if ahi is None:
        return None
    val = float(ahi)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Clinical AHI must be a finite non-negative number, got {ahi!r}.")
    if val < 5.0:
        return {"tier": "Normal", "label": "Normal (<5)", "range": "< 5.0 events/hr"}
    if val < 15.0:
        return {"tier": "Mild", "label": "Mild (5-14.9)", "range": "5.0 - 14.9 events/hr"}
    if val < 30.0:
        return {"tier": "Moderate", "label": "Moderate (15-29.9)", "range": "15.0 - 29.9 events/hr"}
    return {"tier": "Severe", "label": "Severe (>=30)", "range": ">= 30.0 events/hr"}


def _encode_for_attribution(value: Any, encoder: Any, column: str) -> int:
    raw = str(value).strip()
    classes = list(encoder.classes_)
    if raw in classes:
        return int(encoder.transform([raw])[0])
    value_lower = raw.lower()
    for cls in classes:
        if str(cls).strip().lower() == value_lower:
            return int(encoder.transform([cls])[0])
    if column == "sex":
        for group in (["male", "m", "man"], ["female", "f", "woman"]):
            if value_lower in group:
                for cls in classes:
                    if str(cls).strip().lower() in group:
                        return int(encoder.transform([cls])[0])
    if column == "cheyne_stokes_present":
        for group in (["yes", "y", "true", "1", "present"], ["no", "n", "false", "0", "absent"]):
            if value_lower in group:
                for cls in classes:
                    if str(cls).strip().lower() in group:
                        return int(encoder.transform([cls])[0])
    raise ValueError(f"Invalid value for '{column}': {raw!r}")


def compute_feature_explanation(
    model_features: Dict[str, Any],
    bundle: Dict[str, Any],
    top_k: int = 12,
    steps: int = 32,
) -> Dict[str, Any]:
    """Compute Integrated Gradients feature attributions across the 55 model input features."""
    feature_columns: List[str] = bundle["feature_columns"]
    clinical_columns: List[str] = bundle["clinical_columns"]
    encoders: Dict[str, Any] = bundle["encoders"]
    imputer = bundle["imputer"]
    scaler = bundle["scaler"]
    model = bundle["model"]

    if len(feature_columns) != 55:
        raise ValueError(f"Expected 55 feature columns, found {len(feature_columns)}")

    overlap = set(feature_columns) & set(clinical_columns)
    if overlap:
        raise ValueError(f"Excluded clinical columns found in explanation features: {sorted(overlap)}")

    row_values: Dict[str, Any] = {}
    for col in feature_columns:
        if col not in model_features:
            raise ValueError(f"Missing model feature '{col}' for AI explanation.")
        val = model_features[col]
        if col in encoders:
            row_values[col] = _encode_for_attribution(val, encoders[col], col)
        else:
            row_values[col] = float(val)

    numeric_df = pd.DataFrame([row_values], columns=feature_columns).apply(pd.to_numeric, errors="coerce")
    imputed = imputer.transform(numeric_df)
    scaled = scaler.transform(imputed)

    x_tensor = torch.tensor(scaled, dtype=torch.float32)
    baseline = torch.zeros_like(x_tensor)  # 0 in StandardScaler space equals training-set mean

    # Trapezoidal Integrated Gradients from baseline (0) to patient vector (x_tensor)
    alphas = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32).view(-1, 1)
    interpolated = (baseline + alphas * (x_tensor - baseline)).clone().detach().requires_grad_(True)
    logits_path = model(interpolated)
    grads = torch.autograd.grad(logits_path.sum(), interpolated)[0]
    trapezoid_grads = (grads[:-1] + grads[1:]) * 0.5
    avg_grads = trapezoid_grads.mean(dim=0)
    attributions = ((x_tensor - baseline).squeeze(0) * avg_grads).detach().numpy()

    with torch.no_grad():
        patient_logit = float(model(x_tensor).squeeze().item())
        baseline_logit = float(model(baseline).squeeze().item())

    abs_total = float(np.sum(np.abs(attributions))) or 1.0
    items: List[Dict[str, Any]] = []
    for idx, col in enumerate(feature_columns):
        attr = float(attributions[idx])
        raw_display = model_features[col]
        items.append(
            {
                "feature": col,
                "raw_value": raw_display,
                "scaled_z": round(float(scaled[0, idx]), 4),
                "attribution": round(attr, 5),
                "abs_attribution": round(abs(attr), 5),
                "importance_pct": round((abs(attr) / abs_total) * 100.0, 2),
                "direction": "Increases OSA Risk" if attr >= 0.0 else "Supports Normal",
            }
        )

    items.sort(key=lambda item: item["abs_attribution"], reverse=True)
    attr_sum = float(np.sum(attributions))
    logit_delta = patient_logit - baseline_logit

    return {
        "method": "Integrated Gradients (55 Non-Diagnostic Features vs Training-Mean Baseline)",
        "feature_count": len(feature_columns),
        "baseline_logit": round(baseline_logit, 4),
        "patient_logit": round(patient_logit, 4),
        "logit_delta": round(logit_delta, 4),
        "attribution_sum": round(attr_sum, 4),
        "completeness_error": round(abs(logit_delta - attr_sum), 4),
        "top_features": items[:top_k],
        "all_features": items,
    }


def build_record_comparison(
    left_pred: Dict[str, Any],
    right_pred: Dict[str, Any],
    feature_columns: List[str],
    clinical_columns: List[str],
) -> Dict[str, Any]:
    """Compare two persisted MySQL prediction records side-by-side."""
    left_prob = float(left_pred.get("probability") or 0.0)
    right_prob = float(right_pred.get("probability") or 0.0)
    left_logit = float(left_pred.get("raw_logit") or 0.0)
    right_logit = float(right_pred.get("raw_logit") or 0.0)

    left_ahi = left_pred.get("ahi_tst")
    right_ahi = right_pred.get("ahi_tst")
    ahi_delta = (
        round(float(right_ahi) - float(left_ahi), 2)
        if left_ahi is not None and right_ahi is not None
        else None
    )

    left_mf = left_pred.get("model_features") or {}
    right_mf = right_pred.get("model_features") or {}
    phys_rows: List[Dict[str, Any]] = []
    categorical_rows: List[Dict[str, Any]] = []

    for col in feature_columns:
        lv = left_mf.get(col)
        rv = right_mf.get(col)
        if lv is None and rv is None:
            continue
        try:
            lnum = float(lv) if lv is not None else None
            rnum = float(rv) if rv is not None else None
        except (TypeError, ValueError):
            categorical_rows.append(
                {
                    "feature": col,
                    "left_value": lv if lv is not None else "-",
                    "right_value": rv if rv is not None else "-",
                    "changed": str(lv) != str(rv),
                }
            )
            continue

        delta = round(rnum - lnum, 4) if (lnum is not None and rnum is not None) else None
        phys_rows.append(
            {
                "feature": col,
                "left_value": round(lnum, 4) if lnum is not None else None,
                "right_value": round(rnum, 4) if rnum is not None else None,
                "delta": delta,
                "abs_delta": abs(delta) if delta is not None else 0.0,
            }
        )

    phys_rows.sort(key=lambda r: r["abs_delta"], reverse=True)

    left_cm = left_pred.get("clinical_metrics") or {}
    right_cm = right_pred.get("clinical_metrics") or {}
    clinical_rows: List[Dict[str, Any]] = []
    for col in clinical_columns:
        lv = left_cm.get(col)
        rv = right_cm.get(col)
        if lv is None and rv is None:
            continue
        lnum = float(lv) if lv is not None else None
        rnum = float(rv) if rv is not None else None
        delta = round(rnum - lnum, 4) if (lnum is not None and rnum is not None) else None
        clinical_rows.append(
            {
                "metric": col,
                "left_value": round(lnum, 4) if lnum is not None else None,
                "right_value": round(rnum, 4) if rnum is not None else None,
                "delta": delta,
            }
        )

    return {
        "left": left_pred,
        "right": right_pred,
        "summary": {
            "probability_delta": round(right_prob - left_prob, 2),
            "logit_delta": round(right_logit - left_logit, 4),
            "ahi_delta": ahi_delta,
            "prediction_changed": left_pred.get("prediction") != right_pred.get("prediction"),
        },
        "categorical_differences": categorical_rows,
        "physiological_differences": phys_rows,
        "clinical_differences": clinical_rows,
    }


def generate_patient_pdf_report(
    patient: Dict[str, Any],
    prediction: Optional[Dict[str, Any]],
    explanation: Optional[Dict[str, Any]],
    current_user: Dict[str, Any],
) -> bytes:
    """Generate a clean multi-page PDF report from actual MySQL patient & prediction records."""
    buf = io.BytesIO()
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    pred_label = (prediction or {}).get("prediction") or patient.get("prediction") or "Pending"
    prob_val = (prediction or {}).get("probability")
    if prob_val is None:
        prob_val = patient.get("probability")
    raw_logit = (prediction or {}).get("raw_logit")
    ahi_val = (prediction or {}).get("ahi_tst")
    if ahi_val is None:
        ahi_val = patient.get("clinical_ahi")
    ahi_sev = (prediction or {}).get("ahi_severity") or patient.get("ahi_severity") or "Not Provided"
    model_version = (prediction or {}).get("model_version") or patient.get("model_version") or "MedFormer-BiLSTM-55f"
    source_file = (prediction or {}).get("source_file") or patient.get("source_file") or "-"
    pred_time = (prediction or {}).get("created_at") or patient.get("updated_at") or "-"

    with PdfPages(buf) as pdf:
        # Page 1: Patient summary, Model Prediction, AHI Severity, Top AI Attributions, Disclaimer
        fig1 = Figure(figsize=(8.27, 11.69))
        ax1 = fig1.add_axes([0.07, 0.05, 0.86, 0.90])
        ax1.axis("off")

        y = 0.98
        ax1.text(0.0, y, "OSADetect — Patient Sleep Assessment Report", fontsize=16, fontweight="bold", color="#245f5a")
        y -= 0.025
        ax1.text(
            0.0,
            y,
            f"Generated: {generated_at}  |  Prepared by: {current_user.get('full_name', 'User')} ({current_user.get('role', 'Staff')})",
            fontsize=8.5,
            color="#607671",
        )
        y -= 0.015
        ax1.plot([0.0, 1.0], [y, y], color="#cfe0dd", linewidth=1.0)
        y -= 0.035

        # Patient Details
        ax1.text(0.0, y, "1. Patient Details", fontsize=11.5, fontweight="bold", color="#244b48")
        y -= 0.025
        patient_lines = [
            f"Patient ID: {patient.get('patient_id', '-')}      Name: {patient.get('patient_name', '-')}",
            f"Age: {patient.get('age', '-')}      Gender: {patient.get('gender', '-')}      Total Assessments: {patient.get('prediction_count', 0)}",
        ]
        for line in patient_lines:
            ax1.text(0.01, y, line, fontsize=9.5, color="#334b48")
            y -= 0.022

        y -= 0.015
        # Model Prediction
        ax1.text(0.0, y, "2. MedFormer-BiLSTM Prediction (55 Non-Diagnostic Features)", fontsize=11.5, fontweight="bold", color="#244b48")
        y -= 0.025
        prob_str = f"{prob_val}%" if prob_val is not None else "-"
        logit_str = f"{raw_logit:.4f}" if raw_logit is not None else "-"
        pred_lines = [
            f"Model Prediction: {pred_label}      OSA Probability: {prob_str}      Raw Logit: {logit_str}",
            f"Model Version: {model_version}      Source File: {source_file}",
            f"Assessment Timestamp: {pred_time}",
        ]
        for line in pred_lines:
            ax1.text(0.01, y, line, fontsize=9.5, color="#334b48")
            y -= 0.022

        y -= 0.015
        # AHI Classification
        ax1.text(0.0, y, "3. Clinical AHI Severity Classification (Separate from Model Inputs)", fontsize=11.5, fontweight="bold", color="#244b48")
        y -= 0.025
        ahi_str = f"{ahi_val} events/hr" if ahi_val is not None else "Not Provided"
        ax1.text(0.01, y, f"Clinical AHI (TST): {ahi_str}      AASM Severity Tier: {ahi_sev}", fontsize=9.5, color="#334b48")
        y -= 0.020
        ax1.text(
            0.01,
            y,
            "Tiers: Normal (<5), Mild (5-14.9), Moderate (15-29.9), Severe (>=30). Excluded from model inputs.",
            fontsize=8.2,
            color="#607671",
        )
        y -= 0.032

        # AI Feature Explanation
        ax1.text(0.0, y, "4. AI Prediction Explanation (Top Integrated Gradients Features)", fontsize=11.5, fontweight="bold", color="#244b48")
        y -= 0.024
        if explanation and explanation.get("top_features"):
            ax1.text(
                0.01,
                y,
                f"Method: {explanation['method']}  |  Baseline Logit: {explanation['baseline_logit']} -> Patient Logit: {explanation['patient_logit']}",
                fontsize=8.0,
                color="#607671",
            )
            y -= 0.024
            ax1.text(0.01, y, f"{'Feature':34s} {'Value':>10s} {'Attrib':>10s} {'Share':>8s}  Direction", fontsize=8.5, fontweight="bold", family="monospace", color="#244b48")
            y -= 0.018
            for item in explanation["top_features"][:10]:
                val_txt = str(item["raw_value"])[:10]
                line = f"{item['feature'][:33]:34s} {val_txt:>10s} {item['attribution']:+10.4f} {item['importance_pct']:7.2f}%  {item['direction']}"
                ax1.text(0.01, y, line, fontsize=8.0, family="monospace", color="#334b48")
                y -= 0.019
        else:
            ax1.text(0.01, y, "No 55-feature PSG prediction snapshot available for feature attribution.", fontsize=9.0, color="#607671")
            y -= 0.024

        # Disclaimer at bottom of Page 1
        ax1.text(
            0.0,
            0.06,
            "RESEARCH PROTOTYPE DISCLAIMER:\n"
            "This report is generated by a research and educational prototype trained on synthetic data\n"
            "(data/psg_dataset.csv, 55 non-diagnostic physiological features; 19 diagnostic AHI/RDI/apnea/\n"
            "hypopnea/desaturation columns excluded). This system is NOT clinically validated and must\n"
            "NOT be used as a substitute for professional clinical diagnosis or medical advice.",
            fontsize=8.2,
            color="#756f58",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fffdf5", edgecolor="#eee6c9"),
        )
        pdf.savefig(fig1)

        # Page 2: Available Physiological & Clinical Measurements
        model_features = (prediction or {}).get("model_features") or patient.get("model_features") or {}
        clinical_metrics = (prediction or {}).get("clinical_metrics") or patient.get("clinical_metrics") or {}
        if model_features or clinical_metrics:
            fig2 = Figure(figsize=(8.27, 11.69))
            ax2 = fig2.add_axes([0.07, 0.05, 0.86, 0.90])
            ax2.axis("off")

            y2 = 0.98
            ax2.text(0.0, y2, "5. Available Measurements Snapshot", fontsize=13, fontweight="bold", color="#245f5a")
            y2 -= 0.028

            if model_features:
                ax2.text(0.0, y2, "Physiological Model Input Features (55 Features)", fontsize=10.5, fontweight="bold", color="#244b48")
                y2 -= 0.022
                items = list(model_features.items())
                half = (len(items) + 1) // 2
                for row_idx in range(half):
                    left_k, left_v = items[row_idx]
                    left_str = f"{left_k[:26]:26s}: {str(left_v)[:10]}"
                    right_str = ""
                    if row_idx + half < len(items):
                        right_k, right_v = items[row_idx + half]
                        right_str = f"{right_k[:26]:26s}: {str(right_v)[:10]}"
                    ax2.text(0.01, y2, f"{left_str:40s}   {right_str}", fontsize=7.6, family="monospace", color="#334b48")
                    y2 -= 0.019

            if clinical_metrics:
                y2 -= 0.020
                ax2.text(0.0, y2, "Optional Clinical Reference Columns (Excluded from Model Inputs)", fontsize=10.5, fontweight="bold", color="#244b48")
                y2 -= 0.022
                c_items = list(clinical_metrics.items())
                c_half = (len(c_items) + 1) // 2
                for row_idx in range(c_half):
                    lk, lv = c_items[row_idx]
                    lstr = f"{lk[:26]:26s}: {str(lv)[:10]}"
                    rstr = ""
                    if row_idx + c_half < len(c_items):
                        rk, rv = c_items[row_idx + c_half]
                        rstr = f"{rk[:26]:26s}: {str(rv)[:10]}"
                    ax2.text(0.01, y2, f"{lstr:40s}   {rstr}", fontsize=7.6, family="monospace", color="#334b48")
                    y2 -= 0.019

            pdf.savefig(fig2)

    return buf.getvalue()


def parse_and_validate_signal_csv(uploaded_file: Any, max_points: int = 2000) -> Dict[str, Any]:
    """Validate an uploaded CSV containing raw PSG waveform samples (ECG, EEG, SpO2, Respiratory)."""
    if uploaded_file is None or not getattr(uploaded_file, "filename", ""):
        raise ValueError("Please upload a PSG signal CSV file.")

    filename = uploaded_file.filename.lower()
    if not filename.endswith(".csv"):
        raise ValueError("PSG signal visualization accepts CSV (.csv) files only.")

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        raise ValueError(f"Unable to parse PSG signal CSV: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded PSG signal CSV contains no sample rows.")
    if len(df) < 10:
        raise ValueError("Please provide at least 10 signal samples for visualization.")
    if len(df) > 100000:
        raise ValueError("Signal file exceeds the 100,000-sample interactive limit.")

    df.columns = [str(col).strip() for col in df.columns]
    lower_to_orig = {col.lower(): col for col in df.columns}
    if len(lower_to_orig) != len(df.columns):
        raise ValueError("Signal CSV contains duplicate column names (case-insensitive).")

    # Locate optional time column
    time_col: Optional[str] = None
    for alias in TIME_COLUMN_ALIASES:
        if alias in lower_to_orig:
            time_col = lower_to_orig[alias]
            break

    if time_col is not None:
        time_series = pd.to_numeric(df[time_col], errors="coerce")
        if time_series.isna().any() or not np.all(np.isfinite(time_series.to_numpy(dtype=float))):
            raise ValueError(f"Time column '{time_col}' contains missing or non-numeric values.")
        time_vals = time_series.to_numpy(dtype=float)
        if np.any(np.diff(time_vals) < 0):
            raise ValueError(f"Time column '{time_col}' must be non-decreasing.")
        time_label = time_col
    else:
        time_vals = np.arange(len(df), dtype=float)
        time_label = "sample_index"

    # Discover recognized signal channels without fabricating absent ones
    channels_found: List[Tuple[str, str, str, str]] = []
    seen_canonical = set()
    for col in df.columns:
        low = col.lower()
        if low in SIGNAL_CHANNEL_ALIASES:
            canonical_name, unit, color = SIGNAL_CHANNEL_ALIASES[low]
            if canonical_name in seen_canonical:
                raise ValueError(f"Duplicate channel detected for {canonical_name} ('{col}').")
            seen_canonical.add(canonical_name)
            channels_found.append((col, canonical_name, unit, color))

    if not channels_found:
        raise ValueError(
            "No recognized PSG signal channels found. Include one or more columns named: "
            "ecg, eeg, spo2, or respiratory (with optional time_sec)."
        )

    raw_len = len(df)
    if raw_len > max_points:
        indices = np.linspace(0, raw_len - 1, num=max_points, dtype=int)
    else:
        indices = np.arange(raw_len, dtype=int)

    diffs = np.diff(time_vals)
    positive_diffs = diffs[diffs > 0]
    sampling_rate_hz: Optional[float] = None
    if time_col is not None and len(positive_diffs) > 0:
        median_dt = float(np.median(positive_diffs))
        if median_dt > 0:
            sampling_rate_hz = round(1.0 / median_dt, 2)

    channels_payload: List[Dict[str, Any]] = []
    for orig_col, canonical_name, unit, color in channels_found:
        numeric_col = pd.to_numeric(df[orig_col], errors="coerce")
        if numeric_col.isna().any():
            raise ValueError(f"Signal channel '{orig_col}' contains missing or non-numeric values.")
        vals = numeric_col.to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Signal channel '{orig_col}' contains non-finite values.")
        if canonical_name == "SpO2" and ((vals < 0.0).any() or (vals > 100.0).any()):
            raise ValueError("SpO2 signal values must be within 0% to 100%.")

        channels_payload.append(
            {
                "channel": canonical_name,
                "source_column": orig_col,
                "unit": unit,
                "color": color,
                "stats": {
                    "samples": int(raw_len),
                    "min": round(float(np.min(vals)), 4),
                    "max": round(float(np.max(vals)), 4),
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals)), 4),
                },
                "values": [round(float(v), 5) for v in vals[indices]],
            }
        )

    return {
        "filename": uploaded_file.filename,
        "raw_sample_count": int(raw_len),
        "displayed_sample_count": int(len(indices)),
        "downsampled": raw_len > max_points,
        "time_label": time_label,
        "sampling_rate_hz": sampling_rate_hz,
        "time_values": [round(float(t), 5) for t in time_vals[indices]],
        "channels": channels_payload,
    }
