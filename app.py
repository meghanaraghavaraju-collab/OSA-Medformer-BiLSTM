import json
import os
import pickle
import re
import secrets
from datetime import timedelta
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from database import (
    DatabaseError,
    DuplicateRecordError,
    create_patient,
    create_user,
    delete_patient,
    get_dashboard_stats,
    get_latest_patient,
    get_patient_by_patient_id,
    get_prediction_by_id,
    get_prediction_history,
    get_storage_info,
    get_user_by_email,
    get_user_by_id,
    init_db,
    list_patients,
    list_user_predictions,
    save_prediction,
    test_connection,
    update_patient,
    upsert_patient,
)
from model import OSA_Model
from services import (
    build_record_comparison,
    classify_ahi_details,
    compute_feature_explanation,
    generate_patient_pdf_report,
    parse_and_validate_signal_csv,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_VERSION = "MedFormer-BiLSTM-55f"

VALID_ROLES = {"Doctor", "Researcher", "Staff"}
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PATIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.\- ]+$")

EXCLUDED_DIAGNOSTIC_FALLBACK = [
    "apnea_central_count",
    "apnea_obstructive_count",
    "apnea_mixed_count",
    "apnea_total_count",
    "hypopnea_count",
    "apnea_hypopnea_count",
    "rera_count",
    "ahi_tst",
    "ahi_rem",
    "ahi_nrem",
    "rdi_tst",
    "rdi_rem",
    "rdi_nrem",
    "apnea_index",
    "hypopnea_index",
    "desaturation_total",
    "desaturation_index",
    "desaturation_index_rem",
    "desaturation_index_nrem",
]
METADATA_AND_TARGET_COLUMNS = {"subject_id", "study_type", "osa_status"}
EVALUATION_GRAPH_FILES = (
    ("confusion_matrix.png", "Confusion Matrix (Test Set)"),
    ("roc_curve.png", "ROC Curve (Test Set)"),
    ("model_performance.png", "Evaluation Metrics Summary"),
    ("training_validation_loss.png", "Training & Validation Loss"),
)


def _load_pickle(filename: str) -> Any:
    path = os.path.join(BASE_DIR, filename)
    with open(path, "rb") as file:
        return pickle.load(file)


def _load_json_artifact(filename: str) -> Dict[str, Any]:
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data if isinstance(data, dict) else {}


def load_evaluation_artifacts() -> Dict[str, Any]:
    """Load saved Milestone 2 training metadata, test metrics, and graph availability."""
    model_metadata = _load_json_artifact("model_metadata.json")
    evaluation_metrics = _load_json_artifact("evaluation_metrics.json")
    graphs = [
        {"filename": fname, "title": title}
        for fname, title in EVALUATION_GRAPH_FILES
        if os.path.exists(os.path.join(BASE_DIR, fname))
    ]
    return {
        "model_metadata": model_metadata,
        "evaluation_metrics": evaluation_metrics,
        "graphs": graphs,
    }


def load_model_bundle() -> Dict[str, Any]:
    """Load the 55-feature MedFormer-BiLSTM checkpoint and preprocessing artifacts."""
    feature_columns: List[str] = list(_load_pickle("feature_columns.pkl"))
    if len(feature_columns) != 55:
        raise ValueError(f"Expected 55 feature columns, found {len(feature_columns)}")

    model_metadata = _load_json_artifact("model_metadata.json")
    if model_metadata and model_metadata.get("input_features") not in (None, len(feature_columns)):
        raise ValueError(
            f"model_metadata.json input_features={model_metadata.get('input_features')} "
            f"does not match {len(feature_columns)} feature columns"
        )

    clinical_path = os.path.join(BASE_DIR, "clinical_columns.pkl")
    if os.path.exists(clinical_path):
        clinical_columns: List[str] = list(_load_pickle("clinical_columns.pkl"))
    else:
        clinical_columns = list(EXCLUDED_DIAGNOSTIC_FALLBACK)

    overlap = set(feature_columns) & (set(clinical_columns) | METADATA_AND_TARGET_COLUMNS)
    if overlap:
        raise ValueError(f"Excluded diagnostic/metadata columns found in feature_columns: {sorted(overlap)}")

    encoders: Dict[str, Any] = _load_pickle("encoders.pkl")
    imputer = _load_pickle("imputer.pkl")
    scaler = _load_pickle("scaler.pkl")

    # Runtime compatibility shim for SimpleImputer pickled with scikit-learn 1.6.1 under 1.9.x
    if not hasattr(imputer, "_fill_dtype"):
        imputer._fill_dtype = getattr(imputer, "_fit_dtype", np.float64)

    if getattr(imputer, "n_features_in_", len(feature_columns)) != len(feature_columns):
        raise ValueError(
            f"Imputer expects {getattr(imputer, 'n_features_in_', None)} features, expected {len(feature_columns)}"
        )
    if getattr(scaler, "n_features_in_", len(feature_columns)) != len(feature_columns):
        raise ValueError(
            f"Scaler expects {getattr(scaler, 'n_features_in_', None)} features, expected {len(feature_columns)}"
        )

    checkpoint_path = os.path.join(BASE_DIR, "osa_medformer_bilstm.pth")
    model = OSA_Model(input_features=len(feature_columns))
    state_dict = torch.load(
        checkpoint_path,
        map_location=torch.device("cpu"),
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()

    return {
        "model": model,
        "feature_columns": feature_columns,
        "clinical_columns": clinical_columns,
        "encoders": encoders,
        "imputer": imputer,
        "scaler": scaler,
        "model_metadata": model_metadata,
    }


def classify_ahi_severity(ahi: float) -> str:
    """Return AASM clinical severity tier from AHI (events/hour), kept separate from model probability."""
    details = classify_ahi_details(ahi)
    return details["label"] if details else "Not Provided"


def encode_value(value: Any, encoder: Any, column: str) -> int:
    """Encode a categorical feature using saved LabelEncoder classes and safe aliases."""
    raw = str(value).strip()
    classes = list(encoder.classes_)

    if raw in classes:
        return int(encoder.transform([raw])[0])

    value_lower = raw.lower()
    for cls in classes:
        if str(cls).strip().lower() == value_lower:
            return int(encoder.transform([cls])[0])

    if column == "sex":
        sex_mapping = {
            "male": ["male", "m", "man"],
            "female": ["female", "f", "woman"],
        }
        for _, possible_values in sex_mapping.items():
            if value_lower in possible_values:
                for cls in classes:
                    if str(cls).strip().lower() in possible_values:
                        return int(encoder.transform([cls])[0])

    if column == "cheyne_stokes_present":
        cs_mapping = {
            "yes": ["yes", "y", "true", "1", "present"],
            "no": ["no", "n", "false", "0", "absent"],
        }
        for _, possible_values in cs_mapping.items():
            if value_lower in possible_values:
                for cls in classes:
                    if str(cls).strip().lower() in possible_values:
                        return int(encoder.transform([cls])[0])

    raise ValueError(f"Invalid value for '{column}': {raw!r}. Accepted values: {classes}")


def _validate_patient_demographics(
    patient_id: Any,
    patient_name: Any,
    age_raw: Any,
    gender_raw: Any,
) -> Tuple[str, str, int, str]:
    pid = str(patient_id or "").strip()
    pname = str(patient_name or "").strip()
    age_str = str(age_raw if age_raw is not None else "").strip()
    gender = str(gender_raw or "").strip()

    if not pid:
        raise ValueError("Patient ID is required.")
    if len(pid) > 64 or not PATIENT_ID_PATTERN.fullmatch(pid):
        raise ValueError("Patient ID must be 1-64 characters (letters, numbers, spaces, '-', '_', '.').")

    if not pname:
        raise ValueError("Patient Name is required.")
    if len(pname) > 150:
        raise ValueError("Patient Name must be 150 characters or fewer.")

    if not age_str:
        raise ValueError("Age is required.")
    try:
        age_val = int(age_str)
    except ValueError as exc:
        raise ValueError("Age must be a valid whole number.") from exc
    if age_val < 1 or age_val > 120:
        raise ValueError("Age must be between 1 and 120.")

    if not gender:
        raise ValueError("Gender is required.")
    gender_norm = gender.lower()
    if gender_norm in {"male", "m"}:
        gender = "Male"
    elif gender_norm in {"female", "f"}:
        gender = "Female"
    elif gender_norm == "other":
        gender = "Other"
    else:
        raise ValueError("Gender must be Male, Female, or Other.")

    return pid, pname, age_val, gender


def _validate_signup_payload(data: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    full_name = str(data.get("full_name") or "").strip()
    role = str(data.get("role") or "").strip()
    email = str(data.get("email") or "").strip().lower()
    phone = str(data.get("phone") or "").strip()
    password = data.get("password")
    confirm_password = data.get("confirm_password")

    if len(full_name) < 2 or len(full_name) > 150:
        raise ValueError("Full Name must be between 2 and 150 characters.")

    role_lookup = {r.lower(): r for r in VALID_ROLES}
    if role.lower() not in role_lookup:
        raise ValueError(f"Role must be one of: {', '.join(sorted(VALID_ROLES))}.")
    role = role_lookup[role.lower()]

    if not email or len(email) > 255 or not EMAIL_PATTERN.fullmatch(email):
        raise ValueError("Please enter a valid email address.")

    digits_only = re.sub(r"\D", "", phone)
    if not phone or len(phone) > 30 or len(digits_only) < 7:
        raise ValueError("Please enter a valid phone number (at least 7 digits).")

    if not isinstance(password, str) or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    if confirm_password is not None and password != confirm_password:
        raise ValueError("Passwords do not match.")

    return full_name, role, email, phone, password


def _read_uploaded_psg_file(uploaded_file: Any) -> pd.DataFrame:
    if uploaded_file is None or not getattr(uploaded_file, "filename", ""):
        raise ValueError("Please upload a PSG CSV or Excel file.")

    filename = uploaded_file.filename.lower()
    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif filename.endswith(".xlsx") or filename.endswith(".xls"):
            df = pd.read_excel(uploaded_file)
        else:
            raise ValueError("Only CSV (.csv) and Excel (.xlsx, .xls) files are supported.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unable to read uploaded PSG file: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded PSG file is empty.")
    if len(df) != 1:
        raise ValueError("The uploaded file must contain exactly one patient's PSG data (1 data row).")

    df.columns = [str(col).strip() for col in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError("The uploaded file contains duplicate column names.")
    return df


def run_osa_inference(raw_df: pd.DataFrame, bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Validate uploaded PSG dataframe, strictly isolate 55 model inputs, preprocess, and run inference."""
    feature_columns: List[str] = bundle["feature_columns"]
    clinical_columns: List[str] = bundle["clinical_columns"]
    encoders: Dict[str, Any] = bundle["encoders"]
    imputer = bundle["imputer"]
    scaler = bundle["scaler"]
    model: OSA_Model = bundle["model"]

    missing_columns = [col for col in feature_columns if col not in raw_df.columns]
    if missing_columns:
        preview = ", ".join(missing_columns[:10])
        suffix = f" (and {len(missing_columns) - 10} more)" if len(missing_columns) > 10 else ""
        raise ValueError(f"Missing required PSG model features ({len(missing_columns)}): {preview}{suffix}")

    # Strictly select ONLY the 55 trained non-diagnostic features in exact order
    model_df = raw_df[feature_columns].copy()

    # Encode categorical columns first
    for column, encoder in encoders.items():
        if column in model_df.columns:
            raw_val = model_df[column].iloc[0]
            if pd.isna(raw_val) or str(raw_val).strip() == "":
                raise ValueError(f"Missing value for PSG feature: {column}")
            model_df[column] = encode_value(raw_val, encoder, column)

    # Validate non-categorical columns: distinguish truly missing (imputable) vs non-numeric garbage
    invalid_numeric_cols: List[str] = []
    non_missing_numeric_count = 0
    for column in feature_columns:
        if column in encoders:
            continue
        cell = model_df[column].iloc[0]
        if pd.isna(cell) or (isinstance(cell, str) and cell.strip() == ""):
            model_df[column] = np.nan
            continue
        numeric_val = pd.to_numeric(cell, errors="coerce")
        if pd.isna(numeric_val) or not np.isfinite(float(numeric_val)):
            invalid_numeric_cols.append(column)
        else:
            model_df[column] = float(numeric_val)
            non_missing_numeric_count += 1

    if invalid_numeric_cols:
        raise ValueError(
            "Invalid non-numeric or non-finite values in PSG feature(s): "
            + ", ".join(invalid_numeric_cols)
        )

    if non_missing_numeric_count == 0:
        raise ValueError("The uploaded PSG row contains no numeric physiological measurements.")

    numeric_df = model_df.apply(pd.to_numeric, errors="coerce")

    # Apply saved median imputer and StandardScaler in trained 55-feature order
    imputed_array = imputer.transform(numeric_df)
    scaled_array = scaler.transform(imputed_array)

    if not np.all(np.isfinite(scaled_array)):
        raise ValueError("Preprocessed features contain invalid non-finite values.")

    input_tensor = torch.tensor(scaled_array, dtype=torch.float32)
    with torch.no_grad():
        logits = model(input_tensor)
        raw_logit = float(logits.squeeze().item())
        raw_probability = float(torch.sigmoid(logits).squeeze().item())

    prediction_label = "OSA" if raw_probability >= 0.5 else "Normal"
    probability_percent = round(raw_probability * 100.0, 2)

    # Store clean 55 model features (imputed numeric values + raw categorical strings)
    model_features: Dict[str, Any] = {}
    for idx, column in enumerate(feature_columns):
        if column in encoders:
            model_features[column] = str(raw_df[column].iloc[0]).strip()
        else:
            model_features[column] = round(float(imputed_array[0, idx]), 4)

    # Separately extract optional clinical/diagnostic columns for clinical display only (NEVER model input)
    clinical_metrics: Dict[str, Any] = {}
    for col in clinical_columns:
        if col in raw_df.columns:
            val = pd.to_numeric(raw_df[col].iloc[0], errors="coerce")
            if not pd.isna(val) and np.isfinite(float(val)):
                clinical_metrics[col] = round(float(val), 4)

    ahi_tst: Optional[float] = None
    ahi_severity: Optional[str] = None
    ahi_details: Optional[Dict[str, str]] = None
    if "ahi_tst" in clinical_metrics:
        ahi_tst = float(clinical_metrics["ahi_tst"])
        ahi_details = classify_ahi_details(ahi_tst)
        ahi_severity = ahi_details["label"] if ahi_details else None

    explanation = compute_feature_explanation(model_features, bundle)

    return {
        "prediction": prediction_label,
        "probability": probability_percent,
        "raw_probability": raw_probability,
        "raw_logit": raw_logit,
        "model_features": model_features,
        "clinical_metrics": clinical_metrics,
        "ahi_tst": ahi_tst,
        "ahi_severity": ahi_severity,
        "ahi_details": ahi_details,
        "explanation": explanation,
    }


def _wants_json_response() -> bool:
    if request.is_json:
        return True
    if (
        request.path.startswith("/api/")
        or (request.path.startswith("/patient/") and not request.path.endswith(".pdf"))
        or request.path == "/predict"
    ):
        return True
    best = request.accept_mimetypes.best_match(["application/json", "text/html"])
    return (
        best == "application/json"
        and request.accept_mimetypes[best] > request.accept_mimetypes["text/html"]
    )


def create_app(initialize_database: bool = True) -> Flask:
    load_dotenv(override=False)

    flask_app = Flask(__name__)
    flask_app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    flask_app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    )

    if initialize_database:
        init_db()

    model_bundle = load_model_bundle()
    flask_app.config["MODEL_BUNDLE"] = model_bundle
    flask_app.config["EVALUATION_ARTIFACTS"] = load_evaluation_artifacts()

    @flask_app.context_processor
    def inject_storage_info() -> Dict[str, Any]:
        return {"storage_info": get_storage_info()}

    @flask_app.route("/health", methods=["GET"])
    def health_check():
        db_info = test_connection()
        storage = get_storage_info()
        return jsonify(
            {
                "status": "ok",
                "database_backend": storage["backend"],
                "temporary_demo": storage["is_temporary_demo"],
                "db_ok": db_info.get("ok") == 1,
                "model_features": len(flask_app.config["MODEL_BUNDLE"]["feature_columns"]),
            }
        )

    def get_current_user() -> Optional[Dict[str, Any]]:
        user_id = session.get("user_id")
        if not user_id:
            return None
        user = get_user_by_id(int(user_id))
        if user is None:
            session.clear()
            return None
        return user

    def login_required(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            user = get_current_user()
            if user is None:
                if _wants_json_response():
                    return jsonify({"error": "Authentication required."}), 401
                return redirect(url_for("home"))
            return view_func(user, *args, **kwargs)

        return wrapped

    # ------------------------------------------------------------------
    # Authentication Routes
    # ------------------------------------------------------------------

    @flask_app.route("/")
    def home():
        if get_current_user() is not None:
            return redirect(url_for("dashboard"))
        return render_template("index.html")

    @flask_app.route("/signup", methods=["GET", "POST"])
    def signup():
        if request.method == "GET":
            if get_current_user() is not None:
                return redirect(url_for("dashboard"))
            return render_template("signup.html")

        data = request.get_json(silent=True)
        if data is None and request.form:
            data = request.form.to_dict()
        if not data:
            return jsonify({"error": "No registration data received."}), 400

        try:
            full_name, role, email, phone, password = _validate_signup_payload(data)
            if get_user_by_email(email) is not None:
                return jsonify({"error": "An account with this email already exists."}), 409

            password_hash = generate_password_hash(password)
            user_id = create_user(
                full_name=full_name,
                role=role,
                email=email,
                phone=phone,
                password_hash=password_hash,
            )
            return jsonify({"message": "Account created successfully", "user_id": user_id}), 201
        except DuplicateRecordError as exc:
            return jsonify({"error": str(exc)}), 409
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except DatabaseError as exc:
            return jsonify({"error": f"Database error: {exc}"}), 500

    @flask_app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            return redirect(url_for("home"))

        data = request.get_json(silent=True)
        if data is None and request.form:
            data = request.form.to_dict()
        if not data:
            return jsonify({"error": "No login data received."}), 400

        email = str(data.get("email") or "").strip().lower()
        password = data.get("password")
        remember = bool(data.get("remember"))

        if not email or not isinstance(password, str) or not password:
            return jsonify({"error": "Email and password are required."}), 400

        try:
            user = get_user_by_email(email)
            if user is None or not check_password_hash(user["password_hash"], password):
                return jsonify({"error": "Invalid email or password."}), 401

            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]
            session["user_role"] = user["role"]
            session["user_email"] = user["email"]
            session.permanent = remember

            return jsonify(
                {
                    "message": "Login successful",
                    "user": {
                        "id": user["id"],
                        "name": user["full_name"],
                        "role": user["role"],
                        "email": user["email"],
                    },
                }
            )
        except DatabaseError as exc:
            return jsonify({"error": f"Database error: {exc}"}), 500

    @flask_app.route("/logout", methods=["GET", "POST"])
    def logout():
        session.clear()
        if _wants_json_response():
            return jsonify({"message": "Logged out successfully", "redirect": "/"})
        return redirect(url_for("home"))

    # ------------------------------------------------------------------
    # Protected Application Views
    # ------------------------------------------------------------------

    @flask_app.route("/dashboard")
    @login_required
    def dashboard(current_user: Dict[str, Any]):
        stats = get_dashboard_stats(current_user["id"])
        eval_artifacts = flask_app.config.get("EVALUATION_ARTIFACTS", {})
        return render_template(
            "dashboard.html",
            current_user=current_user,
            patient_count=stats["patient_count"],
            osa_count=stats["osa_count"],
            normal_count=stats["normal_count"],
            prediction_count=stats["prediction_count"],
            evaluation_metrics=eval_artifacts.get("evaluation_metrics", {}),
            model_metadata=eval_artifacts.get("model_metadata", {}),
            evaluation_graphs=eval_artifacts.get("graphs", []),
        )

    @flask_app.route("/add-patient")
    @login_required
    def add_patient(current_user: Dict[str, Any]):
        prefill_id = request.args.get("patient_id", "").strip()
        prefill_patient = (
            get_patient_by_patient_id(prefill_id, current_user["id"])
            if prefill_id
            else None
        )
        return render_template(
            "add_patient.html",
            current_user=current_user,
            prefill_patient=prefill_patient,
            feature_columns=flask_app.config["MODEL_BUNDLE"]["feature_columns"],
        )

    @flask_app.route("/psg-template.csv")
    @login_required
    def download_psg_template(current_user: Dict[str, Any]):
        """Download a header-only CSV template listing the 55 required model features."""
        feature_columns = flask_app.config["MODEL_BUNDLE"]["feature_columns"]
        csv_header = ",".join(feature_columns) + "\n"
        return Response(
            csv_header,
            mimetype="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=psg_55_features_template.csv"
            },
        )

    @flask_app.route("/evaluation-graphs/<path:filename>")
    @login_required
    def evaluation_graph(current_user: Dict[str, Any], filename: str):
        """Serve saved Milestone 2 model evaluation PNG graphs."""
        allowed = {fname for fname, _ in EVALUATION_GRAPH_FILES}
        if filename not in allowed or not os.path.exists(os.path.join(BASE_DIR, filename)):
            return jsonify({"error": "Evaluation graph not found."}), 404
        return send_from_directory(BASE_DIR, filename, mimetype="image/png")

    @flask_app.route("/records")
    @login_required
    def records(current_user: Dict[str, Any]):
        search_query = request.args.get("q", "").strip()
        patients = list_patients(current_user["id"], search_query=search_query)
        return render_template(
            "records.html",
            current_user=current_user,
            patients=patients,
            search_query=search_query,
        )

    @flask_app.route("/analysis")
    @login_required
    def analysis(current_user: Dict[str, Any]):
        patient_id = request.args.get("patient_id", "").strip()
        selected_pred_id_raw = request.args.get("prediction_id", "").strip()

        if patient_id:
            patient = get_patient_by_patient_id(patient_id, current_user["id"])
        else:
            patient = get_latest_patient(current_user["id"])

        history: List[Dict[str, Any]] = []
        active_prediction: Optional[Dict[str, Any]] = None
        explanation: Optional[Dict[str, Any]] = None
        ahi_details: Optional[Dict[str, str]] = None

        if patient:
            history = get_prediction_history(patient["id"], current_user["id"])
            if selected_pred_id_raw:
                try:
                    target_pid = int(selected_pred_id_raw)
                    active_prediction = next((item for item in history if item["id"] == target_pid), None)
                except ValueError:
                    active_prediction = None
            if active_prediction is None and history:
                active_prediction = history[0]

            if active_prediction and active_prediction.get("model_features"):
                try:
                    explanation = compute_feature_explanation(
                        active_prediction["model_features"],
                        flask_app.config["MODEL_BUNDLE"],
                    )
                except ValueError:
                    explanation = None

            ahi_val = (
                active_prediction.get("ahi_tst")
                if active_prediction is not None
                else patient.get("clinical_ahi")
            )
            if ahi_val is not None:
                try:
                    ahi_details = classify_ahi_details(ahi_val)
                except ValueError:
                    ahi_details = None

        user_predictions = list_user_predictions(current_user["id"])
        compare_left_id = request.args.get("compare_left", "").strip()
        compare_right_id = request.args.get("compare_right", "").strip()
        comparison_data: Optional[Dict[str, Any]] = None

        if not compare_left_id and not compare_right_id and len(user_predictions) >= 2:
            compare_left_id = str(user_predictions[1]["id"])
            compare_right_id = str(user_predictions[0]["id"])

        if compare_left_id and compare_right_id:
            try:
                left_pred = get_prediction_by_id(int(compare_left_id), current_user["id"])
                right_pred = get_prediction_by_id(int(compare_right_id), current_user["id"])
                if left_pred and right_pred:
                    bundle = flask_app.config["MODEL_BUNDLE"]
                    comparison_data = build_record_comparison(
                        left_pred,
                        right_pred,
                        bundle["feature_columns"],
                        bundle["clinical_columns"],
                    )
            except ValueError:
                comparison_data = None

        eval_artifacts = flask_app.config.get("EVALUATION_ARTIFACTS", {})
        return render_template(
            "analysis.html",
            current_user=current_user,
            patient=patient,
            active_prediction=active_prediction,
            prediction_history=history,
            explanation=explanation,
            ahi_details=ahi_details,
            user_predictions=user_predictions,
            compare_left_id=compare_left_id,
            compare_right_id=compare_right_id,
            comparison_data=comparison_data,
            evaluation_metrics=eval_artifacts.get("evaluation_metrics", {}),
            model_metadata=eval_artifacts.get("model_metadata", {}),
            evaluation_graphs=eval_artifacts.get("graphs", []),
        )

    @flask_app.route("/signals")
    @login_required
    def signals_page(current_user: Dict[str, Any]):
        """Interactive PSG waveform CSV visualization page."""
        return render_template("signals.html", current_user=current_user)

    @flask_app.route("/signals-template.csv")
    @login_required
    def download_signals_template(current_user: Dict[str, Any]):
        """Download a header-only CSV template for raw PSG waveform channels (no fabricated data)."""
        return Response(
            "time_sec,ecg,eeg,spo2,respiratory\n",
            mimetype="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=psg_signals_template.csv"
            },
        )

    # ------------------------------------------------------------------
    # Patient Management & Prediction APIs
    # ------------------------------------------------------------------

    @flask_app.route("/api/patients", methods=["GET", "POST"])
    @login_required
    def api_patients(current_user: Dict[str, Any]):
        if request.method == "GET":
            search_query = request.args.get("q", "").strip()
            patients = list_patients(current_user["id"], search_query=search_query)
            return jsonify({"patients": patients, "count": len(patients)})

        data = request.get_json(silent=True) or request.form.to_dict()
        if not data:
            return jsonify({"error": "No patient data received."}), 400

        try:
            pid, pname, age_val, gender = _validate_patient_demographics(
                data.get("patient_id"),
                data.get("patient_name"),
                data.get("age"),
                data.get("gender"),
            )
            db_id = create_patient(pid, pname, age_val, gender, current_user["id"])
            patient = get_patient_by_patient_id(pid, current_user["id"])
            return jsonify({"message": "Patient registered successfully", "id": db_id, "patient": patient}), 201
        except DuplicateRecordError as exc:
            return jsonify({"error": str(exc)}), 409
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except DatabaseError as exc:
            return jsonify({"error": f"Database error: {exc}"}), 500

    @flask_app.route("/patient/<patient_id>", methods=["GET"])
    @login_required
    def get_patient(current_user: Dict[str, Any], patient_id: str):
        patient = get_patient_by_patient_id(patient_id.strip(), current_user["id"])
        if patient is None:
            return jsonify({"error": "Patient record not found."}), 404
        patient["prediction_history"] = get_prediction_history(patient["id"], current_user["id"])
        return jsonify(patient)

    @flask_app.route("/api/patients/<patient_id>", methods=["GET", "PUT", "PATCH", "DELETE"])
    @login_required
    def api_patient_detail(current_user: Dict[str, Any], patient_id: str):
        clean_id = patient_id.strip()

        if request.method == "GET":
            patient = get_patient_by_patient_id(clean_id, current_user["id"])
            if patient is None:
                return jsonify({"error": "Patient record not found."}), 404
            patient["prediction_history"] = get_prediction_history(patient["id"], current_user["id"])
            return jsonify(patient)

        if request.method in {"PUT", "PATCH"}:
            data = request.get_json(silent=True) or request.form.to_dict()
            if not data:
                return jsonify({"error": "No update data received."}), 400

            existing = get_patient_by_patient_id(clean_id, current_user["id"])
            if existing is None:
                return jsonify({"error": "Patient record not found."}), 404

            try:
                new_pid, pname, age_val, gender = _validate_patient_demographics(
                    data.get("patient_id", clean_id),
                    data.get("patient_name", existing["patient_name"]),
                    data.get("age", existing["age"]),
                    data.get("gender", existing["gender"]),
                )
                updated = update_patient(
                    current_patient_id=clean_id,
                    user_id=current_user["id"],
                    new_patient_id=new_pid,
                    patient_name=pname,
                    age=age_val,
                    gender=gender,
                )
                if not updated:
                    return jsonify({"error": "Patient record not found."}), 404
                patient = get_patient_by_patient_id(new_pid, current_user["id"])
                return jsonify({"message": "Patient record updated successfully", "patient": patient})
            except DuplicateRecordError as exc:
                return jsonify({"error": str(exc)}), 409
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
            except DatabaseError as exc:
                return jsonify({"error": f"Database error: {exc}"}), 500

        # DELETE
        try:
            deleted = delete_patient(clean_id, current_user["id"])
            if not deleted:
                return jsonify({"error": "Patient record not found."}), 404
            return jsonify({"message": "Patient record deleted successfully"})
        except DatabaseError as exc:
            return jsonify({"error": f"Database error: {exc}"}), 500

    @flask_app.route("/patient/<patient_id>/edit", methods=["POST"])
    @login_required
    def edit_patient_post(current_user: Dict[str, Any], patient_id: str):
        data = request.get_json(silent=True) or request.form.to_dict()
        if not data:
            return jsonify({"error": "No update data received."}), 400

        clean_id = patient_id.strip()
        existing = get_patient_by_patient_id(clean_id, current_user["id"])
        if existing is None:
            return jsonify({"error": "Patient record not found."}), 404

        try:
            new_pid, pname, age_val, gender = _validate_patient_demographics(
                data.get("patient_id", clean_id),
                data.get("patient_name", existing["patient_name"]),
                data.get("age", existing["age"]),
                data.get("gender", existing["gender"]),
            )
            update_patient(
                current_patient_id=clean_id,
                user_id=current_user["id"],
                new_patient_id=new_pid,
                patient_name=pname,
                age=age_val,
                gender=gender,
            )
            patient = get_patient_by_patient_id(new_pid, current_user["id"])
            return jsonify({"message": "Patient record updated successfully", "patient": patient})
        except DuplicateRecordError as exc:
            return jsonify({"error": str(exc)}), 409
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except DatabaseError as exc:
            return jsonify({"error": f"Database error: {exc}"}), 500

    @flask_app.route("/patient/<patient_id>/delete", methods=["POST", "DELETE"])
    @login_required
    def delete_patient_post(current_user: Dict[str, Any], patient_id: str):
        try:
            deleted = delete_patient(patient_id.strip(), current_user["id"])
            if not deleted:
                return jsonify({"error": "Patient record not found."}), 404
            return jsonify({"message": "Patient record deleted successfully"})
        except DatabaseError as exc:
            return jsonify({"error": f"Database error: {exc}"}), 500

    @flask_app.route("/api/patients/<patient_id>/history", methods=["GET"])
    @login_required
    def api_patient_history(current_user: Dict[str, Any], patient_id: str):
        patient = get_patient_by_patient_id(patient_id.strip(), current_user["id"])
        if patient is None:
            return jsonify({"error": "Patient record not found."}), 404
        history = get_prediction_history(patient["id"], current_user["id"])
        return jsonify({"patient_id": patient["patient_id"], "history": history, "count": len(history)})

    @flask_app.route("/api/patients/<patient_id>/explanation", methods=["GET"])
    @login_required
    def api_patient_explanation(current_user: Dict[str, Any], patient_id: str):
        patient = get_patient_by_patient_id(patient_id.strip(), current_user["id"])
        if patient is None:
            return jsonify({"error": "Patient record not found."}), 404
        history = get_prediction_history(patient["id"], current_user["id"])
        if not history:
            return jsonify({"error": "No PSG prediction found for this patient."}), 404

        pred_id_raw = request.args.get("prediction_id", "").strip()
        target_pred = history[0]
        if pred_id_raw:
            try:
                pid_int = int(pred_id_raw)
            except ValueError:
                return jsonify({"error": "Invalid prediction_id."}), 400
            matched = next((item for item in history if item["id"] == pid_int), None)
            if matched is None:
                return jsonify({"error": "Prediction record not found for this patient."}), 404
            target_pred = matched

        try:
            explanation = compute_feature_explanation(
                target_pred["model_features"],
                flask_app.config["MODEL_BUNDLE"],
            )
            return jsonify(
                {
                    "patient_id": patient["patient_id"],
                    "prediction_id": target_pred["id"],
                    "prediction": target_pred["prediction"],
                    "probability": target_pred["probability"],
                    "explanation": explanation,
                }
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @flask_app.route("/patient/<patient_id>/report.pdf", methods=["GET"])
    @login_required
    def download_patient_report_pdf(current_user: Dict[str, Any], patient_id: str):
        patient = get_patient_by_patient_id(patient_id.strip(), current_user["id"])
        if patient is None:
            return jsonify({"error": "Patient record not found."}), 404

        history = get_prediction_history(patient["id"], current_user["id"])
        target_pred = history[0] if history else None
        pred_id_raw = request.args.get("prediction_id", "").strip()
        if pred_id_raw:
            try:
                pid_int = int(pred_id_raw)
            except ValueError:
                return jsonify({"error": "Invalid prediction_id."}), 400
            target_pred = next((item for item in history if item["id"] == pid_int), None)
            if target_pred is None:
                return jsonify({"error": "Prediction record not found for this patient."}), 404

        explanation: Optional[Dict[str, Any]] = None
        if target_pred and target_pred.get("model_features"):
            try:
                explanation = compute_feature_explanation(
                    target_pred["model_features"],
                    flask_app.config["MODEL_BUNDLE"],
                )
            except ValueError:
                explanation = None

        pdf_bytes = generate_patient_pdf_report(
            patient=patient,
            prediction=target_pred,
            explanation=explanation,
            current_user=current_user,
        )
        safe_pid = re.sub(r"[^A-Za-z0-9_.-]+", "_", patient["patient_id"])
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=OSA_Report_{safe_pid}.pdf"
            },
        )

    @flask_app.route("/api/predictions/compare", methods=["GET"])
    @login_required
    def api_compare_predictions(current_user: Dict[str, Any]):
        left_raw = request.args.get("left_id", "").strip()
        right_raw = request.args.get("right_id", "").strip()
        if not left_raw or not right_raw:
            return jsonify({"error": "Both left_id and right_id are required."}), 400
        try:
            left_id = int(left_raw)
            right_id = int(right_raw)
        except ValueError:
            return jsonify({"error": "Prediction IDs must be valid integers."}), 400

        left_pred = get_prediction_by_id(left_id, current_user["id"])
        right_pred = get_prediction_by_id(right_id, current_user["id"])
        if left_pred is None or right_pred is None:
            return jsonify({"error": "One or both prediction records were not found."}), 404

        bundle = flask_app.config["MODEL_BUNDLE"]
        comparison = build_record_comparison(
            left_pred,
            right_pred,
            bundle["feature_columns"],
            bundle["clinical_columns"],
        )
        return jsonify(comparison)

    @flask_app.route("/api/signals/visualize", methods=["POST"])
    @login_required
    def api_signals_visualize(current_user: Dict[str, Any]):
        uploaded_file = request.files.get("signal_file")
        try:
            payload = parse_and_validate_signal_csv(uploaded_file)
            return jsonify(payload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Unable to process signal file: {exc}"}), 500

    @flask_app.route("/predict", methods=["POST"])
    @login_required
    def predict(current_user: Dict[str, Any]):
        try:
            patient_id, patient_name, age_val, gender = _validate_patient_demographics(
                request.form.get("patient_id"),
                request.form.get("patient_name"),
                request.form.get("age"),
                request.form.get("gender"),
            )

            uploaded_file = request.files.get("psg_file")
            raw_df = _read_uploaded_psg_file(uploaded_file)

            inference = run_osa_inference(raw_df, flask_app.config["MODEL_BUNDLE"])

            patient_db_id = upsert_patient(
                patient_id=patient_id,
                patient_name=patient_name,
                age=age_val,
                gender=gender,
                created_by_user_id=current_user["id"],
            )

            prediction_id = save_prediction(
                patient_db_id=patient_db_id,
                user_id=current_user["id"],
                prediction_label=inference["prediction"],
                probability_percent=inference["probability"],
                raw_probability=inference["raw_probability"],
                raw_logit=inference["raw_logit"],
                model_features=inference["model_features"],
                clinical_metrics=inference["clinical_metrics"],
                ahi_tst=inference["ahi_tst"],
                ahi_severity=inference["ahi_severity"],
                source_file=uploaded_file.filename,
                model_version=MODEL_VERSION,
            )

            return jsonify(
                {
                    "prediction_id": prediction_id,
                    "prediction": inference["prediction"],
                    "probability": inference["probability"],
                    "raw_probability": round(inference["raw_probability"], 6),
                    "raw_logit": round(inference["raw_logit"], 6),
                    "clinical_ahi": inference["ahi_tst"],
                    "ahi_severity": inference["ahi_severity"],
                    "ahi_details": inference["ahi_details"],
                    "explanation": inference["explanation"],
                    "patient_id": patient_id,
                    "patient_name": patient_name,
                    "message": "Patient record and prediction saved successfully",
                    "redirect": f"/analysis?patient_id={quote(patient_id, safe='')}",
                }
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except DatabaseError as exc:
            return jsonify({"error": f"Database error: {exc}"}), 500
        except Exception as exc:
            return jsonify({"error": f"Unexpected prediction error: {exc}"}), 500

    return flask_app


app = create_app(initialize_database=True)


if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "False").strip().lower() in {"1", "true", "yes"}
    port = int(os.environ.get("PORT", "5000"))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    app.run(host=host, port=port, debug=debug_enabled)
