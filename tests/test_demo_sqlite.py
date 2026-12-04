import http.cookiejar
import io
import json
import os
import pickle
import sys
import tempfile
import threading
import unittest
import urllib.request
import uuid

import numpy as np
import pandas as pd
from werkzeug.security import check_password_hash
from werkzeug.serving import make_server

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

# Configure temporary SQLite demo mode in an isolated temp directory BEFORE importing app
_TEMP_DIR_OBJ = tempfile.TemporaryDirectory(prefix="osa_sqlite_demo_test_")
_TEMP_SQLITE_PATH = os.path.join(_TEMP_DIR_OBJ.name, "osa_demo_test.db")
os.environ["DB_BACKEND"] = "sqlite"
os.environ["SQLITE_DB_PATH"] = _TEMP_SQLITE_PATH
os.environ["FLASK_SECRET_KEY"] = "test-render-demo-secret-key-for-sqlite-suite"

from app import create_app  # noqa: E402
from database import get_db_backend, get_storage_info, get_user_by_email, test_connection  # noqa: E402


class RenderDemoSQLiteTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(initialize_database=True)
        cls.app.config["TESTING"] = True

        cls.df = pd.read_csv(os.path.join(BASE_DIR, "data", "psg_dataset.csv"))
        with open(os.path.join(BASE_DIR, "feature_columns.pkl"), "rb") as f:
            cls.feature_columns = pickle.load(f)

        cls.normal_row_df = cls.df[cls.df["subject_id"] == "SUBJECT-1126"].iloc[0:1]
        cls.osa_row_df = cls.df[cls.df["subject_id"] == "SUBJECT-0042"].iloc[0:1]

    @classmethod
    def tearDownClass(cls) -> None:
        _TEMP_DIR_OBJ.cleanup()

    @staticmethod
    def _df_to_csv_bytes(df: pd.DataFrame) -> io.BytesIO:
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        return buf

    def test_01_sqlite_backend_selected_and_health_ok(self) -> None:
        self.assertEqual(get_db_backend(), "sqlite")
        info = get_storage_info()
        self.assertTrue(info["is_temporary_demo"])
        self.assertEqual(info["location"], _TEMP_SQLITE_PATH)
        self.assertTrue(os.path.exists(_TEMP_SQLITE_PATH))

        conn_info = test_connection()
        self.assertEqual(conn_info.get("db_backend"), "sqlite")
        self.assertEqual(conn_info.get("ok"), 1)

        client = self.app.test_client()
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        hjson = health.get_json()
        self.assertEqual(hjson["status"], "ok")
        self.assertEqual(hjson["database_backend"], "sqlite")
        self.assertTrue(hjson["temporary_demo"])
        self.assertEqual(hjson["model_features"], 55)

        # Temporary storage warning appears on login & signup pages
        self.assertIn(b"Demo Mode (Temporary SQLite Storage)", client.get("/").data)
        self.assertIn(b"Demo Mode (Temporary SQLite Storage)", client.get("/signup").data)

    def test_02_sqlite_auth_crud_predictions_comparison_and_signals(self) -> None:
        client = self.app.test_client()
        email = f"demo_{uuid.uuid4().hex[:8]}@college.edu"
        password = "DemoPassword123!"

        # Signup + password hashing + duplicate email handling
        signup_payload = {
            "full_name": "Demo Presenter",
            "role": "Researcher",
            "email": email,
            "phone": "9876543210",
            "password": password,
            "confirm_password": password,
        }
        self.assertEqual(client.post("/signup", json=signup_payload).status_code, 201)
        self.assertEqual(client.post("/signup", json=signup_payload).status_code, 409)

        stored = get_user_by_email(email)
        self.assertIsNotNone(stored)
        self.assertNotEqual(stored["password_hash"], password)
        self.assertTrue(check_password_hash(stored["password_hash"], password))

        # Invalid & valid login
        self.assertEqual(
            client.post("/login", json={"email": email, "password": "wrong"}).status_code,
            401,
        )
        self.assertEqual(
            client.post("/login", json={"email": email, "password": password}).status_code,
            200,
        )

        # Dashboard shows temporary SQLite banner + Milestone 4 performance metrics
        dash = client.get("/dashboard")
        self.assertEqual(dash.status_code, 200)
        self.assertIn(b"Demo Mode (Temporary SQLite Storage)", dash.data)
        self.assertIn(b"Model Performance Dashboard", dash.data)

        # Two predictions (Normal + OSA) -> persistence, AHI tier, explanation, PDF, comparison
        r1 = client.post(
            "/predict",
            data={
                "patient_id": "DEMO-01",
                "patient_name": "Demo Normal",
                "age": "33",
                "gender": "Female",
                "psg_file": (self._df_to_csv_bytes(self.normal_row_df), "norm.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r1.status_code, 200)
        d1 = r1.get_json()
        self.assertEqual(d1["prediction"], "Normal")

        r2 = client.post(
            "/predict",
            data={
                "patient_id": "DEMO-02",
                "patient_name": "Demo OSA",
                "age": "54",
                "gender": "Male",
                "psg_file": (self._df_to_csv_bytes(self.osa_row_df), "osa.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r2.status_code, 200)
        d2 = r2.get_json()
        self.assertEqual(d2["prediction"], "OSA")
        self.assertEqual(d2["explanation"]["feature_count"], 55)

        # Patient CRUD & Search
        self.assertEqual(client.get("/api/patients?q=Demo%20OSA").get_json()["count"], 1)
        edit_res = client.put(
            "/api/patients/DEMO-01",
            json={"patient_name": "Demo Normal Edited", "age": 34, "gender": "Female"},
        )
        self.assertEqual(edit_res.status_code, 200)
        self.assertEqual(edit_res.get_json()["patient"]["age"], 34)

        # Comparison & PDF
        cmp_res = client.get(
            f"/api/predictions/compare?left_id={d1['prediction_id']}&right_id={d2['prediction_id']}"
        )
        self.assertEqual(cmp_res.status_code, 200)
        self.assertTrue(cmp_res.get_json()["summary"]["prediction_changed"])

        pdf_res = client.get("/patient/DEMO-02/report.pdf")
        self.assertEqual(pdf_res.status_code, 200)
        self.assertTrue(pdf_res.data.startswith(b"%PDF-"))

        # Signal visualization
        t = np.linspace(0.0, 1.0, 20)
        sig_df = pd.DataFrame({"time_sec": t, "ecg": np.sin(t), "spo2": np.full(20, 96.0)})
        sig_res = client.post(
            "/api/signals/visualize",
            data={"signal_file": (self._df_to_csv_bytes(sig_df), "demo_sig.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(sig_res.status_code, 200)
        self.assertEqual([c["channel"] for c in sig_res.get_json()["channels"]], ["ECG", "SpO2"])

        # Delete cascade & logout
        self.assertEqual(client.delete("/api/patients/DEMO-01").status_code, 200)
        self.assertEqual(client.get("/patient/DEMO-01").status_code, 404)
        self.assertEqual(client.get("/logout").status_code, 302)
        self.assertEqual(client.get("/dashboard").status_code, 302)

    def test_03_live_http_server_with_sqlite_demo(self) -> None:
        server = make_server("127.0.0.1", 0, self.app)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

        try:
            with opener.open(f"{base_url}/health", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                h = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(h["database_backend"], "sqlite")
            self.assertTrue(h["temporary_demo"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
