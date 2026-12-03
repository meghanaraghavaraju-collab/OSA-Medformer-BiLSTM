import http.cookiejar
import io
import json
import os
import pickle
import sys
import threading
import unittest
import urllib.error
import urllib.request
import uuid

import numpy as np
import pandas as pd
from werkzeug.serving import make_server

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app  # noqa: E402
from database import get_db_cursor, init_db  # noqa: E402
from services import classify_ahi_details, compute_feature_explanation  # noqa: E402


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Milestone4TestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        init_db()
        cls.app = create_app(initialize_database=False)
        cls.app.config["TESTING"] = True

        cls.df = pd.read_csv(os.path.join(BASE_DIR, "data", "psg_dataset.csv"))
        with open(os.path.join(BASE_DIR, "feature_columns.pkl"), "rb") as f:
            cls.feature_columns = pickle.load(f)
        with open(os.path.join(BASE_DIR, "clinical_columns.pkl"), "rb") as f:
            cls.clinical_columns = pickle.load(f)

        cls.normal_row_df = cls.df[cls.df["subject_id"] == "SUBJECT-1126"].iloc[0:1]
        cls.osa_row_df = cls.df[cls.df["subject_id"] == "SUBJECT-0042"].iloc[0:1]
        cls.created_emails = []

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.created_emails:
            with get_db_cursor() as cursor:
                placeholders = ", ".join(["%s"] * len(cls.created_emails))
                cursor.execute(
                    f"DELETE FROM users WHERE email IN ({placeholders})",
                    tuple(cls.created_emails),
                )

    def _signup_and_login(self, client, tag: str) -> dict:
        uid = uuid.uuid4().hex[:8]
        email = f"m4_{tag}_{uid}@example.com"
        self.created_emails.append(email)
        payload = {
            "full_name": f"Dr M4 {tag}",
            "role": "Doctor",
            "email": email,
            "phone": "9876543210",
            "password": "StrongPass123!",
            "confirm_password": "StrongPass123!",
        }
        self.assertEqual(client.post("/signup", json=payload).status_code, 201)
        self.assertEqual(
            client.post("/login", json={"email": email, "password": payload["password"]}).status_code,
            200,
        )
        return payload

    @staticmethod
    def _df_to_csv_bytes(df: pd.DataFrame) -> io.BytesIO:
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        return buf

    # ------------------------------------------------------------------
    # 1. OSA Severity Classification (AHI-based, separate from model)
    # ------------------------------------------------------------------
    def test_01_osa_severity_classification(self) -> None:
        self.assertEqual(classify_ahi_details(2.1)["tier"], "Normal")
        self.assertEqual(classify_ahi_details(4.99)["label"], "Normal (<5)")
        self.assertEqual(classify_ahi_details(5.0)["tier"], "Mild")
        self.assertEqual(classify_ahi_details(14.9)["label"], "Mild (5-14.9)")
        self.assertEqual(classify_ahi_details(15.0)["tier"], "Moderate")
        self.assertEqual(classify_ahi_details(29.9)["label"], "Moderate (15-29.9)")
        self.assertEqual(classify_ahi_details(30.0)["tier"], "Severe")
        self.assertEqual(classify_ahi_details(62.4)["label"], "Severe (>=30)")
        with self.assertRaises(ValueError):
            classify_ahi_details(-1.0)

        # Verify /predict separates AHI severity from model probability across tiers
        client = self.app.test_client()
        self._signup_and_login(client, "ahi")
        for label_ahi, expected_tier in [(3.2, "Normal (<5)"), (10.5, "Mild (5-14.9)"), (22.0, "Moderate (15-29.9)"), (41.0, "Severe (>=30)")]:
            test_df = self.osa_row_df.copy()
            test_df["ahi_tst"] = label_ahi
            res = client.post(
                "/predict",
                data={
                    "patient_id": f"AHI-{int(label_ahi)}",
                    "patient_name": f"AHI Tier {label_ahi}",
                    "age": "50",
                    "gender": "Male",
                    "psg_file": (self._df_to_csv_bytes(test_df), "ahi_test.csv"),
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(body["ahi_severity"], expected_tier)
            self.assertEqual(body["ahi_details"]["label"], expected_tier)

        # Check analysis renders all 4 tier cards & active highlight
        ana = client.get("/analysis?patient_id=AHI-41")
        self.assertEqual(ana.status_code, 200)
        html = ana.get_data(as_text=True)
        self.assertIn("Clinical AHI Reference (Separate from Model Inputs)", html)
        self.assertIn("Severe (&gt;=30)", html)

    # ------------------------------------------------------------------
    # 2. AI Prediction Explanation (55 Features Integrated Gradients)
    # ------------------------------------------------------------------
    def test_02_ai_prediction_explanation(self) -> None:
        client = self.app.test_client()
        self._signup_and_login(client, "xai")

        res = client.post(
            "/predict",
            data={
                "patient_id": "XAI-001",
                "patient_name": "Explain Patient",
                "age": "47",
                "gender": "Female",
                "psg_file": (self._df_to_csv_bytes(self.osa_row_df[self.feature_columns]), "xai.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        pred_json = res.get_json()
        exp = pred_json["explanation"]
        self.assertEqual(exp["feature_count"], 55)
        self.assertEqual(len(exp["all_features"]), 55)
        self.assertLess(exp["completeness_error"], 0.1)

        explained_names = {item["feature"] for item in exp["all_features"]}
        self.assertEqual(explained_names, set(self.feature_columns))
        self.assertTrue(explained_names.isdisjoint(set(self.clinical_columns)))

        # API endpoint returns real explanation from MySQL snapshot
        api_exp = client.get("/api/patients/XAI-001/explanation")
        self.assertEqual(api_exp.status_code, 200)
        api_json = api_exp.get_json()
        self.assertEqual(api_json["explanation"]["feature_count"], 55)

        # Analysis page renders explanation section
        ana = client.get("/analysis?patient_id=XAI-001")
        self.assertEqual(ana.status_code, 200)
        html = ana.get_data(as_text=True)
        self.assertIn("AI Prediction Explanation (55-Feature Integrated Gradients)", html)
        self.assertIn("View All 55 Model Input Feature Attributions", html)

    # ------------------------------------------------------------------
    # 3. Downloadable PDF Reports
    # ------------------------------------------------------------------
    def test_03_downloadable_pdf_report(self) -> None:
        client = self.app.test_client()
        self.assertEqual(client.get("/patient/PDF-001/report.pdf").status_code, 302)

        self._signup_and_login(client, "pdf")
        res = client.post(
            "/predict",
            data={
                "patient_id": "PDF-001",
                "patient_name": "PDF Report Patient",
                "age": "58",
                "gender": "Male",
                "psg_file": (self._df_to_csv_bytes(self.osa_row_df), "pdf_full.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        pred_id = res.get_json()["prediction_id"]

        pdf_res = client.get(f"/patient/PDF-001/report.pdf?prediction_id={pred_id}")
        self.assertEqual(pdf_res.status_code, 200)
        self.assertEqual(pdf_res.mimetype, "application/pdf")
        self.assertIn("attachment; filename=OSA_Report_PDF-001.pdf", pdf_res.headers.get("Content-Disposition", ""))
        self.assertTrue(pdf_res.data.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", pdf_res.data[-64:])
        self.assertGreater(len(pdf_res.data), 5000)

        # Cross-user / non-existent patient returns 404
        self.assertEqual(client.get("/patient/DOES-NOT-EXIST/report.pdf").status_code, 404)

    # ------------------------------------------------------------------
    # 4. Model Performance Dashboard
    # ------------------------------------------------------------------
    def test_04_model_performance_dashboard(self) -> None:
        client = self.app.test_client()
        self._signup_and_login(client, "dash")

        dash = client.get("/dashboard")
        self.assertEqual(dash.status_code, 200)
        html = dash.get_data(as_text=True)
        self.assertIn("Model Performance Dashboard", html)
        self.assertIn("98.67%", html)
        self.assertIn("99.10%", html)
        self.assertIn("98.21%", html)
        self.assertIn("0.9993", html)
        self.assertIn("112 / 1 / 2 / 110", html)
        self.assertIn("/evaluation-graphs/confusion_matrix.png", html)
        self.assertIn("/evaluation-graphs/roc_curve.png", html)
        self.assertIn("/evaluation-graphs/model_performance.png", html)
        self.assertIn("/evaluation-graphs/training_validation_loss.png", html)

    # ------------------------------------------------------------------
    # 5. Patient History & Record Comparison (MySQL Data)
    # ------------------------------------------------------------------
    def test_05_patient_history_and_comparison(self) -> None:
        client = self.app.test_client()
        self._signup_and_login(client, "cmp")

        r1 = client.post(
            "/predict",
            data={
                "patient_id": "CMP-001",
                "patient_name": "Compare Subject",
                "age": "45",
                "gender": "Male",
                "psg_file": (self._df_to_csv_bytes(self.normal_row_df), "visit1_normal.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r1.status_code, 200)
        id1 = r1.get_json()["prediction_id"]

        r2 = client.post(
            "/predict",
            data={
                "patient_id": "CMP-001",
                "patient_name": "Compare Subject",
                "age": "45",
                "gender": "Male",
                "psg_file": (self._df_to_csv_bytes(self.osa_row_df), "visit2_osa.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r2.status_code, 200)
        id2 = r2.get_json()["prediction_id"]

        # Historical snapshot inspection
        snap = client.get(f"/analysis?patient_id=CMP-001&prediction_id={id1}")
        self.assertEqual(snap.status_code, 200)
        snap_html = snap.get_data(as_text=True)
        self.assertIn(f"Snapshot #{id1}", snap_html)
        self.assertIn("Compare Two Records (Actual MySQL Data)", snap_html)

        # Comparison API returns actual deltas between id1 and id2
        cmp_res = client.get(f"/api/predictions/compare?left_id={id1}&right_id={id2}")
        self.assertEqual(cmp_res.status_code, 200)
        cmp_json = cmp_res.get_json()
        self.assertTrue(cmp_json["summary"]["prediction_changed"])
        self.assertGreater(cmp_json["summary"]["probability_delta"], 50.0)
        self.assertEqual(len(cmp_json["physiological_differences"]), 53)  # 55 minus 2 categorical features

        # Cross-user isolation on compare API
        client_other = self.app.test_client()
        self._signup_and_login(client_other, "cmp_other")
        self.assertEqual(
            client_other.get(f"/api/predictions/compare?left_id={id1}&right_id={id2}").status_code,
            404,
        )

    # ------------------------------------------------------------------
    # 6. PSG Signal Visualization (Validated CSV Upload)
    # ------------------------------------------------------------------
    def test_06_psg_signal_visualization(self) -> None:
        client = self.app.test_client()
        self.assertEqual(client.get("/signals").status_code, 302)
        self.assertEqual(client.post("/api/signals/visualize").status_code, 401)

        self._signup_and_login(client, "sig")
        sig_page = client.get("/signals")
        self.assertEqual(sig_page.status_code, 200)
        self.assertIn(b"PSG Signal Visualization", sig_page.data)

        tpl = client.get("/signals-template.csv")
        self.assertEqual(tpl.status_code, 200)
        self.assertEqual(tpl.get_data(as_text=True).strip(), "time_sec,ecg,eeg,spo2,respiratory")

        # Valid 2-channel signal CSV (ecg + spo2 only -> must NOT fabricate eeg or respiratory!)
        t = np.linspace(0.0, 2.0, 40)
        sig_df = pd.DataFrame(
            {
                "time_sec": t,
                "ecg": np.sin(2 * np.pi * 1.2 * t),
                "spo2": np.linspace(98.0, 94.0, 40),
            }
        )
        vis_res = client.post(
            "/api/signals/visualize",
            data={"signal_file": (self._df_to_csv_bytes(sig_df), "sample_signals.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(vis_res.status_code, 200, vis_res.get_data(as_text=True))
        vis_json = vis_res.get_json()
        self.assertEqual(vis_json["raw_sample_count"], 40)
        self.assertEqual([c["channel"] for c in vis_json["channels"]], ["ECG", "SpO2"])
        self.assertEqual(vis_json["channels"][1]["stats"]["min"], 94.0)
        self.assertEqual(vis_json["channels"][1]["stats"]["max"], 98.0)

        # Validation failures: too few rows, invalid SpO2 > 100, unknown channels
        short_df = sig_df.iloc[:5]
        self.assertEqual(
            client.post(
                "/api/signals/visualize",
                data={"signal_file": (self._df_to_csv_bytes(short_df), "short.csv")},
                content_type="multipart/form-data",
            ).status_code,
            400,
        )

        bad_spo2_df = sig_df.copy()
        bad_spo2_df.loc[0, "spo2"] = 115.0
        self.assertEqual(
            client.post(
                "/api/signals/visualize",
                data={"signal_file": (self._df_to_csv_bytes(bad_spo2_df), "bad_spo2.csv")},
                content_type="multipart/form-data",
            ).status_code,
            400,
        )

        unknown_df = pd.DataFrame({"time_sec": t, "unknown_sensor": np.zeros(40)})
        self.assertEqual(
            client.post(
                "/api/signals/visualize",
                data={"signal_file": (self._df_to_csv_bytes(unknown_df), "unknown.csv")},
                content_type="multipart/form-data",
            ).status_code,
            400,
        )

    # ------------------------------------------------------------------
    # 7. Live Flask Server End-to-End Verification (All 6 Features)
    # ------------------------------------------------------------------
    def test_07_live_server_milestone4_end_to_end(self) -> None:
        server = make_server("127.0.0.1", 0, self.app)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"

        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

        def post_multipart(path: str, fields: dict, file_field: str, filename: str, file_bytes: bytes, content_type: str = "text/csv"):
            boundary = f"----M4Boundary{uuid.uuid4().hex}"
            parts = []
            for k, v in fields.items():
                parts.append(
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
                )
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
                f"Content-Type: {content_type}\r\n\r\n".encode("utf-8") + file_bytes + b"\r\n"
            )
            parts.append(f"--{boundary}--\r\n".encode("utf-8"))
            req = urllib.request.Request(
                f"{base_url}{path}",
                data=b"".join(parts),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with opener.open(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        try:
            uid = uuid.uuid4().hex[:8]
            email = f"m4_live_{uid}@example.com"
            self.created_emails.append(email)
            user_payload = {
                "full_name": "Dr M4 Live",
                "role": "Doctor",
                "email": email,
                "phone": "9876543210",
                "password": "StrongPass123!",
                "confirm_password": "StrongPass123!",
            }
            for endpoint, body in [("/signup", user_payload), ("/login", {"email": email, "password": user_payload["password"]})]:
                req = urllib.request.Request(
                    f"{base_url}{endpoint}",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req, timeout=10) as resp:
                    self.assertIn(resp.status, (200, 201))

            # Dashboard performance check
            with opener.open(f"{base_url}/dashboard", timeout=10) as resp:
                dash_html = resp.read().decode("utf-8")
            self.assertIn("Model Performance Dashboard", dash_html)
            self.assertIn("98.67%", dash_html)

            # Two live predictions for comparison + explanation + PDF
            _, p1 = post_multipart(
                "/predict",
                {"patient_id": "M4-LIVE-1", "patient_name": "Live Normal", "age": "35", "gender": "Female"},
                "psg_file",
                "live_norm.csv",
                self.normal_row_df.to_csv(index=False).encode("utf-8"),
            )
            _, p2 = post_multipart(
                "/predict",
                {"patient_id": "M4-LIVE-2", "patient_name": "Live OSA", "age": "56", "gender": "Male"},
                "psg_file",
                "live_osa.csv",
                self.osa_row_df.to_csv(index=False).encode("utf-8"),
            )
            self.assertEqual(p1["prediction"], "Normal")
            self.assertEqual(p2["prediction"], "OSA")

            # Live AI explanation endpoint
            with opener.open(f"{base_url}/api/patients/M4-LIVE-2/explanation", timeout=10) as resp:
                exp_data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(exp_data["explanation"]["feature_count"], 55)

            # Live PDF download
            with opener.open(f"{base_url}/patient/M4-LIVE-2/report.pdf", timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("Content-Type"), "application/pdf")
                pdf_bytes = resp.read()
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))

            # Live Comparison endpoint
            with opener.open(
                f"{base_url}/api/predictions/compare?left_id={p1['prediction_id']}&right_id={p2['prediction_id']}",
                timeout=10,
            ) as resp:
                cmp_data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(cmp_data["summary"]["prediction_changed"])

            # Live PSG Signal upload & visualization API
            t = np.linspace(0.0, 1.0, 25)
            sig_csv = pd.DataFrame(
                {
                    "time_sec": t,
                    "ecg": np.sin(2 * np.pi * t),
                    "eeg": np.cos(4 * np.pi * t),
                    "spo2": np.full(25, 97.5),
                    "respiratory": np.sin(np.pi * t),
                }
            ).to_csv(index=False).encode("utf-8")
            s_code, s_json = post_multipart("/api/signals/visualize", {}, "signal_file", "live_signals.csv", sig_csv)
            self.assertEqual(s_code, 200)
            self.assertEqual([c["channel"] for c in s_json["channels"]], ["ECG", "EEG", "SpO2", "Respiratory"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
