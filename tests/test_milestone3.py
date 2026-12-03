import http.cookiejar
import io
import json
import math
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
import pymongo
import torch
from werkzeug.security import check_password_hash
from werkzeug.serving import make_server

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import classify_ahi_severity, create_app, run_osa_inference  # noqa: E402
from database import get_db_cursor, get_user_by_email, init_db, test_connection  # noqa: E402


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Milestone3TestSuite(unittest.TestCase):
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
        # Clean up any test users created during the suite (cascades to patients & predictions)
        if cls.created_emails:
            with get_db_cursor() as cursor:
                placeholders = ", ".join(["%s"] * len(cls.created_emails))
                cursor.execute(
                    f"DELETE FROM users WHERE email IN ({placeholders})",
                    tuple(cls.created_emails),
                )

    def _new_user_payload(self, tag: str) -> dict:
        uid = uuid.uuid4().hex[:8]
        email = f"m3_{tag}_{uid}@example.com"
        self.created_emails.append(email)
        return {
            "full_name": f"Dr Test {tag}",
            "role": "Doctor",
            "email": email,
            "phone": "9876543210",
            "password": "StrongPass123!",
            "confirm_password": "StrongPass123!",
        }

    def _signup_and_login(self, client, tag: str) -> dict:
        payload = self._new_user_payload(tag)
        resp = client.post("/signup", json=payload)
        self.assertEqual(resp.status_code, 201, resp.get_data(as_text=True))

        login_resp = client.post(
            "/login",
            json={"email": payload["email"], "password": payload["password"]},
        )
        self.assertEqual(login_resp.status_code, 200, login_resp.get_data(as_text=True))
        return payload

    @staticmethod
    def _df_to_csv_bytes(df: pd.DataFrame) -> io.BytesIO:
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        return buf

    @staticmethod
    def _df_to_xlsx_bytes(df: pd.DataFrame) -> io.BytesIO:
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        buf.seek(0)
        return buf

    # ------------------------------------------------------------------
    # 1. MySQL Connection & Schema
    # ------------------------------------------------------------------
    def test_01_mysql_connection_and_tables(self) -> None:
        info = test_connection()
        self.assertEqual(info.get("db_name"), "osa_detection")
        self.assertEqual(info.get("ok"), 1)

        with get_db_cursor(dictionary=True) as cursor:
            cursor.execute("SHOW TABLES")
            tables = {list(r.values())[0] for r in cursor.fetchall()}
        self.assertTrue({"users", "patients", "predictions"}.issubset(tables))

    # ------------------------------------------------------------------
    # 2. Model Bundle & 55-Feature Verification
    # ------------------------------------------------------------------
    def test_02_model_checkpoint_and_features(self) -> None:
        bundle = self.app.config["MODEL_BUNDLE"]
        self.assertEqual(len(bundle["feature_columns"]), 55)
        self.assertEqual(bundle["model"].input_features, 55)
        self.assertEqual(bundle["imputer"].n_features_in_, 55)
        self.assertEqual(bundle["scaler"].n_features_in_, 55)
        self.assertTrue(
            set(bundle["feature_columns"]).isdisjoint(set(bundle["clinical_columns"]))
        )
        self.assertTrue(
            set(bundle["feature_columns"]).isdisjoint({"subject_id", "study_type", "osa_status"})
        )

    # ------------------------------------------------------------------
    # 3. Authentication, Password Hashing & Route Protection
    # ------------------------------------------------------------------
    def test_03_auth_lifecycle_and_protected_routes(self) -> None:
        client = self.app.test_client()

        # Protected HTML routes redirect unauthenticated visitors to /
        for route in ["/dashboard", "/add-patient", "/records", "/analysis"]:
            res = client.get(route)
            self.assertEqual(res.status_code, 302, f"Expected redirect on {route}")
            self.assertTrue(res.headers["Location"].endswith("/"))

        # Protected API routes return 401 JSON
        for method, route in [
            ("GET", "/api/patients"),
            ("GET", "/patient/NONEXISTENT"),
            ("POST", "/predict"),
            ("PUT", "/api/patients/NONEXISTENT"),
            ("DELETE", "/api/patients/NONEXISTENT"),
        ]:
            res = client.open(route, method=method)
            self.assertEqual(res.status_code, 401, f"Expected 401 on {method} {route}")

        # Validation failures on signup
        bad_payload = self._new_user_payload("bad")
        bad_payload["password"] = "123"
        bad_payload["confirm_password"] = "123"
        self.assertEqual(client.post("/signup", json=bad_payload).status_code, 400)

        bad_role = self._new_user_payload("badrole")
        bad_role["role"] = "Admin"
        self.assertEqual(client.post("/signup", json=bad_role).status_code, 400)

        # Valid signup + password hash verification + duplicate prevention
        user_data = self._new_user_payload("auth")
        res = client.post("/signup", json=user_data)
        self.assertEqual(res.status_code, 201)

        dup_res = client.post("/signup", json=user_data)
        self.assertEqual(dup_res.status_code, 409)

        stored_user = get_user_by_email(user_data["email"])
        self.assertIsNotNone(stored_user)
        self.assertNotEqual(stored_user["password_hash"], user_data["password"])
        self.assertTrue(check_password_hash(stored_user["password_hash"], user_data["password"]))

        # Wrong password rejected
        wrong_login = client.post(
            "/login",
            json={"email": user_data["email"], "password": "WrongPassword999"},
        )
        self.assertEqual(wrong_login.status_code, 401)

        # Valid login grants access
        ok_login = client.post(
            "/login",
            json={"email": user_data["email"], "password": user_data["password"]},
        )
        self.assertEqual(ok_login.status_code, 200)
        dash = client.get("/dashboard")
        self.assertEqual(dash.status_code, 200)
        self.assertIn(user_data["full_name"].encode("utf-8"), dash.data)

        # Logout clears session & re-blocks protected routes
        out = client.get("/logout")
        self.assertEqual(out.status_code, 302)
        self.assertEqual(client.get("/dashboard").status_code, 302)
        self.assertEqual(client.get("/api/patients").status_code, 401)

    # ------------------------------------------------------------------
    # 4. 55-Feature Model Prediction, Diagnostic Isolation & Validation
    # ------------------------------------------------------------------
    def test_04_prediction_55_features_isolation_and_history(self) -> None:
        client = self.app.test_client()
        self._signup_and_login(client, "pred")

        # (A) Upload strictly 55-feature Normal CSV (SUBJECT-1126)
        csv_55_normal = self._df_to_csv_bytes(self.normal_row_df[self.feature_columns])
        res_normal = client.post(
            "/predict",
            data={
                "patient_id": "PAT-1126",
                "patient_name": "Normal Subject",
                "age": "34",
                "gender": "Male",
                "psg_file": (csv_55_normal, "subject_1126_55f.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res_normal.status_code, 200, res_normal.get_data(as_text=True))
        d_norm = res_normal.get_json()
        self.assertEqual(d_norm["prediction"], "Normal")
        self.assertLess(d_norm["probability"], 50.0)
        self.assertIsNone(d_norm["clinical_ahi"])
        self.assertIsNone(d_norm["ahi_severity"])

        # (B) Upload full CSV (all 77 columns including AHI/clinical columns) for same SUBJECT-1126
        # Verify model logit & probability are IDENTICAL (diagnostic columns excluded from model inputs!)
        csv_full_normal = self._df_to_csv_bytes(self.normal_row_df)
        res_normal_full = client.post(
            "/predict",
            data={
                "patient_id": "PAT-1126",
                "patient_name": "Normal Subject",
                "age": "34",
                "gender": "Male",
                "psg_file": (csv_full_normal, "subject_1126_full.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res_normal_full.status_code, 200, res_normal_full.get_data(as_text=True))
        d_norm_full = res_normal_full.get_json()
        self.assertAlmostEqual(d_norm_full["raw_logit"], d_norm["raw_logit"], places=5)
        self.assertAlmostEqual(d_norm_full["raw_probability"], d_norm["raw_probability"], places=5)
        self.assertAlmostEqual(d_norm_full["clinical_ahi"], float(self.normal_row_df["ahi_tst"].iloc[0]), places=2)
        self.assertEqual(d_norm_full["ahi_severity"], classify_ahi_severity(float(self.normal_row_df["ahi_tst"].iloc[0])))

        # (C) Prediction history persisted (2 predictions for PAT-1126)
        hist_res = client.get("/api/patients/PAT-1126/history")
        self.assertEqual(hist_res.status_code, 200)
        hist_json = hist_res.get_json()
        self.assertEqual(hist_json["count"], 2)

        # (D) Upload 55-feature OSA CSV (SUBJECT-0042) with one NaN numeric feature -> imputer handles it
        osa_55_df = self.osa_row_df[self.feature_columns].copy()
        osa_55_df.iloc[0, osa_55_df.columns.get_loc("heart_rate_mean")] = np.nan
        csv_osa_nan = self._df_to_csv_bytes(osa_55_df)
        res_osa = client.post(
            "/predict",
            data={
                "patient_id": "PAT-0042",
                "patient_name": "OSA Subject",
                "age": "52",
                "gender": "Female",
                "psg_file": (csv_osa_nan, "subject_0042_55f_imputed.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res_osa.status_code, 200, res_osa.get_data(as_text=True))
        d_osa = res_osa.get_json()
        self.assertEqual(d_osa["prediction"], "OSA")
        self.assertGreater(d_osa["probability"], 50.0)

        # Verify analysis page renders result, clinical separation, and history
        analysis_res = client.get("/analysis?patient_id=PAT-1126")
        self.assertEqual(analysis_res.status_code, 200)
        self.assertIn(b"Clinical AHI Reference (Separate from Model Inputs)", analysis_res.data)
        self.assertIn(b"Prediction History", analysis_res.data)
        self.assertIn(b"subject_1126_55f.csv", analysis_res.data)
        self.assertIn(b"subject_1126_full.csv", analysis_res.data)

        # (E) Validation errors on malformed uploads
        missing_col_df = self.normal_row_df[self.feature_columns[:-2]]
        res_missing = client.post(
            "/predict",
            data={
                "patient_id": "PAT-ERR1",
                "patient_name": "Error Case",
                "age": "40",
                "gender": "Male",
                "psg_file": (self._df_to_csv_bytes(missing_col_df), "missing.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res_missing.status_code, 400)
        self.assertIn("Missing required PSG model features", res_missing.get_json()["error"])

        bad_num_df = self.normal_row_df[self.feature_columns].copy()
        bad_num_df["heart_rate_mean"] = "not-a-number"
        res_bad_num = client.post(
            "/predict",
            data={
                "patient_id": "PAT-ERR2",
                "patient_name": "Error Case",
                "age": "40",
                "gender": "Male",
                "psg_file": (self._df_to_csv_bytes(bad_num_df), "badnum.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res_bad_num.status_code, 400)
        self.assertIn("heart_rate_mean", res_bad_num.get_json()["error"])

        two_rows_df = pd.concat([self.normal_row_df[self.feature_columns], self.osa_row_df[self.feature_columns]])
        res_two = client.post(
            "/predict",
            data={
                "patient_id": "PAT-ERR3",
                "patient_name": "Error Case",
                "age": "40",
                "gender": "Male",
                "psg_file": (self._df_to_csv_bytes(two_rows_df), "tworows.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res_two.status_code, 400)

    # ------------------------------------------------------------------
    # 5. Patient CRUD, Search & User Isolation
    # ------------------------------------------------------------------
    def test_05_patient_crud_search_and_isolation(self) -> None:
        client_a = self.app.test_client()
        self._signup_and_login(client_a, "userA")

        # Register patient without PSG upload
        reg = client_a.post(
            "/api/patients",
            json={
                "patient_id": "REG-101",
                "patient_name": "Alice Sleep",
                "age": 41,
                "gender": "Female",
            },
        )
        self.assertEqual(reg.status_code, 201, reg.get_data(as_text=True))

        # Add second patient via prediction
        res_pred = client_a.post(
            "/predict",
            data={
                "patient_id": "REG-202",
                "patient_name": "Bob Apnea",
                "age": 55,
                "gender": "Male",
                "psg_file": (self._df_to_csv_bytes(self.osa_row_df[self.feature_columns]), "bob.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res_pred.status_code, 200)

        # Search by name and by result
        s_alice = client_a.get("/api/patients?q=Alice").get_json()
        self.assertEqual(s_alice["count"], 1)
        self.assertEqual(s_alice["patients"][0]["patient_id"], "REG-101")

        s_osa = client_a.get("/records?q=OSA")
        self.assertEqual(s_osa.status_code, 200)
        self.assertIn(b"Bob Apnea", s_osa.data)
        self.assertNotIn(b"Alice Sleep", s_osa.data)

        # Edit patient
        edit_res = client_a.put(
            "/api/patients/REG-101",
            json={
                "patient_id": "REG-101-UPDATED",
                "patient_name": "Alice Sleep Updated",
                "age": 42,
                "gender": "Female",
            },
        )
        self.assertEqual(edit_res.status_code, 200, edit_res.get_data(as_text=True))
        self.assertEqual(edit_res.get_json()["patient"]["age"], 42)

        # User B isolation check
        client_b = self.app.test_client()
        self._signup_and_login(client_b, "userB")
        self.assertEqual(client_b.get("/patient/REG-202").status_code, 404)
        self.assertEqual(client_b.delete("/api/patients/REG-202").status_code, 404)
        self.assertEqual(client_b.get("/api/patients").get_json()["count"], 0)

        # Delete patient (cascades predictions)
        del_res = client_a.delete("/api/patients/REG-202")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(client_a.get("/patient/REG-202").status_code, 404)

        # Parameterized SQL search resists SQL injection payload
        sqli = client_a.get("/api/patients?q=' OR '1'='1").get_json()
        self.assertEqual(sqli["count"], 0)

        # Excel (.xlsx) upload & empty-state analysis page for User B
        self.assertEqual(client_b.get("/analysis").status_code, 200)
        self.assertEqual(client_b.get("/records").status_code, 200)
        self.assertEqual(client_b.get("/add-patient").status_code, 200)

        xlsx_osa = self._df_to_xlsx_bytes(self.osa_row_df[self.feature_columns])
        res_xlsx = client_b.post(
            "/predict",
            data={
                "patient_id": "XLSX-01",
                "patient_name": "Excel Patient",
                "age": "48",
                "gender": "Male",
                "psg_file": (xlsx_osa, "patient_55f.xlsx"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res_xlsx.status_code, 200, res_xlsx.get_data(as_text=True))
        self.assertEqual(res_xlsx.get_json()["prediction"], "OSA")

    # ------------------------------------------------------------------
    # 6. MongoDB Preservation Check
    # ------------------------------------------------------------------
    def test_06_mongodb_preserved_untouched(self) -> None:
        with pymongo.MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=3000) as mongo_client:
            db = mongo_client["osa_detection"]
            self.assertEqual(db["users"].count_documents({}), 3)
            self.assertEqual(db["patients"].count_documents({}), 6)

    # ------------------------------------------------------------------
    # 7. Evaluation Artifacts, Sigmoid Probability, Parity & CSV Template
    # ------------------------------------------------------------------
    def test_07_evaluation_artifacts_parity_and_template(self) -> None:
        bundle = self.app.config["MODEL_BUNDLE"]
        self.assertEqual(bundle["model_metadata"].get("input_features"), 55)

        # Verify sigmoid(raw_logit) == raw_probability and exact parity with X_test.npy
        subj_test = np.load(os.path.join(BASE_DIR, "subject_ids_test.npy"), allow_pickle=True)
        X_test = np.load(os.path.join(BASE_DIR, "X_test.npy"))
        for idx in range(0, len(subj_test), 25):
            sid = subj_test[idx]
            row_df = self.df[self.df["subject_id"] == sid].iloc[0:1]
            res = run_osa_inference(row_df[self.feature_columns], bundle)
            expected_prob = 1.0 / (1.0 + math.exp(-res["raw_logit"]))
            self.assertAlmostEqual(res["raw_probability"], expected_prob, places=6)
            self.assertAlmostEqual(res["probability"], round(expected_prob * 100.0, 2), places=2)
            with torch.no_grad():
                ref_logit = float(
                    bundle["model"](torch.tensor(X_test[idx : idx + 1], dtype=torch.float32)).squeeze().item()
                )
            self.assertAlmostEqual(res["raw_logit"], ref_logit, places=5)

        client = self.app.test_client()
        self.assertEqual(client.get("/psg-template.csv").status_code, 302)
        self.assertEqual(client.get("/evaluation-graphs/confusion_matrix.png").status_code, 302)

        self._signup_and_login(client, "eval")

        # CSV template contains exact 55 columns in exact order
        tpl_res = client.get("/psg-template.csv")
        self.assertEqual(tpl_res.status_code, 200)
        header_cols = tpl_res.get_data(as_text=True).strip().split(",")
        self.assertEqual(header_cols, self.feature_columns)

        # Evaluation graphs are served as PNGs and reject invalid paths
        for graph_name in [
            "confusion_matrix.png",
            "roc_curve.png",
            "model_performance.png",
            "training_validation_loss.png",
        ]:
            with client.get(f"/evaluation-graphs/{graph_name}") as g_res:
                self.assertEqual(g_res.status_code, 200, graph_name)
                self.assertTrue(g_res.data.startswith(b"\x89PNG"))
        self.assertEqual(client.get("/evaluation-graphs/nonexistent.png").status_code, 404)
        self.assertEqual(client.get("/evaluation-graphs/../.env").status_code, 404)

        # /analysis displays actual metrics, graphs, and synthetic-data disclaimer
        analysis_res = client.get("/analysis")
        self.assertEqual(analysis_res.status_code, 200)
        body = analysis_res.get_data(as_text=True)
        self.assertIn("98.67%", body)
        self.assertIn("0.9993", body)
        self.assertIn("/evaluation-graphs/confusion_matrix.png", body)
        self.assertIn("/evaluation-graphs/roc_curve.png", body)
        self.assertIn("trained on synthetic data", body)
        self.assertIn("not clinically validated", body)

        # Register patient and verify /add-patient?patient_id=... prefills demographics
        client.post(
            "/api/patients",
            json={
                "patient_id": "PREFILL-01",
                "patient_name": "Prefill Patient",
                "age": 39,
                "gender": "Other",
            },
        )
        prefill_res = client.get("/add-patient?patient_id=PREFILL-01")
        self.assertEqual(prefill_res.status_code, 200)
        prefill_html = prefill_res.get_data(as_text=True)
        self.assertIn("Prefill Patient", prefill_html)
        self.assertIn('value="Other" selected', prefill_html)

    # ------------------------------------------------------------------
    # 8. Live Flask Server End-to-End HTTP Verification
    # ------------------------------------------------------------------
    def test_08_live_flask_server_end_to_end(self) -> None:
        server = make_server("127.0.0.1", 0, self.app)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"

        class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        no_redir_opener = urllib.request.build_opener(NoRedirectHandler())

        def req_json(path: str, method: str = "GET", payload: dict = None):
            data = json.dumps(payload).encode("utf-8") if payload is not None else None
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
            try:
                with opener.open(req, timeout=10) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        try:
            # 1. Protected route blocked before login
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                no_redir_opener.open(f"{base_url}/dashboard", timeout=5)
            self.assertEqual(ctx.exception.code, 302)

            # 2. Signup + duplicate signup + invalid login + valid login
            user = self._new_user_payload("live")
            s_code, _ = req_json("/signup", method="POST", payload=user)
            self.assertEqual(s_code, 201)
            dup_code, _ = req_json("/signup", method="POST", payload=user)
            self.assertEqual(dup_code, 409)

            bad_code, _ = req_json(
                "/login",
                method="POST",
                payload={"email": user["email"], "password": "WrongPassword!"},
            )
            self.assertEqual(bad_code, 401)

            ok_code, ok_body = req_json(
                "/login",
                method="POST",
                payload={"email": user["email"], "password": user["password"]},
            )
            self.assertEqual(ok_code, 200)
            self.assertEqual(ok_body["user"]["email"], user["email"])

            # 3. Live multipart CSV upload to /predict (strictly 55 features)
            boundary = f"----OSAWebBoundary{uuid.uuid4().hex}"
            csv_bytes = self.osa_row_df[self.feature_columns].to_csv(index=False).encode("utf-8")
            parts = []
            for field_name, field_val in [
                ("patient_id", "LIVE-001"),
                ("patient_name", "Live E2E Patient"),
                ("age", "54"),
                ("gender", "Male"),
            ]:
                parts.append(
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
                    f"{field_val}\r\n".encode("utf-8")
                )
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="psg_file"; filename="live_55f.csv"\r\n'
                f"Content-Type: text/csv\r\n\r\n".encode("utf-8")
                + csv_bytes
                + b"\r\n"
            )
            parts.append(f"--{boundary}--\r\n".encode("utf-8"))
            multipart_body = b"".join(parts)

            pred_req = urllib.request.Request(
                f"{base_url}/predict",
                data=multipart_body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with opener.open(pred_req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                pred_data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(pred_data["prediction"], "OSA")
            self.assertGreater(pred_data["probability"], 50.0)

            # 4. Search, Edit, View Analysis & Graph over live HTTP
            srch_code, srch_data = req_json("/api/patients?q=Live%20E2E")
            self.assertEqual(srch_code, 200)
            self.assertEqual(srch_data["count"], 1)

            put_code, put_data = req_json(
                "/api/patients/LIVE-001",
                method="PUT",
                payload={"patient_name": "Live E2E Updated", "age": 55, "gender": "Male"},
            )
            self.assertEqual(put_code, 200)
            self.assertEqual(put_data["patient"]["age"], 55)

            with opener.open(f"{base_url}/analysis?patient_id=LIVE-001", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
            self.assertIn("Live E2E Updated", html)
            self.assertIn("live_55f.csv", html)
            self.assertIn("98.67%", html)

            with opener.open(f"{base_url}/evaluation-graphs/roc_curve.png", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                self.assertTrue(resp.read().startswith(b"\x89PNG"))

            # 5. Delete patient & Logout
            del_code, _ = req_json("/api/patients/LIVE-001", method="DELETE")
            self.assertEqual(del_code, 200)

            out_code, _ = req_json("/logout", method="POST")
            self.assertEqual(out_code, 200)
            unauth_code, _ = req_json("/api/patients")
            self.assertEqual(unauth_code, 401)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
