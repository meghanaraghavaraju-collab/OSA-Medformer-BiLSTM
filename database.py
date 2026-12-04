import json
import os
import re
import sqlite3
import tempfile
from contextlib import contextmanager
from decimal import Decimal
from typing import Any, Dict, Iterator, List, Optional

from dotenv import load_dotenv

try:
    import mysql.connector
    from mysql.connector import Error as MySQLError
    from mysql.connector import pooling
except ImportError:  # pragma: no cover - optional when running SQLite-only demo
    mysql = None  # type: ignore[assignment]
    MySQLError = Exception  # type: ignore[assignment,misc]
    pooling = None  # type: ignore[assignment]


_ENV_LOADED = False
_POOL: Optional[Any] = None
_POOL_SIGNATURE: Optional[tuple] = None


class DatabaseError(RuntimeError):
    """Raised when a database configuration, connection, or query error occurs."""


class DuplicateRecordError(DatabaseError):
    """Raised when attempting to insert or rename to a duplicate unique key."""


def _ensure_env_loaded() -> None:
    global _ENV_LOADED
    if not _ENV_LOADED:
        load_dotenv(override=False)
        _ENV_LOADED = True


def get_db_backend() -> str:
    """Select active database backend: 'sqlite' (Render/demo) or 'mysql' (local)."""
    _ensure_env_loaded()
    explicit = os.environ.get("DB_BACKEND", "").strip().lower()
    if explicit == "sqlite":
        return "sqlite"
    if explicit == "mysql":
        return "mysql"

    is_render = os.environ.get("RENDER", "").strip().lower() in {"1", "true", "yes"}
    has_sqlite_path = bool(os.environ.get("SQLITE_DB_PATH", "").strip())
    if is_render or has_sqlite_path:
        return "sqlite"
    if os.environ.get("MYSQL_USER", "").strip():
        return "mysql"
    return "sqlite"


def get_sqlite_db_path() -> str:
    """Return path to temporary demo SQLite database (defaults to OS temp directory)."""
    _ensure_env_loaded()
    custom_path = os.environ.get("SQLITE_DB_PATH", "").strip()
    if custom_path:
        parent = os.path.dirname(os.path.abspath(custom_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        return custom_path
    return os.path.join(tempfile.gettempdir(), "osa_detection_demo.db")


def get_storage_info() -> Dict[str, Any]:
    """Return non-sensitive metadata about the active database backend."""
    backend = get_db_backend()
    if backend == "sqlite":
        return {
            "backend": "sqlite",
            "is_temporary_demo": True,
            "location": get_sqlite_db_path(),
        }
    return {
        "backend": "mysql",
        "is_temporary_demo": False,
        "location": os.environ.get("MYSQL_DATABASE", "osa_detection").strip() or "osa_detection",
    }


class _SQLiteCursorAdapter:
    """Adapter translating %s placeholders and dictionary cursor mode for sqlite3."""

    def __init__(self, cursor: sqlite3.Cursor, dictionary: bool = False) -> None:
        self._cursor = cursor
        self._dictionary = dictionary

    @property
    def lastrowid(self) -> int:
        return int(self._cursor.lastrowid or 0)

    @property
    def rowcount(self) -> int:
        return int(self._cursor.rowcount)

    def execute(self, sql: str, params: Any = None) -> "_SQLiteCursorAdapter":
        adapted_sql = sql.replace("%s", "?")
        if params is None:
            self._cursor.execute(adapted_sql)
        else:
            self._cursor.execute(adapted_sql, params)
        return self

    def fetchone(self) -> Optional[Any]:
        row = self._cursor.fetchone()
        if row is None:
            return None
        return dict(row) if self._dictionary else tuple(row)

    def fetchall(self) -> List[Any]:
        rows = self._cursor.fetchall()
        if self._dictionary:
            return [dict(r) for r in rows]
        return [tuple(r) for r in rows]

    def close(self) -> None:
        self._cursor.close()


class _SQLiteConnectionAdapter:
    """Adapter providing MySQL-compatible cursor/commit/rollback methods on sqlite3."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def cursor(self, dictionary: bool = False) -> _SQLiteCursorAdapter:
        return _SQLiteCursorAdapter(self._conn.cursor(), dictionary=dictionary)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()

    def is_connected(self) -> bool:
        return True


def _validate_identifier(identifier: str, label: str) -> str:
    if not identifier or not re.fullmatch(r"[A-Za-z0-9_]+", identifier):
        raise DatabaseError(
            f"Invalid {label}: {identifier!r}. Only letters, digits, and underscores are allowed."
        )
    return identifier


def get_db_config(include_database: bool = True) -> Dict[str, Any]:
    """Read MySQL connection settings from environment variables."""
    _ensure_env_loaded()

    host = os.environ.get("MYSQL_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port_raw = os.environ.get("MYSQL_PORT", "3306").strip() or "3306"
    user = os.environ.get("MYSQL_USER", "").strip()
    password = os.environ.get("MYSQL_PASSWORD", "")
    database = os.environ.get("MYSQL_DATABASE", "osa_detection").strip() or "osa_detection"

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise DatabaseError(f"MYSQL_PORT must be an integer, got {port_raw!r}.") from exc

    if not user:
        raise DatabaseError("MYSQL_USER environment variable is not set.")

    _validate_identifier(database, "MYSQL_DATABASE")

    config: Dict[str, Any] = {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "charset": "utf8mb4",
        "collation": "utf8mb4_unicode_ci",
        "autocommit": False,
        "connection_timeout": 10,
    }
    if include_database:
        config["database"] = database
    return config


def reset_pool() -> None:
    """Reset the cached MySQL connection pool (e.g., after environment updates)."""
    global _POOL, _POOL_SIGNATURE
    _POOL = None
    _POOL_SIGNATURE = None


def _get_pool() -> Any:
    global _POOL, _POOL_SIGNATURE
    if mysql is None or pooling is None:
        raise DatabaseError("mysql-connector-python is not installed.")
    config = get_db_config(include_database=True)
    signature = (
        config["host"],
        config["port"],
        config["user"],
        config["password"],
        config["database"],
    )
    if _POOL is None or _POOL_SIGNATURE != signature:
        try:
            _POOL = pooling.MySQLConnectionPool(
                pool_name="osa_mysql_pool",
                pool_size=5,
                pool_reset_session=True,
                **config,
            )
            _POOL_SIGNATURE = signature
        except MySQLError as exc:
            raise DatabaseError(f"Failed to initialize MySQL connection pool: {exc}") from exc
    return _POOL


@contextmanager
def get_db_connection() -> Iterator[Any]:
    """Yield a managed database connection (SQLite demo or pooled MySQL)."""
    if get_db_backend() == "sqlite":
        raw_conn: Optional[sqlite3.Connection] = None
        try:
            raw_conn = sqlite3.connect(
                get_sqlite_db_path(),
                timeout=15.0,
                check_same_thread=False,
            )
            raw_conn.row_factory = sqlite3.Row
            raw_conn.execute("PRAGMA foreign_keys = ON")
            adapter = _SQLiteConnectionAdapter(raw_conn)
            yield adapter
            raw_conn.commit()
        except DatabaseError:
            if raw_conn is not None:
                raw_conn.rollback()
            raise
        except sqlite3.IntegrityError as exc:
            if raw_conn is not None:
                raw_conn.rollback()
            if "UNIQUE" in str(exc).upper():
                raise DuplicateRecordError(str(exc)) from exc
            raise DatabaseError(f"SQLite constraint error: {exc}") from exc
        except sqlite3.Error as exc:
            if raw_conn is not None:
                raw_conn.rollback()
            raise DatabaseError(f"SQLite operation failed: {exc}") from exc
        except Exception:
            if raw_conn is not None:
                raw_conn.rollback()
            raise
        finally:
            if raw_conn is not None:
                raw_conn.close()
        return

    conn = None
    try:
        conn = _get_pool().get_connection()
        yield conn
        conn.commit()
    except DatabaseError:
        if conn is not None and conn.is_connected():
            conn.rollback()
        raise
    except MySQLError as exc:
        if conn is not None and conn.is_connected():
            conn.rollback()
        raise DatabaseError(f"MySQL operation failed: {exc}") from exc
    except Exception:
        if conn is not None and conn.is_connected():
            conn.rollback()
        raise
    finally:
        if conn is not None and conn.is_connected():
            conn.close()


@contextmanager
def get_db_cursor(dictionary: bool = True) -> Iterator[Any]:
    """Yield a cursor wrapped in a managed transaction."""
    with get_db_connection() as conn:
        cursor = conn.cursor(dictionary=dictionary)
        try:
            yield cursor
        finally:
            cursor.close()


def test_connection() -> Dict[str, Any]:
    """Verify live database connectivity for the active backend."""
    if get_db_backend() == "sqlite":
        with get_db_cursor(dictionary=True) as cursor:
            cursor.execute("SELECT sqlite_version() AS sqlite_version, 1 AS ok")
            row = cursor.fetchone() or {}
            db_path = get_sqlite_db_path()
            return {
                "db_backend": "sqlite",
                "db_name": os.path.basename(db_path),
                "db_path": db_path,
                "sqlite_version": row.get("sqlite_version"),
                "ok": row.get("ok"),
            }

    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute("SELECT DATABASE() AS db_name, VERSION() AS mysql_version, 1 AS ok")
        row = cursor.fetchone()
        return dict(row) if row else {}


def _init_sqlite_db() -> None:
    """Create the temporary SQLite demo tables if they do not exist."""
    db_path = get_sqlite_db_path()
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(db_path, timeout=15.0, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                phone TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                created_by_user_id INTEGER NOT NULL,
                latest_prediction TEXT NULL,
                latest_probability REAL NULL,
                latest_clinical_ahi REAL NULL,
                latest_ahi_severity TEXT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (created_by_user_id, patient_id),
                FOREIGN KEY (created_by_user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_patients_user ON patients(created_by_user_id);
            CREATE INDEX IF NOT EXISTS idx_patients_name ON patients(patient_name);
            CREATE INDEX IF NOT EXISTS idx_patients_prediction ON patients(latest_prediction);

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_db_id INTEGER NOT NULL,
                user_id INTEGER NULL,
                prediction_label TEXT NOT NULL,
                probability_percent REAL NOT NULL,
                raw_probability REAL NOT NULL,
                raw_logit REAL NOT NULL,
                model_features_json TEXT NOT NULL,
                clinical_metrics_json TEXT NULL,
                ahi_tst REAL NULL,
                ahi_severity TEXT NULL,
                source_file TEXT NULL,
                model_version TEXT NOT NULL DEFAULT 'MedFormer-BiLSTM-55f',
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_db_id) REFERENCES patients(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_predictions_patient_time ON predictions(patient_db_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id);
            """
        )
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        raise DatabaseError(f"Failed to initialize SQLite demo database: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def init_db() -> None:
    """Create the database and required tables if they do not exist."""
    if get_db_backend() == "sqlite":
        _init_sqlite_db()
        return

    if mysql is None:
        raise DatabaseError("mysql-connector-python is not installed.")

    server_config = get_db_config(include_database=False)
    db_name = _validate_identifier(
        os.environ.get("MYSQL_DATABASE", "osa_detection").strip() or "osa_detection",
        "MYSQL_DATABASE",
    )

    conn = None
    cursor = None
    try:
        conn = mysql.connector.connect(**server_config)
        cursor = conn.cursor()
        cursor.execute(
            f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
            "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        cursor.execute(f"USE `{db_name}`")

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                full_name VARCHAR(150) NOT NULL,
                role VARCHAR(50) NOT NULL,
                email VARCHAR(255) NOT NULL,
                phone VARCHAR(30) NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                UNIQUE KEY uq_users_email (email)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS patients (
                id INT AUTO_INCREMENT PRIMARY KEY,
                patient_id VARCHAR(64) NOT NULL,
                patient_name VARCHAR(150) NOT NULL,
                age INT NOT NULL,
                gender VARCHAR(20) NOT NULL,
                created_by_user_id INT NOT NULL,
                latest_prediction VARCHAR(32) NULL,
                latest_probability DECIMAL(5,2) NULL,
                latest_clinical_ahi DECIMAL(6,2) NULL,
                latest_ahi_severity VARCHAR(50) NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                UNIQUE KEY uq_user_patient_id (created_by_user_id, patient_id),
                INDEX idx_patients_user (created_by_user_id),
                INDEX idx_patients_name (patient_name),
                INDEX idx_patients_prediction (latest_prediction),
                CONSTRAINT fk_patients_user
                    FOREIGN KEY (created_by_user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INT AUTO_INCREMENT PRIMARY KEY,
                patient_db_id INT NOT NULL,
                user_id INT NULL,
                prediction_label VARCHAR(32) NOT NULL,
                probability_percent DECIMAL(5,2) NOT NULL,
                raw_probability DOUBLE NOT NULL,
                raw_logit DOUBLE NOT NULL,
                model_features_json JSON NOT NULL,
                clinical_metrics_json JSON NULL,
                ahi_tst DECIMAL(6,2) NULL,
                ahi_severity VARCHAR(50) NULL,
                source_file VARCHAR(255) NULL,
                model_version VARCHAR(100) NOT NULL DEFAULT 'MedFormer-BiLSTM-55f',
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_predictions_patient_time (patient_db_id, created_at),
                INDEX idx_predictions_user (user_id),
                CONSTRAINT fk_predictions_patient
                    FOREIGN KEY (patient_db_id) REFERENCES patients(id)
                    ON DELETE CASCADE,
                CONSTRAINT fk_predictions_user
                    FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE SET NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
        conn.commit()
    except MySQLError as exc:
        if conn is not None and conn.is_connected():
            conn.rollback()
        raise DatabaseError(f"Failed to initialize MySQL database/tables: {exc}") from exc
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None and conn.is_connected():
            conn.close()
        reset_pool()


def _parse_json_field(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return {}
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return float(value)
    return float(value)


def _format_timestamp(value: Any) -> Optional[str]:
    if value is None:
        return None
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


# ---------------------------------------------------------------------------
# User Operations
# ---------------------------------------------------------------------------

def create_user(
    full_name: str,
    role: str,
    email: str,
    phone: str,
    password_hash: str,
) -> int:
    """Insert a new user with a hashed password and return the generated user ID."""
    try:
        with get_db_cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO users (full_name, role, email, phone, password_hash)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (full_name, role, email.lower().strip(), phone, password_hash),
            )
            return int(cursor.lastrowid)
    except DuplicateRecordError as exc:
        raise DuplicateRecordError("An account with this email already exists.") from exc
    except DatabaseError as exc:
        if "1062" in str(exc) or "Duplicate entry" in str(exc) or "UNIQUE" in str(exc).upper():
            raise DuplicateRecordError("An account with this email already exists.") from exc
        raise


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Fetch a user row by normalized email address."""
    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(
            """
            SELECT id, full_name, role, email, phone, password_hash, created_at
            FROM users
            WHERE email = %s
            LIMIT 1
            """,
            (email.lower().strip(),),
        )
        row = cursor.fetchone()
        if not row:
            return None
        row["created_at"] = _format_timestamp(row.get("created_at"))
        return row


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Fetch public user profile fields by primary key ID."""
    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(
            """
            SELECT id, full_name, role, email, phone, created_at
            FROM users
            WHERE id = %s
            LIMIT 1
            """,
            (user_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        row["created_at"] = _format_timestamp(row.get("created_at"))
        return row


# ---------------------------------------------------------------------------
# Patient & Prediction Operations
# ---------------------------------------------------------------------------

def _serialize_patient_row(row: Dict[str, Any]) -> Dict[str, Any]:
    model_features = _parse_json_field(row.get("model_features_json"))
    clinical_metrics = _parse_json_field(row.get("clinical_metrics_json"))
    combined_features = {**model_features, **clinical_metrics}
    probability = _to_float(row.get("latest_probability"))
    ahi_tst = _to_float(row.get("latest_clinical_ahi"))

    return {
        "id": row["id"],
        "patient_id": row["patient_id"],
        "patient_name": row["patient_name"],
        "age": row["age"],
        "gender": row["gender"],
        "created_by_user_id": row["created_by_user_id"],
        "recorded_by_name": row.get("recorded_by_name"),
        "recorded_by_role": row.get("recorded_by_role"),
        "prediction": row.get("latest_prediction"),
        "probability": probability,
        "clinical_ahi": ahi_tst,
        "ahi_severity": row.get("latest_ahi_severity"),
        "model_features": model_features,
        "clinical_metrics": clinical_metrics,
        "features": combined_features,
        "source_file": row.get("latest_source_file"),
        "model_version": row.get("latest_model_version"),
        "prediction_count": int(row.get("prediction_count") or 0),
        "created_at": _format_timestamp(row.get("created_at")),
        "updated_at": _format_timestamp(row.get("updated_at")),
    }


def _serialize_prediction_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "patient_db_id": row["patient_db_id"],
        "patient_id": row.get("patient_id"),
        "patient_name": row.get("patient_name"),
        "age": row.get("age"),
        "gender": row.get("gender"),
        "user_id": row.get("user_id"),
        "analyzed_by_name": row.get("analyzed_by_name"),
        "prediction": row["prediction_label"],
        "probability": _to_float(row["probability_percent"]),
        "raw_probability": _to_float(row["raw_probability"]),
        "raw_logit": _to_float(row["raw_logit"]),
        "model_features": _parse_json_field(row.get("model_features_json")),
        "clinical_metrics": _parse_json_field(row.get("clinical_metrics_json")),
        "ahi_tst": _to_float(row.get("ahi_tst")),
        "ahi_severity": row.get("ahi_severity"),
        "source_file": row.get("source_file"),
        "model_version": row.get("model_version"),
        "created_at": _format_timestamp(row.get("created_at")),
    }


def create_patient(
    patient_id: str,
    patient_name: str,
    age: int,
    gender: str,
    created_by_user_id: int,
) -> int:
    """Register a new patient record associated with a logged-in user."""
    try:
        with get_db_cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO patients (patient_id, patient_name, age, gender, created_by_user_id)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (patient_id, patient_name, age, gender, created_by_user_id),
            )
            return int(cursor.lastrowid)
    except DuplicateRecordError as exc:
        raise DuplicateRecordError(
            f"A patient with ID '{patient_id}' already exists in your records."
        ) from exc
    except DatabaseError as exc:
        if "1062" in str(exc) or "Duplicate entry" in str(exc) or "UNIQUE" in str(exc).upper():
            raise DuplicateRecordError(
                f"A patient with ID '{patient_id}' already exists in your records."
            ) from exc
        raise


def upsert_patient(
    patient_id: str,
    patient_name: str,
    age: int,
    gender: str,
    created_by_user_id: int,
) -> int:
    """Create or update a patient's demographic profile and return the DB primary key."""
    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(
            """
            SELECT id
            FROM patients
            WHERE patient_id = %s AND created_by_user_id = %s
            LIMIT 1
            """,
            (patient_id, created_by_user_id),
        )
        existing = cursor.fetchone()
        if existing:
            cursor.execute(
                """
                UPDATE patients
                SET patient_name = %s, age = %s, gender = %s, updated_at = CURRENT_TIMESTAMP
                WHERE id = %s AND created_by_user_id = %s
                """,
                (patient_name, age, gender, existing["id"], created_by_user_id),
            )
            return int(existing["id"])

        cursor.execute(
            """
            INSERT INTO patients (patient_id, patient_name, age, gender, created_by_user_id)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (patient_id, patient_name, age, gender, created_by_user_id),
        )
        return int(cursor.lastrowid)


def save_prediction(
    patient_db_id: int,
    user_id: int,
    prediction_label: str,
    probability_percent: float,
    raw_probability: float,
    raw_logit: float,
    model_features: Dict[str, Any],
    clinical_metrics: Dict[str, Any],
    ahi_tst: Optional[float],
    ahi_severity: Optional[str],
    source_file: Optional[str],
    model_version: str = "MedFormer-BiLSTM-55f",
) -> int:
    """Persist a model prediction and update the owning patient's latest summary."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO predictions (
                    patient_db_id,
                    user_id,
                    prediction_label,
                    probability_percent,
                    raw_probability,
                    raw_logit,
                    model_features_json,
                    clinical_metrics_json,
                    ahi_tst,
                    ahi_severity,
                    source_file,
                    model_version
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    patient_db_id,
                    user_id,
                    prediction_label,
                    round(float(probability_percent), 2),
                    float(raw_probability),
                    float(raw_logit),
                    json.dumps(model_features),
                    json.dumps(clinical_metrics) if clinical_metrics else None,
                    round(float(ahi_tst), 2) if ahi_tst is not None else None,
                    ahi_severity,
                    source_file,
                    model_version,
                ),
            )
            prediction_id = int(cursor.lastrowid)

            cursor.execute(
                """
                UPDATE patients
                SET
                    latest_prediction = %s,
                    latest_probability = %s,
                    latest_clinical_ahi = %s,
                    latest_ahi_severity = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (
                    prediction_label,
                    round(float(probability_percent), 2),
                    round(float(ahi_tst), 2) if ahi_tst is not None else None,
                    ahi_severity,
                    patient_db_id,
                ),
            )
            return prediction_id
        finally:
            cursor.close()


_PATIENT_WITH_LATEST_QUERY = """
SELECT
    p.*,
    u.full_name AS recorded_by_name,
    u.role AS recorded_by_role,
    pr.model_features_json,
    pr.clinical_metrics_json,
    pr.source_file AS latest_source_file,
    pr.model_version AS latest_model_version,
    (
        SELECT COUNT(*)
        FROM predictions cnt_pr
        WHERE cnt_pr.patient_db_id = p.id
    ) AS prediction_count
FROM patients p
LEFT JOIN users u ON u.id = p.created_by_user_id
LEFT JOIN predictions pr ON pr.id = (
    SELECT p_latest.id
    FROM predictions p_latest
    WHERE p_latest.patient_db_id = p.id
    ORDER BY p_latest.created_at DESC, p_latest.id DESC
    LIMIT 1
)
"""


def get_patient_by_patient_id(patient_id: str, user_id: int) -> Optional[Dict[str, Any]]:
    """Fetch a single patient record (with latest prediction features) owned by user_id."""
    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(
            _PATIENT_WITH_LATEST_QUERY
            + " WHERE p.patient_id = %s AND p.created_by_user_id = %s LIMIT 1",
            (patient_id, user_id),
        )
        row = cursor.fetchone()
        return _serialize_patient_row(row) if row else None


def get_latest_patient(user_id: int) -> Optional[Dict[str, Any]]:
    """Fetch the most recently updated patient record owned by user_id."""
    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(
            _PATIENT_WITH_LATEST_QUERY
            + " WHERE p.created_by_user_id = %s ORDER BY p.updated_at DESC, p.id DESC LIMIT 1",
            (user_id,),
        )
        row = cursor.fetchone()
        return _serialize_patient_row(row) if row else None


def list_patients(user_id: int, search_query: Optional[str] = None) -> List[Dict[str, Any]]:
    """List patients owned by user_id with optional parameterized SQL search."""
    sql = _PATIENT_WITH_LATEST_QUERY + " WHERE p.created_by_user_id = %s"
    params: List[Any] = [user_id]

    if search_query and search_query.strip():
        like_term = f"%{search_query.strip()}%"
        sql += (
            " AND ("
            "p.patient_id LIKE %s "
            "OR p.patient_name LIKE %s "
            "OR p.gender LIKE %s "
            "OR COALESCE(p.latest_prediction, '') LIKE %s "
            "OR COALESCE(p.latest_ahi_severity, '') LIKE %s"
            ")"
        )
        params.extend([like_term, like_term, like_term, like_term, like_term])

    sql += " ORDER BY p.updated_at DESC, p.id DESC"

    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(sql, tuple(params))
        rows = cursor.fetchall()
        return [_serialize_patient_row(row) for row in rows]


def update_patient(
    current_patient_id: str,
    user_id: int,
    new_patient_id: str,
    patient_name: str,
    age: int,
    gender: str,
) -> bool:
    """Update demographic info for an existing patient owned by user_id."""
    try:
        with get_db_cursor() as cursor:
            cursor.execute(
                """
                UPDATE patients
                SET patient_id = %s, patient_name = %s, age = %s, gender = %s, updated_at = CURRENT_TIMESTAMP
                WHERE patient_id = %s AND created_by_user_id = %s
                """,
                (
                    new_patient_id,
                    patient_name,
                    age,
                    gender,
                    current_patient_id,
                    user_id,
                ),
            )
            return cursor.rowcount > 0
    except DuplicateRecordError as exc:
        raise DuplicateRecordError(
            f"Another patient with ID '{new_patient_id}' already exists."
        ) from exc
    except DatabaseError as exc:
        if "1062" in str(exc) or "Duplicate entry" in str(exc) or "UNIQUE" in str(exc).upper():
            raise DuplicateRecordError(
                f"Another patient with ID '{new_patient_id}' already exists."
            ) from exc
        raise


def delete_patient(patient_id: str, user_id: int) -> bool:
    """Delete a patient record owned by user_id (cascades to predictions)."""
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            DELETE FROM patients
            WHERE patient_id = %s AND created_by_user_id = %s
            """,
            (patient_id, user_id),
        )
        return cursor.rowcount > 0


def get_prediction_history(patient_db_id: int, user_id: int) -> List[Dict[str, Any]]:
    """Return prediction history ordered newest-first for a patient owned by user_id."""
    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(
            """
            SELECT
                pr.*,
                p.patient_id,
                p.patient_name,
                p.age,
                p.gender,
                u.full_name AS analyzed_by_name
            FROM predictions pr
            INNER JOIN patients p ON p.id = pr.patient_db_id
            LEFT JOIN users u ON u.id = pr.user_id
            WHERE pr.patient_db_id = %s AND p.created_by_user_id = %s
            ORDER BY pr.created_at DESC, pr.id DESC
            """,
            (patient_db_id, user_id),
        )
        rows = cursor.fetchall()
        return [_serialize_prediction_row(row) for row in rows]


def get_prediction_by_id(prediction_id: int, user_id: int) -> Optional[Dict[str, Any]]:
    """Fetch a single prediction record (with patient info) owned by user_id."""
    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(
            """
            SELECT
                pr.*,
                p.patient_id,
                p.patient_name,
                p.age,
                p.gender,
                u.full_name AS analyzed_by_name
            FROM predictions pr
            INNER JOIN patients p ON p.id = pr.patient_db_id
            LEFT JOIN users u ON u.id = pr.user_id
            WHERE pr.id = %s AND p.created_by_user_id = %s
            LIMIT 1
            """,
            (prediction_id, user_id),
        )
        row = cursor.fetchone()
        return _serialize_prediction_row(row) if row else None


def list_user_predictions(user_id: int, limit: int = 200) -> List[Dict[str, Any]]:
    """List all prediction records across patients owned by user_id, newest-first."""
    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(
            """
            SELECT
                pr.*,
                p.patient_id,
                p.patient_name,
                p.age,
                p.gender,
                u.full_name AS analyzed_by_name
            FROM predictions pr
            INNER JOIN patients p ON p.id = pr.patient_db_id
            LEFT JOIN users u ON u.id = pr.user_id
            WHERE p.created_by_user_id = %s
            ORDER BY pr.created_at DESC, pr.id DESC
            LIMIT %s
            """,
            (user_id, limit),
        )
        rows = cursor.fetchall()
        return [_serialize_prediction_row(row) for row in rows]


def get_dashboard_stats(user_id: int) -> Dict[str, int]:
    """Return aggregate patient and prediction counts for user_id."""
    with get_db_cursor(dictionary=True) as cursor:
        cursor.execute(
            """
            SELECT
                COUNT(*) AS patient_count,
                COALESCE(SUM(CASE WHEN latest_prediction = 'OSA' THEN 1 ELSE 0 END), 0) AS osa_count,
                COALESCE(SUM(CASE WHEN latest_prediction = 'Normal' THEN 1 ELSE 0 END), 0) AS normal_count
            FROM patients
            WHERE created_by_user_id = %s
            """,
            (user_id,),
        )
        row = cursor.fetchone() or {}

        cursor.execute(
            """
            SELECT COUNT(*) AS prediction_count
            FROM predictions pr
            INNER JOIN patients p ON p.id = pr.patient_db_id
            WHERE p.created_by_user_id = %s
            """,
            (user_id,),
        )
        pred_row = cursor.fetchone() or {}

        return {
            "patient_count": int(row.get("patient_count") or 0),
            "osa_count": int(row.get("osa_count") or 0),
            "normal_count": int(row.get("normal_count") or 0),
            "prediction_count": int(pred_row.get("prediction_count") or 0),
        }
