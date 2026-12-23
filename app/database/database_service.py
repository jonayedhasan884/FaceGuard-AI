"""SQLite storage for FaceGuard prediction metadata."""

from __future__ import annotations

import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class DatabaseConnectionError(RuntimeError):
    """Raised when the configured database cannot be initialized."""


class DuplicateUserError(RuntimeError):
    """Raised when registration uses an existing email address."""


class DatabaseService:
    """Initialize and query the prediction metadata database."""

    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)

    def _connect(self) -> sqlite3.Connection:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
                    predicted_label TEXT NOT NULL CHECK (predicted_label IN ('Spoof', 'Live')),
                    confidence REAL NOT NULL,
                    live_probability REAL NOT NULL,
                    spoof_probability REAL NOT NULL,
                    processing_time_ms REAL NOT NULL,
                    input_source TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    user_id INTEGER
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS face_embeddings (
                    user_id INTEGER PRIMARY KEY,
                    embedding_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS face_verification_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    result TEXT NOT NULL CHECK (result IN ('Verified', 'Not Verified')),
                    similarity REAL,
                    reason TEXT,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_face_verification_user "
                "ON face_verification_history(user_id, id)"
            )

            prediction_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(predictions)").fetchall()
            }
            if "user_id" not in prediction_columns:
                connection.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER")

    def save_face_embedding(self, user_id: int, embedding: list[float]) -> None:
        if len(embedding) != 512:
            raise ValueError("ArcFace embedding must contain 512 values.")

        timestamp = datetime.now(timezone.utc).isoformat()
        embedding_json = json.dumps([float(value) for value in embedding])

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO face_embeddings (user_id, embedding_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    embedding_json = excluded.embedding_json,
                    updated_at = excluded.updated_at
                """,
                (user_id, embedding_json, timestamp),
            )

    def get_face_embedding(self, user_id: int) -> list[float] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT embedding_json FROM face_embeddings WHERE user_id = ?",
                (user_id,),
            ).fetchone()

        if not row:
            return None

        embedding = json.loads(row["embedding_json"])
        if len(embedding) != 512:
            raise ValueError("Stored face embedding has an invalid dimension.")

        return [float(value) for value in embedding]

    def insert_face_verification(
        self,
        user_id: int,
        result: str,
        similarity: float | None = None,
        reason: str | None = None,
    ) -> int:
        if result not in ("Verified", "Not Verified"):
            raise ValueError("Invalid face verification result.")

        timestamp = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO face_verification_history
                    (user_id, result, similarity, reason, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, result, similarity, reason, timestamp),
            )
            return int(cursor.lastrowid)

    def list_face_verifications(
        self,
        user_id: int,
        page: int = 1,
        per_page: int = 20,
    ) -> dict[str, Any]:
        page = max(page, 1)
        per_page = min(max(per_page, 1), 100)
        offset = (page - 1) * per_page

        with self._connect() as connection:
            total = int(
                connection.execute(
                    "SELECT COUNT(*) FROM face_verification_history WHERE user_id = ?",
                    (user_id,),
                ).fetchone()[0]
            )
            rows = connection.execute(
                """
                SELECT id, result, similarity, reason, timestamp
                FROM face_verification_history
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (user_id, per_page, offset),
            ).fetchall()

        return {
            "items": [dict(row) for row in rows],
            "page": page,
            "per_page": per_page,
            "total": total,
            "pages": (total + per_page - 1) // per_page if total else 0,
        }



    def get_dashboard_stats(self, user_id: int) -> dict[str, int]:
        with self._connect() as connection:
            prediction_stats = connection.execute(
                """
                SELECT
                    COUNT(*) AS total_analyses,
                    SUM(CASE WHEN predicted_class = 1 THEN 1 ELSE 0 END) AS live_detected,
                    SUM(CASE WHEN predicted_class = 0 THEN 1 ELSE 0 END) AS spoof_detected
                FROM predictions
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

            verification_stats = connection.execute(
                """
                SELECT
                    SUM(CASE WHEN result = 'Verified' THEN 1 ELSE 0 END) AS face_verified,
                    SUM(CASE WHEN result = 'Not Verified' THEN 1 ELSE 0 END) AS face_not_verified
                FROM face_verification_history
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

        return {
            "total_analyses": prediction_stats["total_analyses"] or 0,
            "live_detected": prediction_stats["live_detected"] or 0,
            "spoof_detected": prediction_stats["spoof_detected"] or 0,
            "face_verified": verification_stats["face_verified"] or 0,
            "face_not_verified": verification_stats["face_not_verified"] or 0,
        }


    def create_user(self, full_name: str, email: str, password_hash: str) -> int:
        timestamp = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO users (full_name, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (full_name, email.lower(), password_hash, timestamp),
                )
                return int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise DuplicateUserError("An account with this email already exists.") from exc

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, full_name, email, password_hash, created_at FROM users WHERE email = ?",
                (email.lower(),),
            ).fetchone()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def insert_prediction(self, record: dict[str, Any], user_id: int | None = None) -> int:
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions (
                    predicted_class, predicted_label, confidence, live_probability,
                    spoof_probability, processing_time_ms, input_source, timestamp, user_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["predicted_class"],
                    record["predicted_label"],
                    record["confidence"],
                    record["probabilities"]["Live"],
                    record["probabilities"]["Spoof"],
                    record["processing_time_ms"],
                    record["input_source"],
                    timestamp,
                    user_id,
                ),
            )
            return int(cursor.lastrowid)

    def list_predictions(self, page: int = 1, per_page: int = 20, user_id: int | None = None) -> dict[str, Any]:
        page = max(page, 1)
        per_page = min(max(per_page, 1), 100)
        offset = (page - 1) * per_page

        with self._connect() as connection:
            if user_id is None:
                total = int(connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
                row_query = "SELECT * FROM predictions ORDER BY id DESC LIMIT ? OFFSET ?"
                row_parameters = (per_page, offset)
            else:
                total = int(connection.execute("SELECT COUNT(*) FROM predictions WHERE user_id = ?", (user_id,)).fetchone()[0])
                row_query = "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT ? OFFSET ?"
                row_parameters = (user_id, per_page, offset)

            rows = connection.execute(row_query, row_parameters).fetchall()

        items = [dict(row) for row in rows]
        return {
            "items": items,
            "page": page,
            "per_page": per_page,
            "total": total,
            "pages": max(1, (total + per_page - 1) // per_page) if total else 0,
        }

    def get_prediction(self, prediction_id: int, user_id: int | None = None) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, predicted_class, predicted_label, confidence,
                       live_probability, spoof_probability, processing_time_ms,
                       input_source, timestamp
                FROM predictions
                WHERE id = ? AND (? IS NULL OR user_id = ?)
                """,
                (prediction_id, user_id, user_id),
            ).fetchone()
        return dict(row) if row else None
