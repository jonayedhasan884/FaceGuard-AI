"""PostgreSQL storage implementation for production deployments."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

from app.database.database_service import DatabaseConnectionError, DuplicateUserError


def normalize_database_url(database_url: str) -> str:
    """Normalize legacy Render postgres:// URLs for psycopg."""
    url = database_url.strip()
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return url
    raise ValueError("DATABASE_URL must use postgres:// or postgresql://.")


class PostgreSQLDatabaseService:
    """Parameterized PostgreSQL implementation of the application database contract."""

    def __init__(self, database_url: str):
        self.database_url = normalize_database_url(database_url)

    def _connect(self):
        try:
            import psycopg
            from psycopg.rows import dict_row

            return psycopg.connect(
                self.database_url,
                row_factory=dict_row,
                connect_timeout=10,
            )
        except Exception as exc:
            raise DatabaseConnectionError("PostgreSQL could not be reached.") from exc

    def initialize(self) -> None:
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS users (
                            id SERIAL PRIMARY KEY,
                            full_name TEXT NOT NULL,
                            email TEXT NOT NULL UNIQUE,
                            password_hash TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS predictions (
                            id SERIAL PRIMARY KEY,
                            predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
                            predicted_label TEXT NOT NULL CHECK (predicted_label IN ('Spoof', 'Live')),
                            confidence DOUBLE PRECISION NOT NULL,
                            live_probability DOUBLE PRECISION NOT NULL,
                            spoof_probability DOUBLE PRECISION NOT NULL,
                            processing_time_ms DOUBLE PRECISION NOT NULL,
                            input_source TEXT NOT NULL,
                            timestamp TEXT NOT NULL,
                            user_id INTEGER
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS face_embeddings (
                            user_id INTEGER PRIMARY KEY REFERENCES users(id),
                            embedding_json TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS face_verification_history (
                            id SERIAL PRIMARY KEY,
                            user_id INTEGER NOT NULL REFERENCES users(id),
                            result TEXT NOT NULL CHECK (result IN ('Verified', 'Not Verified')),
                            similarity DOUBLE PRECISION,
                            reason TEXT,
                            timestamp TEXT NOT NULL
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_face_verification_user
                        ON face_verification_history(user_id, id)
                        """
                    )
        except DatabaseConnectionError:
            raise
        except Exception as exc:
            raise DatabaseConnectionError("PostgreSQL schema initialization failed.") from exc

    def save_face_embedding(self, user_id: int, embedding: list[float]) -> None:
        if len(embedding) != 512:
            raise ValueError("ArcFace embedding must contain 512 values.")

        timestamp = datetime.now(timezone.utc).isoformat()
        embedding_json = json.dumps([float(value) for value in embedding])

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO face_embeddings (user_id, embedding_json, updated_at)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (user_id) DO UPDATE SET
                        embedding_json = EXCLUDED.embedding_json,
                        updated_at = EXCLUDED.updated_at
                    """,
                    (user_id, embedding_json, timestamp),
                )

    def get_face_embedding(self, user_id: int) -> list[float] | None:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT embedding_json FROM face_embeddings WHERE user_id = %s",
                    (user_id,),
                )
                row = cursor.fetchone()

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
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO face_verification_history
                        (user_id, result, similarity, reason, timestamp)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (user_id, result, similarity, reason, timestamp),
                )
                return int(cursor.fetchone()["id"])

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
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) AS total FROM face_verification_history WHERE user_id = %s",
                    (user_id,),
                )
                total = int(cursor.fetchone()["total"])

                cursor.execute(
                    """
                    SELECT id, result, similarity, reason, timestamp
                    FROM face_verification_history
                    WHERE user_id = %s
                    ORDER BY id DESC
                    LIMIT %s OFFSET %s
                    """,
                    (user_id, per_page, offset),
                )
                rows = cursor.fetchall()

        return {
            "items": [dict(row) for row in rows],
            "page": page,
            "per_page": per_page,
            "total": total,
            "pages": (total + per_page - 1) // per_page if total else 0,
        }
        
    def get_dashboard_stats(self, user_id: int) -> dict[str, int]:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        COUNT(*) AS total_analyses,
                        SUM(CASE WHEN predicted_class = 1 THEN 1 ELSE 0 END) AS live_detected,
                        SUM(CASE WHEN predicted_class = 0 THEN 1 ELSE 0 END) AS spoof_detected
                    FROM predictions
                    WHERE user_id = %s
                    """,
                    (user_id,),
                )
                prediction_stats = cursor.fetchone()

                cursor.execute(
                    """
                    SELECT
                        SUM(CASE WHEN result = 'Verified' THEN 1 ELSE 0 END) AS face_verified,
                        SUM(CASE WHEN result = 'Not Verified' THEN 1 ELSE 0 END) AS face_not_verified
                    FROM face_verification_history
                    WHERE user_id = %s
                    """,
                    (user_id,),
                )
                verification_stats = cursor.fetchone()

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
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO users (full_name, email, password_hash, created_at)
                        VALUES (%s, %s, %s, %s)
                        RETURNING id
                        """,
                        (full_name, email.lower(), password_hash, timestamp),
                    )
                    return int(cursor.fetchone()["id"])
        except Exception as exc:
            try:
                import psycopg

                if isinstance(exc, psycopg.errors.UniqueViolation):
                    raise DuplicateUserError("An account with this email already exists.") from exc
            except ImportError:
                pass
            if isinstance(exc, DatabaseConnectionError):
                raise
            raise DatabaseConnectionError("PostgreSQL could not create the user.") from exc

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT id, full_name, email, password_hash, created_at FROM users WHERE email = %s",
                    (email.lower(),),
                )
                row = cursor.fetchone()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT id, full_name, email, created_at FROM users WHERE id = %s",
                    (user_id,),
                )
                row = cursor.fetchone()
        return dict(row) if row else None

    def insert_prediction(self, record: dict[str, Any], user_id: int | None = None) -> int:
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO predictions (
                        predicted_class, predicted_label, confidence, live_probability,
                        spoof_probability, processing_time_ms, input_source, timestamp, user_id
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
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
                return int(cursor.fetchone()["id"])

    def list_predictions(self, page: int = 1, per_page: int = 20, user_id: int | None = None) -> dict[str, Any]:
        page = max(page, 1)
        per_page = min(max(per_page, 1), 100)
        offset = (page - 1) * per_page

        with self._connect() as connection:
            with connection.cursor() as cursor:
                if user_id is None:
                    cursor.execute("SELECT COUNT(*) AS total FROM predictions")
                    total = int(cursor.fetchone()["total"])
                    cursor.execute(
                        "SELECT * FROM predictions ORDER BY id DESC LIMIT %s OFFSET %s",
                        (per_page, offset),
                    )
                else:
                    cursor.execute("SELECT COUNT(*) AS total FROM predictions WHERE user_id = %s", (user_id,))
                    total = int(cursor.fetchone()["total"])
                    cursor.execute(
                        "SELECT * FROM predictions WHERE user_id = %s ORDER BY id DESC LIMIT %s OFFSET %s",
                        (user_id, per_page, offset),
                    )
                rows = cursor.fetchall()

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
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT * FROM predictions
                    WHERE id = %s AND (%s IS NULL OR user_id = %s)
                    """,
                    (prediction_id, user_id, user_id),
                )
                row = cursor.fetchone()
        return dict(row) if row else None
