"""One-time migration from the local SQLite database to PostgreSQL."""

from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from app.database.postgres_database_service import (
    PostgreSQLDatabaseService,
    normalize_database_url,
)


def require_empty_postgres(database_url: str) -> psycopg.Connection:
    PostgreSQLDatabaseService(database_url).initialize()
    connection = psycopg.connect(normalize_database_url(database_url), row_factory=dict_row, connect_timeout=10)

    with connection.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) AS total FROM users")
        user_count = cursor.fetchone()["total"]
        cursor.execute("SELECT COUNT(*) AS total FROM predictions")
        prediction_count = cursor.fetchone()["total"]

    if user_count or prediction_count:
        connection.close()
        raise RuntimeError("Target PostgreSQL database is not empty; migration was stopped to prevent overwrites.")

    return connection


def migrate(source_path: Path, database_url: str) -> tuple[int, int]:
    if not source_path.is_file():
        raise FileNotFoundError("Source SQLite database was not found.")

    target = require_empty_postgres(database_url)

    source = sqlite3.connect(source_path)
    source.row_factory = sqlite3.Row

    try:
        users = source.execute(
            "SELECT id, full_name, email, password_hash, created_at FROM users"
        ).fetchall()
        predictions = source.execute(
            """
            SELECT predicted_class, predicted_label, confidence, live_probability,
                   spoof_probability, processing_time_ms, input_source, timestamp, user_id
            FROM predictions
            """
        ).fetchall()

        user_id_map = {}
        with target, target.cursor() as cursor:
            for user in users:
                cursor.execute(
                    """
                    INSERT INTO users (full_name, email, password_hash, created_at)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id
                    """,
                    (user["full_name"], user["email"], user["password_hash"], user["created_at"]),
                )
                user_id_map[user["id"]] = cursor.fetchone()["id"]

            for prediction in predictions:
                old_user_id = prediction["user_id"]
                new_user_id = user_id_map.get(old_user_id) if old_user_id is not None else None
                cursor.execute(
                    """
                    INSERT INTO predictions (
                        predicted_class, predicted_label, confidence, live_probability,
                        spoof_probability, processing_time_ms, input_source, timestamp, user_id
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        prediction["predicted_class"],
                        prediction["predicted_label"],
                        prediction["confidence"],
                        prediction["live_probability"],
                        prediction["spoof_probability"],
                        prediction["processing_time_ms"],
                        prediction["input_source"],
                        prediction["timestamp"],
                        new_user_id,
                    ),
                )

        return len(users), len(predictions)
    finally:
        source.close()
        target.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate FaceGuard SQLite data to PostgreSQL.")
    parser.add_argument("--source", default="app/database/faceguard.db")
    parser.add_argument("--confirm-empty-target", action="store_true")
    args = parser.parse_args()

    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise SystemExit("DATABASE_URL is required.")
    if not args.confirm_empty_target:
        raise SystemExit("Pass --confirm-empty-target after verifying the PostgreSQL target is empty.")

    users, predictions = migrate(Path(args.source), database_url)
    print("Migration complete: users=%d predictions=%d" % (users, predictions))


if __name__ == "__main__":
    main()
