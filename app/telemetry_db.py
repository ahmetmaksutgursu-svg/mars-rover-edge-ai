from __future__ import annotations

import csv
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from . import config


class TelemetryDatabase:

    def __init__(self, db_path: Path | str | None = None):
        if db_path is None:
            self.db_path = config.DB_PATH
        else:
            self.db_path = Path(db_path)

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sensor_telemetry (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        sensor_name TEXT NOT NULL,
                        raw_value REAL NOT NULL,
                        unit TEXT NOT NULL,
                        delta_value REAL,
                        transmitted INTEGER NOT NULL,
                        compressed_bytes INTEGER DEFAULT 0,
                        summary_message TEXT
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS vision_telemetry (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        analysis_mode TEXT NOT NULL,
                        detection_count INTEGER NOT NULL,
                        transmitted INTEGER NOT NULL,
                        crop_bytes INTEGER DEFAULT 0,
                        labels_summary TEXT,
                        top_confidence INTEGER DEFAULT 0
                    )
                    """
                )
                conn.commit()

    def log_sensor_reading(
        self,
        sensor_name: str,
        raw_value: float,
        unit: str,
        delta_value: float | None,
        transmitted: bool,
        compressed_bytes: int = 0,
        summary_message: str = "",
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO sensor_telemetry (
                        timestamp, sensor_name, raw_value, unit, delta_value,
                        transmitted, compressed_bytes, summary_message
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now_iso,
                        sensor_name,
                        float(raw_value),
                        unit,
                        float(delta_value) if delta_value is not None else None,
                        1 if transmitted else 0,
                        int(compressed_bytes),
                        summary_message,
                    ),
                )
                conn.commit()
                return cursor.lastrowid or 0

    def log_vision_analysis(
        self,
        analysis_mode: str,
        detection_count: int,
        transmitted: bool,
        crop_bytes: int = 0,
        labels_summary: str = "",
        top_confidence: int = 0,
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO vision_telemetry (
                        timestamp, analysis_mode, detection_count,
                        transmitted, crop_bytes, labels_summary, top_confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now_iso,
                        analysis_mode,
                        int(detection_count),
                        1 if transmitted else 0,
                        int(crop_bytes),
                        labels_summary,
                        int(top_confidence),
                    ),
                )
                conn.commit()
                return cursor.lastrowid or 0

    def get_recent_sensor_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT id, timestamp, sensor_name, raw_value, unit, delta_value,
                           transmitted, compressed_bytes, summary_message
                    FROM sensor_telemetry
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
                return [dict(row) for row in cursor.fetchall()]

    def get_telemetry_stats(self) -> dict[str, Any]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*), SUM(transmitted) FROM sensor_telemetry")
                s_row = cursor.fetchone()
                s_total = s_row[0] or 0
                s_transmitted = s_row[1] or 0
                s_skipped = s_total - s_transmitted

                cursor.execute("SELECT COUNT(*), SUM(transmitted) FROM vision_telemetry")
                v_row = cursor.fetchone()
                v_total = v_row[0] or 0
                v_transmitted = v_row[1] or 0
                v_skipped = v_total - v_transmitted

                cursor.execute("SELECT SUM(compressed_bytes) FROM sensor_telemetry WHERE transmitted = 1")
                total_sensor_bytes = cursor.fetchone()[0] or 0

                cursor.execute("SELECT SUM(crop_bytes) FROM vision_telemetry WHERE transmitted = 1")
                total_vision_bytes = cursor.fetchone()[0] or 0

                return {
                    "total_sensor_readings": s_total,
                    "sensor_transmitted": s_transmitted,
                    "sensor_skipped": s_skipped,
                    "sensor_savings_pct": round((s_skipped / s_total * 100) if s_total > 0 else 0.0, 1),
                    "total_vision_analyses": v_total,
                    "vision_transmitted": v_transmitted,
                    "vision_skipped": v_skipped,
                    "total_transmitted_bytes": total_sensor_bytes + total_vision_bytes,
                }

    def export_sensor_logs_to_csv(self, export_path: Path | str) -> int:
        path = Path(export_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT id, timestamp, sensor_name, raw_value, unit, delta_value,
                           transmitted, compressed_bytes, summary_message
                    FROM sensor_telemetry
                    ORDER BY id ASC
                    """
                )
                rows = cursor.fetchall()

        with open(path, mode="w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([
                "Kayıt No", "Zaman (UTC)", "Sensör", "Değer", "Birim",
                "Fark (Delta)", "Dünya'ya Gönderildi Mi?", "Sıkıştırılmış Bayt", "Özet Mesaj"
            ])
            for r in rows:
                writer.writerow([
                    r["id"], r["timestamp"], r["sensor_name"], r["raw_value"], r["unit"],
                    r["delta_value"] if r["delta_value"] is not None else "-",
                    "EVET" if r["transmitted"] else "HAYIR (ATLANDI)",
                    r["compressed_bytes"], r["summary_message"]
                ])

        return len(rows)

    def clear_all(self) -> None:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM sensor_telemetry")
                cursor.execute("DELETE FROM vision_telemetry")
                conn.commit()


_default_db: TelemetryDatabase | None = None


def get_default_db() -> TelemetryDatabase:
    global _default_db
    if _default_db is None:
        _default_db = TelemetryDatabase()
    return _default_db
