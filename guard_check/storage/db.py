"""SQLite WAL storage for permanent reports (/r/<hex>=12), isolated sandbox HTML,
24h sha256 verifier cache, atomic hourly/daily verifier budget, pause flag, and anonymized telemetry.

STRICT PRIVACY & RELIABILITY INVARIANTS:
- User API keys are NEVER passed to or stored in this module.
- Target host is hidden from public reports by default unless `reveal_host=True`.
- Every SQLite connection is explicitly closed via contextmanager (zero FD leaks).
- Uses `PRAGMA auto_vacuum=INCREMENTAL` + `wal_checkpoint(TRUNCATE)` and never evicts the
  just-saved `keep_report_id` during disk-cap enforcement.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from guard_check.models.schemas import CheckReport

REPORT_ID_RE = re.compile(r"^(?:[0-9a-f]{12,64}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$")


def validate_report_id(report_id: str) -> bool:
    return bool(REPORT_ID_RE.match(report_id or ""))


class ReportStore:
    def __init__(self, db_path: Path, ttl_days: int = 90, max_disk_bytes: int = 2 * 1024 * 1024 * 1024) -> None:
        self.db_path = db_path
        self.ttl_days = ttl_days
        self.max_disk_bytes = max_disk_bytes
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self, *, isolation_level: str | None = "") -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=isolation_level)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            if isolation_level is None:
                yield conn
            else:
                with conn:
                    yield conn
        finally:
            conn.close()

    def _disk_footprint_bytes(self) -> int:
        total = 0
        for p in (self.db_path, Path(f"{self.db_path}-wal"), Path(f"{self.db_path}-shm")):
            if p.exists():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def _init_schema(self) -> None:
        # CRITICAL: PRAGMA auto_vacuum=INCREMENTAL MUST be set BEFORE the very first
        # PRAGMA journal_mode=WAL / table creation on an empty DB, otherwise page 1 is
        # materialized with auto_vacuum=0 and subsequent incremental_vacuum calls reclaim 0 bytes!
        raw_conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        try:
            cur_av = raw_conn.execute("PRAGMA auto_vacuum").fetchone()[0]
            if cur_av == 0:
                cnt_tbl = raw_conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
                if cnt_tbl == 0:
                    raw_conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
            raw_conn.execute("PRAGMA journal_mode=WAL")
            raw_conn.execute("PRAGMA synchronous=NORMAL")
            raw_conn.executescript("""
                CREATE TABLE IF NOT EXISTS reports (
                    report_id TEXT PRIMARY KEY,
                    created_ts INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    canonical_model TEXT NOT NULL,
                    claimed_family TEXT NOT NULL,
                    detected_family TEXT NOT NULL,
                    protocol_used TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    host_revealed INTEGER NOT NULL DEFAULT 0,
                    target_host_display TEXT,
                    target_host_hash TEXT NOT NULL,
                    stats_host TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    overall_score REAL,
                    duration_sec REAL NOT NULL,
                    report_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_reports_created ON reports(created_ts);
                CREATE INDEX IF NOT EXISTS ix_reports_created_host ON reports(created_ts, stats_host);
                CREATE INDEX IF NOT EXISTS ix_reports_model ON reports(canonical_model);
                CREATE INDEX IF NOT EXISTS ix_reports_status ON reports(status);

                CREATE TABLE IF NOT EXISTS sandbox_blobs (
                    report_id TEXT NOT NULL,
                    test_kind TEXT NOT NULL,
                    created_ts INTEGER NOT NULL,
                    html_body TEXT NOT NULL,
                    PRIMARY KEY (report_id, test_kind)
                );

                CREATE TABLE IF NOT EXISTS verifier_cache (
                    sig_hash TEXT PRIMARY KEY,
                    created_ts INTEGER NOT NULL,
                    result_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS verifier_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts INTEGER NOT NULL,
                    cost_usd REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_verifier_usage_ts ON verifier_usage(ts);

                CREATE TABLE IF NOT EXISTS service_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
            """)
        finally:
            raw_conn.close()

    def save_report(self, report: CheckReport, sandbox_htmls: dict[str, str], raw_host_for_stats: str) -> None:
        now = int(time.time())
        payload = report.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO reports (
                    report_id, created_ts, status, canonical_model, claimed_family, detected_family,
                    protocol_used, mode, host_revealed, target_host_display, target_host_hash,
                    stats_host, confidence, overall_score, duration_sec, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    report.report_id,
                    now,
                    report.status,
                    report.canonical_model,
                    report.claimed_family,
                    report.detected_family,
                    report.protocol_used,
                    report.mode,
                    1 if report.host_revealed else 0,
                    report.target_host_display,
                    report.target_host_hash,
                    (raw_host_for_stats or "unknown").lower()[:120],
                    report.confidence,
                    report.overall_score,
                    report.duration_sec,
                    payload,
                ),
            )
            for test_kind, html in sandbox_htmls.items():
                conn.execute(
                    "INSERT OR REPLACE INTO sandbox_blobs (report_id, test_kind, created_ts, html_body) VALUES (?, ?, ?, ?)",
                    (report.report_id, test_kind, now, html),
                )
        self._enforce_retention(keep_report_id=report.report_id)

    def has_report(self, report_id: str) -> bool:
        if not validate_report_id(report_id):
            return False
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM reports WHERE report_id = ? LIMIT 1", (report_id,)).fetchone()
            return row is not None

    def get_report(self, report_id: str) -> CheckReport | None:
        if not validate_report_id(report_id):
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT report_json FROM reports WHERE report_id = ?", (report_id,)).fetchone()
            if not row:
                return None
            return CheckReport.model_validate_json(row["report_json"])

    def get_sandbox_html(self, report_id: str, test_kind: str) -> str | None:
        if not validate_report_id(report_id):
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT html_body FROM sandbox_blobs WHERE report_id = ? AND test_kind = ?",
                (report_id, test_kind),
            ).fetchone()
            return str(row["html_body"]) if row else None

    def get_verifier_cache(self, sig_hash: str) -> dict[str, Any] | None:
        cutoff = int(time.time()) - 86400
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM verifier_cache WHERE sig_hash = ? AND created_ts >= ?",
                (sig_hash, cutoff),
            ).fetchone()
            return json.loads(row["result_json"]) if row else None

    def set_verifier_cache(self, sig_hash: str, result: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO verifier_cache (sig_hash, created_ts, result_json) VALUES (?, ?, ?)",
                (sig_hash, int(time.time()), json.dumps(result)),
            )

    def can_use_verifier(self, daily_budget_usd: float, hourly_limit: int) -> bool:
        now = int(time.time())
        with self._connect() as conn:
            h_cnt = conn.execute("SELECT COUNT(*) FROM verifier_usage WHERE ts >= ?", (now - 3600,)).fetchone()[0]
            d_sum = conn.execute("SELECT COALESCE(SUM(cost_usd), 0.0) FROM verifier_usage WHERE ts >= ?", (now - 86400,)).fetchone()[0]
            return int(h_cnt) < hourly_limit and float(d_sum) < daily_budget_usd

    def try_reserve_verifier_slot(self, daily_budget_usd: float, hourly_limit: int, est_cost_usd: float = 0.002) -> int | None:
        """Atomically check hourly/daily verifier budget under BEGIN IMMEDIATE and reserve a row ID."""
        now = int(time.time())
        with self._connect(isolation_level=None) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                h_cnt = int(conn.execute("SELECT COUNT(*) FROM verifier_usage WHERE ts >= ?", (now - 3600,)).fetchone()[0])
                d_sum = float(conn.execute("SELECT COALESCE(SUM(cost_usd), 0.0) FROM verifier_usage WHERE ts >= ?", (now - 86400,)).fetchone()[0])
                if h_cnt >= hourly_limit or d_sum + est_cost_usd > daily_budget_usd:
                    conn.execute("ROLLBACK")
                    return None
                cur = conn.execute("INSERT INTO verifier_usage (ts, cost_usd) VALUES (?, ?)", (now, float(est_cost_usd)))
                row_id = int(cur.lastrowid)
                conn.execute("COMMIT")
                return row_id
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def update_verifier_spend(self, row_id: int, actual_cost_usd: float) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE verifier_usage SET cost_usd = ? WHERE id = ?", (float(actual_cost_usd), int(row_id)))

    def record_verifier_spend(self, cost_usd: float) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO verifier_usage (ts, cost_usd) VALUES (?, ?)", (int(time.time()), float(cost_usd)))

    def is_paused(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM service_state WHERE key = 'paused'").fetchone()
            return bool(row and row["value"] == "1")

    def set_paused(self, paused: bool) -> bool:
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO service_state (key, value) VALUES ('paused', ?)", ("1" if paused else "0",))
        return paused

    def _enforce_retention(self, keep_report_id: str | None = None) -> None:
        now = int(time.time())
        cutoff = now - self.ttl_days * 86400
        guard_id = keep_report_id or ""
        with self._connect(isolation_level=None) as conn:
            conn.execute("BEGIN")
            cur_ttl = conn.execute("DELETE FROM reports WHERE created_ts < ? AND report_id != ?", (cutoff, guard_id))
            ttl_deleted = cur_ttl.rowcount or 0
            conn.execute("DELETE FROM sandbox_blobs WHERE created_ts < ? AND report_id != ?", (cutoff, guard_id))
            conn.execute("DELETE FROM verifier_cache WHERE created_ts < ?", (now - 86400,))
            conn.execute("COMMIT")

            if ttl_deleted > 0:
                conn.execute("PRAGMA incremental_vacuum").fetchall()
                chk0 = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
                if chk0 and chk0[0][0] != 0:
                    return

            # Disk cap check across db + wal; never evict the just-saved report!
            if self._disk_footprint_bytes() > self.max_disk_bytes:
                for _ in range(25):
                    if self._disk_footprint_bytes() <= self.max_disk_bytes:
                        break
                    total_other = int(
                        conn.execute("SELECT COUNT(*) FROM reports WHERE report_id != ?", (guard_id,)).fetchone()[0]
                    )
                    if total_other <= 0:
                        conn.execute("PRAGMA incremental_vacuum").fetchall()
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
                        break
                    batch = max(1, min(50, (total_other + 4) // 5))
                    conn.execute("BEGIN")
                    cur = conn.execute(
                        "DELETE FROM reports WHERE report_id IN ("
                        "  SELECT report_id FROM reports WHERE report_id != ? ORDER BY created_ts ASC LIMIT ?"
                        ")",
                        (guard_id, batch),
                    )
                    deleted = cur.rowcount or 0
                    conn.execute("DELETE FROM sandbox_blobs WHERE report_id NOT IN (SELECT report_id FROM reports)")
                    conn.execute("COMMIT")
                    # CRITICAL: `.fetchall()` MUST be called so SQLite steps through ALL freed pages!
                    conn.execute("PRAGMA incremental_vacuum").fetchall()
                    chk = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
                    if deleted == 0 or (chk and chk[0][0] != 0):
                        break

    def get_admin_stats(
        self,
        period: str = "7d",
        daily_budget_usd: float = 10.0,
        hourly_limit: int = 120,
        verifier_configured: bool = False,
        tz_offset_sec: int = 0,
    ) -> dict[str, Any]:
        """Aggregated anonymized telemetry for the Owner-only admin panel (ZERO API keys/prompts)."""
        now = int(time.time())
        days_map = {
            "today": 1,
            "24h": 1,
            "week": 7,
            "7d": 7,
            "month": 30,
            "30d": 30,
            "90d": 90,
            "all": 36500,
        }
        norm_period = (period or "7d").strip().lower()
        if norm_period not in days_map:
            raise ValueError("invalid_period")
        if not isinstance(tz_offset_sec, int) or isinstance(tz_offset_sec, bool) or not (-43200 <= tz_offset_sec <= 50400):
            raise ValueError("invalid_tz_offset")
        days = days_map[norm_period]
        bucket_sec = 3600 if days <= 1 else 86400
        end_bucket = ((now + tz_offset_sec) // bucket_sec) * bucket_sec - tz_offset_sec
        if norm_period == "all":
            since = 0
            start_bucket: int | None = None
        elif days <= 1:
            start_bucket = end_bucket - 23 * 3600
            since = start_bucket
        else:
            start_bucket = end_bucket - (days - 1) * 86400
            since = start_bucket

        with self._connect() as conn:
            total = int(
                conn.execute(
                    "SELECT COUNT(*) FROM reports WHERE created_ts >= ? AND status != 'connection_error'", (since,)
                ).fetchone()[0]
            )
            unique_models = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT canonical_model) FROM reports WHERE created_ts >= ? AND status != 'connection_error'",
                    (since,),
                ).fetchone()[0]
            )
            unique_hosts = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT stats_host) FROM reports WHERE created_ts >= ? AND status != 'connection_error'",
                    (since,),
                ).fetchone()[0]
            )
            by_status_rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM reports WHERE created_ts >= ? AND status != 'connection_error' GROUP BY status",
                (since,),
            ).fetchall()
            by_status = {r["status"]: int(r["cnt"]) for r in by_status_rows}

            series_rows = conn.execute(
                """SELECT (((created_ts + ?) / ?) * ? - ?) AS bucket,
                          COUNT(*) AS total,
                          SUM(CASE WHEN status = 'verified' THEN 1 ELSE 0 END) AS verified,
                          SUM(CASE WHEN status = 'suspected_substitution' THEN 1 ELSE 0 END) AS suspected,
                          SUM(CASE WHEN status = 'incomplete' THEN 1 ELSE 0 END) AS incomplete,
                          0 AS errors
                   FROM reports WHERE created_ts >= ? AND status != 'connection_error'
                   GROUP BY bucket ORDER BY bucket ASC""",
                (tz_offset_sec, bucket_sec, bucket_sec, tz_offset_sec, since),
            ).fetchall()
            by_bucket = {
                int(r["bucket"]): {
                    "bucket": int(r["bucket"]),
                    "total": int(r["total"]),
                    "verified": int(r["verified"]),
                    "suspected": int(r["suspected"]),
                    "incomplete": int(r["incomplete"]),
                    "errors": int(r["errors"]),
                }
                for r in series_rows
            }

            top_models = [
                {"model": r["canonical_model"], "family": r["claimed_family"], "count": int(r["cnt"]),
                 "verified": int(r["v_cnt"]), "suspected": int(r["s_cnt"])}
                for r in conn.execute(
                    """SELECT canonical_model, claimed_family, COUNT(*) AS cnt,
                              SUM(CASE WHEN status='verified' THEN 1 ELSE 0 END) AS v_cnt,
                              SUM(CASE WHEN status='suspected_substitution' THEN 1 ELSE 0 END) AS s_cnt
                       FROM reports WHERE created_ts >= ? AND status != 'connection_error'
                       GROUP BY canonical_model ORDER BY cnt DESC LIMIT 12""",
                    (since,),
                ).fetchall()
            ]

            top_hosts = [
                {"host": r["stats_host"], "count": int(r["cnt"]), "verified": int(r["v_cnt"]), "suspected": int(r["s_cnt"])}
                for r in conn.execute(
                    """SELECT stats_host, COUNT(*) AS cnt,
                              SUM(CASE WHEN status='verified' THEN 1 ELSE 0 END) AS v_cnt,
                              SUM(CASE WHEN status='suspected_substitution' THEN 1 ELSE 0 END) AS s_cnt
                       FROM reports WHERE created_ts >= ? AND status != 'connection_error'
                       GROUP BY stats_host ORDER BY cnt DESC LIMIT 12""",
                    (since,),
                ).fetchall()
            ]

            d_spend = float(conn.execute("SELECT COALESCE(SUM(cost_usd), 0.0) FROM verifier_usage WHERE ts >= ?", (now - 86400,)).fetchone()[0])
            h_calls = int(conn.execute("SELECT COUNT(*) FROM verifier_usage WHERE ts >= ?", (now - 3600,)).fetchone()[0])
            avg_dur = float(
                conn.execute(
                    "SELECT COALESCE(AVG(duration_sec), 0.0) FROM reports WHERE created_ts >= ? AND status != 'connection_error'",
                    (since,),
                ).fetchone()[0]
            )
            paused_row = conn.execute("SELECT value FROM service_state WHERE key = 'paused'").fetchone()
            paused = bool(paused_row and paused_row["value"] == "1")
            db_bytes = self._disk_footprint_bytes()

        # Fill contiguous zero-count buckets so time-series charts never glue non-adjacent days/hours together.
        if start_bucket is not None:
            fill_start = start_bucket
        elif by_bucket:
            min_b = min(by_bucket)
            fill_start = max(min_b, end_bucket - 364 * bucket_sec)
        else:
            fill_start = None

        if fill_start is not None:
            series: list[dict[str, int]] = []
            cursor = fill_start
            while cursor <= end_bucket:
                series.append(
                    by_bucket.get(
                        cursor,
                        {"bucket": cursor, "total": 0, "verified": 0, "suspected": 0, "incomplete": 0, "errors": 0},
                    )
                )
                cursor += bucket_sec
        else:
            series = []

        verified = by_status.get("verified", 0)
        suspected = by_status.get("suspected_substitution", 0)
        incomplete = by_status.get("incomplete", 0)
        errors = by_status.get("connection_error", 0)
        return {
            "period": norm_period,
            "granularity": "hour" if days <= 1 else "day",
            "tz_offset_sec": tz_offset_sec,
            "generated_at_ts": now,
            "paused": paused,
            "totals": {
                "checks": total,
                "unique_models": unique_models,
                "unique_hosts": unique_hosts,
                "verified": verified,
                "suspected_substitution": suspected,
                "incomplete": incomplete,
                "connection_error": errors,
                "verified_pct": round(verified / total * 100.0, 1) if total else 0.0,
                "suspected_pct": round(suspected / total * 100.0, 1) if total else 0.0,
                "avg_duration_sec": round(avg_dur, 1),
            },
            "series": series,
            "top_models": top_models,
            "top_hosts": top_hosts,
            "verifier": {
                "configured": bool(verifier_configured),
                "daily_budget_usd": daily_budget_usd,
                "daily_spent_usd": round(d_spend, 4),
                "daily_remaining_usd": round(max(0.0, daily_budget_usd - d_spend), 4),
                "hourly_calls": h_calls,
                "hourly_limit": int(hourly_limit),
            },
            "storage": {
                "db_bytes": db_bytes,
                "max_disk_bytes": self.max_disk_bytes,
                "ttl_days": self.ttl_days,
            },
        }
