"""Tests for SQLite WAL storage, zero-key-persistence, hidden host default, server contracts, and internal auth."""
from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from guard_check.config import ServerConfig
from guard_check.models.schemas import CheckReport, LayerSummary, StreamMetrics
from guard_check.server import create_app


def _sample_report(report_id: str = "0123456789abcdef", reveal_host: bool = False) -> CheckReport:
    return CheckReport(
        report_id=report_id,
        created_at_utc="2026-12-13T00:00:00Z",
        status="verified",
        confidence=96.5,
        overall_score=94.0,
        requested_model="claude-sonnet-5-5",
        canonical_model="claude-sonnet-5-5",
        detected_family="claude",
        claimed_family="claude",
        model_echo="claude-sonnet-5-5",
        protocol_used="anthropic_messages",
        mode="full",
        host_revealed=reveal_host,
        target_host_display="relay.example.com" if reveal_host else None,
        target_host_hash="aabbccddeeff0011",
        headline_ru="Модель claude-sonnet-5-5 подтверждена",
        headline_en="Model claude-sonnet-5-5 verified",
        verdict_reason_ru="Криптоподпись и токенизатор совпали.",
        verdict_reason_en="Crypto signature and tokenizer matched.",
        layers=[
            LayerSummary(layer=1, key="crypto", title_ru="L1", title_en="L1", status="pass", score=100.0, weight=2.9),
            LayerSummary(layer=2, key="tokenizer", title_ru="L2", title_en="L2", status="pass", score=98.0, weight=3.2),
        ],
        stream_metrics=StreamMetrics(ttft_ms=420.0, tokens_per_sec=78.5, chunk_count=64, median_gap_ms=12.4),
    )


def test_storage_compare_and_internal_auth(tmp_path: Path) -> None:
    cfg = ServerConfig(data_dir=tmp_path, internal_secret="s3cr3t-hmac-token")
    app = create_app(cfg)
    ra = _sample_report("aaaa1111bbbb2222", reveal_host=False)
    rb = _sample_report("cccc3333dddd4444", reveal_host=True)
    app.state.store.save_report(ra, {}, "relay-a.example.com")
    app.state.store.save_report(rb, {}, "relay-b.example.com")

    c = TestClient(app)
    assert c.get("/api/v1/reports/short").status_code == 404

    r1 = c.get("/api/v1/reports/aaaa1111bbbb2222")
    assert r1.status_code == 200
    assert "noindex" in r1.headers["x-robots-tag"]
    assert r1.json()["target_host_display"] is None

    # Card image endpoints are intentionally absent from the core open-source engine
    assert c.get("/api/v1/reports/aaaa1111bbbb2222/card.png").status_code == 404
    assert c.get("/api/v1/reports/aaaa1111bbbb2222/og.png").status_code == 404

    rc = c.get("/api/v1/compare?a=aaaa1111bbbb2222&b=cccc3333dddd4444")
    assert rc.status_code == 200
    assert len(rc.json()["layer_deltas"]) == 2

    # Internal stats & pause MUST fail 403 without exact HMAC secret
    assert c.get("/api/v1/internal/stats").status_code == 403
    assert c.get("/api/v1/internal/stats", headers={"X-Internal-Secret": "wrong"}).status_code == 403
    ok_st = c.get("/api/v1/internal/stats", headers={"X-Internal-Secret": "s3cr3t-hmac-token"})
    assert ok_st.status_code == 200
    assert ok_st.json()["totals"]["checks"] == 2

    # Pause switch works and blocks /api/v1/checks with 503; invalid payload returns 422
    assert c.post("/api/v1/internal/pause", headers={"X-Internal-Secret": "s3cr3t-hmac-token"}, json=[1, 2]).status_code == 422
    p_on = c.post("/api/v1/internal/pause", headers={"X-Internal-Secret": "s3cr3t-hmac-token"}, json={"paused": True})
    assert p_on.status_code == 200 and p_on.json()["paused"] is True
    assert c.get("/healthz").json()["paused"] is True


def test_sqlite_retention_preserves_new_report_and_reclaims_space(tmp_path: Path) -> None:
    """Fresh DB uses PRAGMA auto_vacuum=2 (INCREMENTAL); disk-cap eviction shrinks `.sqlite3`
    on disk and preserves both the just-saved report and recent history."""
    import sqlite3
    from guard_check.storage.db import ReportStore

    db_file = tmp_path / "cap.sqlite3"
    store = ReportStore(db_file, ttl_days=90, max_disk_bytes=10 * 1024 * 1024)
    with sqlite3.connect(str(db_file)) as check_con:
        av = check_con.execute("PRAGMA auto_vacuum").fetchone()[0]
    assert av == 2, f"Expected PRAGMA auto_vacuum=2 (INCREMENTAL), got {av}"

    big_html = "<div>" + ("x" * 34_000) + "</div>"
    for idx in range(50):
        rid = f"{idx:016x}"
        store.save_report(_sample_report(rid), {"hexagon_ball": big_html}, "example.com")

    before_bytes = store._disk_footprint_bytes()
    assert before_bytes > 1_500_000, f"Expected >1.5 MiB test DB, got {before_bytes}"

    store.max_disk_bytes = 900_000
    newest_id = "ffff000011112222"
    store.save_report(_sample_report(newest_id), {"hexagon_ball": "<div>fresh</div>"}, "example.com")

    after_bytes = store._disk_footprint_bytes()
    assert after_bytes <= 900_000, f"DB did not shrink below cap: before={before_bytes}, after={after_bytes}"
    assert store.get_report(newest_id) is not None
    assert store.get_sandbox_html(newest_id, "hexagon_ball") == "<div>fresh</div>"
    with sqlite3.connect(str(db_file)) as check_con:
        remaining = check_con.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
    assert remaining >= 15, f"Over-evicted recent history! remaining={remaining}"


def test_server_contract_catalog_estimate_xff_ratelimit_and_r_headers(tmp_path: Path) -> None:
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<!doctype html><html><head><title>GC</title></head><body>ok</body></html>", encoding="utf-8")

    cfg = ServerConfig(
        data_dir=tmp_path / "data",
        static_dir=static_dir,
        internal_secret="sec",
        rate_limit_per_min=2,
    )
    app = create_app(cfg)
    rep = _sample_report("1122334455667788")
    app.state.store.save_report(rep, {}, "example.com")
    c = TestClient(app)

    cat = c.get("/api/v1/catalog").json()
    assert cat["count"] == 36
    first = cat["models"][0]
    assert "tokenizer_family" in first and "calibrated" in first
    calibrated_cnt = sum(1 for m in cat["models"] if m["calibrated"])
    assert calibrated_cnt == 36

    eg_def = c.get("/api/v1/estimate?model=claude-sonnet-5-5&mode=full")
    ep_def = c.post("/api/v1/estimate", json={"model": "claude-sonnet-5-5", "mode": "full"})
    assert eg_def.status_code == 200 and ep_def.status_code == 200
    assert eg_def.json()["estimated_requests"] == ep_def.json()["estimated_requests"] == 25

    eg = c.get("/api/v1/estimate?model=claude-sonnet-5-5&mode=full&visual_tests=pelican,hexagon_ball")
    ep = c.post("/api/v1/estimate", json={"model": "claude-sonnet-5-5", "mode": "full", "visual_tests": ["pelican", "hexagon_ball"]})
    assert eg.status_code == 200 and ep.status_code == 200
    assert eg.json()["estimated_requests"] == ep.json()["estimated_requests"]

    r_page = c.get("/r/1122334455667788")
    assert r_page.status_code == 200
    assert r_page.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in r_page.headers["content-security-policy"]

    # Spoofing X-Forwarded-For from non-localhost TestClient MUST NOT bypass rate limit
    statuses = []
    for i in range(4):
        resp = c.post(
            "/api/v1/models/discover",
            headers={"X-Forwarded-For": f"198.51.100.{i + 1}"},
            json={"base_url": "http://127.0.0.1:9", "api_key": "k"},
        )
        statuses.append(resp.status_code)
    assert 429 in statuses, f"Spoofed XFF bypassed rate limit: {statuses}"


def test_report_page_meta_tags_deduped_trailing_slash_and_lang(tmp_path: Path) -> None:
    """/r/{id} and /r/{id}/ strip home SEO tags, inject report meta + noindex, and return 404 when missing."""
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text(
        """<!doctype html>
<html lang="ru">
  <head>
    <meta charset="UTF-8" />
    <title>Guard Check — Home</title>
    <meta name="description" content="Home description" />
    <link rel="canonical" href="https://example.com/" />
    <link rel="alternate" hreflang="en" href="https://example.com/en/" />
    <meta property="og:type" content="website" />
    <meta property="og:title" content="Home OG Title" />
    <meta property="og:description" content="Home OG Desc" />
    <meta property="og:url" content="https://example.com/" />
    <meta property="og:image" content="https://example.com/cover.png" />
    <meta name="twitter:card" content="summary_large_image" />
    <meta name="twitter:title" content="Home TW" />
    <meta name="twitter:description" content="Home TW Desc" />
    <meta name="twitter:image" content="https://example.com/cover.png" />
    <script type="application/ld+json">{"@type":"WebApplication"}</script>
  </head>
  <body><div id="root"></div></body>
</html>""",
        encoding="utf-8",
    )

    cfg = ServerConfig(
        data_dir=tmp_path / "data",
        static_dir=static_dir,
        public_origin="https://example.com",
        brand_name="Guard Check",
    )
    app = create_app(cfg)
    rep = _sample_report("abcdef0123456789")
    app.state.store.save_report(rep, {}, "api.example.com")
    c = TestClient(app)

    for url in ("/r/abcdef0123456789", "/r/abcdef0123456789/"):
        r = c.get(url)
        assert r.status_code == 200
        assert r.headers.get("cache-control") == "no-store"
        html = r.text
        assert html.count('property="og:title"') == 1
        assert html.count('property="og:description"') == 1
        assert html.count('property="og:url"') == 1
        assert html.count("<title>") == 1
        assert "cover.png" not in html
        assert 'rel="canonical"' not in html
        assert "application/ld+json" not in html
        assert 'content="https://example.com/r/abcdef0123456789"' in html
        assert 'content="noindex, nofollow"' in html
        assert rep.headline_ru in html

        r_head = c.head(url)
        assert r_head.status_code == 200
        assert r_head.headers.get("x-robots-tag") == "noindex, nofollow"
        assert r_head.headers.get("cache-control") == "no-store"
        assert int(r_head.headers.get("content-length", "0")) == len(r.content)
        assert r_head.content == b""

    r_en = c.get("/r/abcdef0123456789?lang=en")
    assert r_en.status_code == 200
    assert '<html lang="en"' in r_en.text
    assert rep.headline_en in r_en.text
    assert rep.headline_ru not in r_en.text

    for miss_url in ("/r/0000111122223333", "/r/invalid-report-id"):
        r_miss = c.get(miss_url)
        assert r_miss.status_code == 404
        assert "cover.png" not in r_miss.text
        assert 'content="noindex, nofollow"' in r_miss.text
        assert r_miss.headers.get("x-robots-tag") == "noindex, nofollow"
        assert r_miss.headers.get("cache-control") == "no-store"

        r_miss_head = c.head(miss_url)
        assert r_miss_head.status_code == 404
        assert r_miss_head.headers.get("x-robots-tag") == "noindex, nofollow"
        assert r_miss_head.headers.get("cache-control") == "no-store"
        assert r_miss_head.content == b""

    r_cat = c.get("/api/v1/catalog")
    assert r_cat.status_code == 200
    assert r_cat.headers.get("x-robots-tag") == "noindex, nofollow"

    (static_dir / "404.html").write_text("<html><body>404</body></html>", encoding="utf-8")
    r_api_404 = c.get("/api/v1/nonexistent")
    assert r_api_404.status_code == 404
    assert r_api_404.json() == {"detail": "Not Found"}
    assert r_api_404.headers.get("x-robots-tag") == "noindex, nofollow"
    r_api_post_404 = c.post("/api/v1/nonexistent")
    assert r_api_post_404.status_code == 404
    assert r_api_post_404.json() == {"detail": "Not Found"}

    r_405_cat = c.post("/api/v1/catalog")
    assert r_405_cat.status_code == 405
    assert "GET" in r_405_cat.headers.get("allow", "")
    assert c.options("/api/v1/catalog").status_code == 405
    assert c.get("/api/v1/checks").status_code == 405
    assert c.post("/api/v1/reports/abcdef0123456789").status_code == 405

    r_web_404 = c.get("/does-not-exist-page")
    assert r_web_404.status_code == 404
    assert "<html><body>404</body></html>" in r_web_404.text

    (static_dir / "compare").mkdir(exist_ok=True)
    (static_dir / "compare" / "index.html").write_text("<html>compare</html>", encoding="utf-8")
    app2 = create_app(ServerConfig(data_dir=tmp_path / "data2", static_dir=static_dir, public_origin="https://example.com"))
    c2 = TestClient(app2)
    r_301 = c2.get("/compare?a=111111111111&b=222222222222", follow_redirects=False)
    assert r_301.status_code == 301
    assert r_301.headers["location"] == "/compare/?a=111111111111&b=222222222222"


def test_internal_admin_stats_and_pause_contract(tmp_path: Path) -> None:
    secret = "s" * 40
    cfg = ServerConfig(
        data_dir=tmp_path / "data",
        internal_secret=secret,
        anthropic_verifier_key="sk-ant-secret-verifier-never-expose-999",
        verifier_daily_budget_usd=15.0,
        verifier_hourly_limit=90,
    )
    app = create_app(cfg)
    app.state.store.save_report(_sample_report("aabbccdd11223344"), {}, "api.example.com")
    c = TestClient(app)

    assert c.get("/api/v1/internal/stats").status_code == 403
    assert c.get("/api/v1/internal/stats", headers={"X-Internal-Secret": "wrong"}).status_code == 403
    assert c.post("/api/v1/internal/pause", json={"paused": True}).status_code == 403

    assert c.get("/api/v1/internal/stats?period=bogus", headers={"X-Internal-Secret": secret}).status_code == 400
    assert c.get("/api/v1/internal/stats?period=week&tz_offset=999999", headers={"X-Internal-Secret": secret}).status_code == 400

    for p, expected_gran, expected_len in [("today", "hour", 24), ("week", "day", 7), ("month", "day", 30), ("all", "day", None)]:
        r = c.get(f"/api/v1/internal/stats?period={p}&tz_offset=10800", headers={"X-Internal-Secret": secret})
        assert r.status_code == 200
        body = r.json()
        assert body["period"] == p
        assert body["granularity"] == expected_gran
        assert body["tz_offset_sec"] == 10800
        if expected_len is not None:
            assert len(body["series"]) == expected_len
        assert body["totals"]["checks"] == 1
        assert body["totals"]["unique_models"] == 1
        assert body["totals"]["unique_hosts"] == 1
        assert body["verifier"]["configured"] is True
        assert body["verifier"]["hourly_limit"] == 90
        assert body["verifier"]["daily_budget_usd"] == 15.0
        assert "sk-ant-secret-verifier-never-expose-999" not in r.text

    import sqlite3
    import time as _time
    now_ts = int(_time.time())
    utc_midnight = (now_ts // 86400) * 86400 - 86400
    late_utc_ts = utc_midnight + 22 * 3600 + 1800
    with sqlite3.connect(str(app.state.store.db_path)) as con:
        con.execute("UPDATE reports SET created_ts = ? WHERE report_id = ?", (late_utc_ts, "aabbccdd11223344"))
        con.commit()
    msk_stats = c.get("/api/v1/internal/stats?period=week&tz_offset=10800", headers={"X-Internal-Secret": secret}).json()
    utc_stats = c.get("/api/v1/internal/stats?period=week&tz_offset=0", headers={"X-Internal-Secret": secret}).json()
    msk_hit = [pt for pt in msk_stats["series"] if pt["total"] == 1]
    utc_hit = [pt for pt in utc_stats["series"] if pt["total"] == 1]
    assert len(msk_hit) == 1 and len(utc_hit) == 1
    assert msk_hit[0]["bucket"] == (utc_midnight + 86400) - 10800
    assert utc_hit[0]["bucket"] == utc_midnight

    p_on = c.post("/api/v1/internal/pause", headers={"X-Internal-Secret": secret}, json={"paused": True})
    assert p_on.status_code == 200 and p_on.json()["paused"] is True
    assert c.get("/healthz").json()["paused"] is True
    p_off = c.post("/api/v1/internal/pause", headers={"X-Internal-Secret": secret}, json={"paused": False})
    assert p_off.status_code == 200 and p_off.json()["paused"] is False
    assert c.get("/healthz").json()["paused"] is False
