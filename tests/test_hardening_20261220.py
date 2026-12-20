"""Hardening regression & negative-control tests (20.12.2026):
- URL query/fragment/control-char injection rejection in validate_target_url & endpoints
- Strict model & ASCII api_key validation + zero api_key leakage in 422 responses
- Structural HTTP 200 payload validation across all 4 protocols (non-stream & SSE stream)
- Gemini native model path quoting and honest model_echo (no synthetic fallback)
- l1_protocol_trace info-only when both response_id and model_echo are empty
- connection_error never persisted to SQLite/admin stats, masked host, 404 on report/compare endpoints
- ReportStore.has_report reflects SQLite deletions accurately
- detect_protocol preserves native non-404/405 error and short-circuits on 402
- Honest duration estimates in catalog
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from guard_check.config import ServerConfig
from guard_check.engine.layer1_crypto import run_layer1_crypto_and_protocol
from guard_check.models.catalog import estimate_check_cost, get_model_profile
from guard_check.models.schemas import CheckReport, StreamMetrics, validate_api_key_ascii, validate_model_name
from guard_check.protocols.client import UnifiedResponse, UniversalAPIClient
from guard_check.security.ssrf import SSRFBlockedError, validate_target_url
from guard_check.server import create_app


class _StubServer:
    """Real loopback HTTP server simulating external endpoints (never mocks Guard Check internals)."""

    def __init__(self, handler_fn):
        self._handler_fn = handler_fn
        self.requests: list[tuple[str, str, bytes]] = []
        outer = self

        class _H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(n) if n > 0 else b""
                outer.requests.append(("POST", self.path, body))
                status, headers, payload = outer._handler_fn("POST", self.path, body, dict(self.headers))
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                outer.requests.append(("GET", self.path, b""))
                status, headers, payload = outer._handler_fn("GET", self.path, b"", dict(self.headers))
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                pass

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.port = self._srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._srv.shutdown()
        self._srv.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _make_app(tmp_path: Path, *, allow_local: bool = True) -> TestClient:
    static_dir = tmp_path / "static"
    static_dir.mkdir(exist_ok=True)
    (static_dir / "index.html").write_text(
        '<!doctype html><html lang="ru"><head><title>Guard Check</title></head><body><div id="root"></div></body></html>',
        encoding="utf-8",
    )
    cfg = ServerConfig(
        data_dir=tmp_path / "data",
        static_dir=static_dir,
        allow_insecure_local_test=allow_local,
        internal_secret="s" * 40,
        rate_limit_per_min=200,
    )
    return TestClient(create_app(cfg))


@pytest.mark.parametrize("bad_url", [
    "https://api.example.com/v1/messages/count_tokens?x=",
    "https://api.example.com/v1?api-version=2025-01-01",
    "https://api.example.com/v1/messages/count_tokens#",
    "https://api.example.com/v1#frag",
    "https://api.example.com/v1;param=1",
    "https://api.example.com\\evil",
    "https://api.example.com/v1\r\nX-Injected: 1",
    "https://api.example.com/v1 extra",
    "https://api.example.com/v1\x85ctrl",
    "https://api.example.com/v1\xa0nbsp",
])
def test_ssrf_blocks_query_fragment_params_and_controls_even_in_local_mode(bad_url: str) -> None:
    with pytest.raises(SSRFBlockedError):
        validate_target_url(bad_url, allow_insecure_local_test=False)
    with pytest.raises(SSRFBlockedError):
        validate_target_url(bad_url, allow_insecure_local_test=True)


@pytest.mark.parametrize("bad_model", [
    '"><svg/onload=1>{{7*7}};sleep 3 #',
    "{{7/0}}",
    "{0.__class__.__init__.__globals__}",
    "<style>*{background:#f00!important}</style>",
    "$(sleep 5);{{7*7}}",
    "../etc/passwd",
    "anthropic//claude-opus-5-5",
    "claude-opus-5-5/",
    "model with spaces",
    "model\ninjected",
])
def test_model_validator_rejects_xss_ssti_and_traversal(bad_model: str) -> None:
    with pytest.raises(ValueError):
        validate_model_name(bad_model)


@pytest.mark.parametrize("ok_model", [
    "claude-opus-5-5",
    "claude-opus-4-7[1m]",
    "anthropic/claude-opus-5-5:thinking",
    "claude-sonnet-4-7@20260501",
    "us.anthropic.claude-opus-4-20250514-v1:0",
    "models/gemini-4-neon",
    "gpt-6.3-astra",
    "k3.1-pro",
    "custom-model-1",
    "vendor/model+v2_beta",
])
def test_model_validator_accepts_legitimate_ids(ok_model: str) -> None:
    assert validate_model_name(ok_model) == ok_model


def test_api_key_ascii_validation_and_422_redaction(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    secret_non_ascii = "sk-тестовый-секрет-12345"
    with pytest.raises(ValueError):
        validate_api_key_ascii(secret_non_ascii)
    with pytest.raises(ValueError):
        validate_api_key_ascii("sk-with space")
    with pytest.raises(ValueError):
        validate_api_key_ascii("sk-line\r\nbreak")
    assert validate_api_key_ascii("  sk-valid-key_123  ") == "sk-valid-key_123"

    # Server 422 MUST NOT echo the invalid api_key back to client
    r = client.post(
        "/api/v1/checks",
        json={
            "base_url": "https://api.example.com",
            "api_key": secret_non_ascii,
            "model": "claude-sonnet-5-5",
            "mode": "quick",
        },
    )
    assert r.status_code == 422
    assert secret_non_ascii not in r.text
    assert "тестовый" not in r.text

    # Non-dict JSON body (list/string) MUST ALSO never echo api_key canary in 422
    canary = "sk-SUPER-SECRET-CANARY-98765"
    r_arr = client.post("/api/v1/checks", content=json.dumps([canary]), headers={"Content-Type": "application/json"})
    assert r_arr.status_code == 422 and canary not in r_arr.text
    r_str = client.post("/api/v1/checks", content=json.dumps(canary), headers={"Content-Type": "application/json"})
    assert r_str.status_code == 422 and canary not in r_str.text

    # XSS in model rejected on POST /checks, POST /estimate, and GET /estimate with 0 DB rows
    r_xss = client.post(
        "/api/v1/checks",
        json={
            "base_url": "https://api.example.com",
            "api_key": "sk-valid-ascii-key",
            "model": '"><svg/onload=1>{{7*7}};sleep 3 #',
            "mode": "quick",
        },
    )
    assert r_xss.status_code == 422
    assert client.post("/api/v1/estimate", json={"model": "{{7/0}}"}).status_code == 422
    assert client.get("/api/v1/estimate", params={"model": "<style>x</style>"}).status_code == 422

    # Query injection in base_url rejected before outbound request, 0 DB rows
    r_q = client.post(
        "/api/v1/checks",
        json={
            "base_url": "https://api.example.com/v1/messages/count_tokens?x=",
            "api_key": "sk-valid-ascii-key",
            "model": "custom-model-1",
            "mode": "quick",
        },
    )
    assert r_q.status_code == 200
    assert "event: error" in r_q.text and "ssrf_blocked" in r_q.text
    stats = client.get("/api/v1/internal/stats?period=all", headers={"X-Internal-Secret": "s" * 40}).json()
    assert stats["totals"]["checks"] == 0


@pytest.mark.asyncio
async def test_all_four_protocols_reject_non_protocol_200_json_and_non_sse_stream() -> None:
    def _handler(_method, _path, _body, _headers):
        # Mimic /v1/messages/count_tokens returning HTTP 200 {"input_tokens": 1645, "estimated": true}
        return 200, {"Content-Type": "application/json"}, json.dumps({"input_tokens": 1645, "estimated": True}).encode()

    with _StubServer(_handler) as srv:
        async with UniversalAPIClient(srv.url, "sk-test-123", allow_insecure_local_test=True) as cli:
            r_ant = await cli.call_anthropic({"model": "claude-opus-5-5", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]})
            r_chat = await cli.call_openai_chat({"model": "custom-model-1", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]})
            r_resp = await cli.call_openai_responses({"model": "gpt-6.3-astra", "max_output_tokens": 32, "input": [{"role": "user", "content": "hi"}]})
            r_gem = await cli.call_gemini_native("gemini-4-neon", {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
            assert r_ant.status_code == 0
            assert r_chat.status_code == 0
            assert r_resp.status_code == 0
            assert r_gem.status_code == 0

            # Streaming calls against JSON 200 (0 valid SSE frames) MUST also return status_code == 0
            s_ant = await cli.call_anthropic({"model": "claude-opus-5-5", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]}, stream=True)
            s_chat = await cli.call_openai_chat({"model": "custom-model-1", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]}, stream=True)
            s_resp = await cli.call_openai_responses({"model": "gpt-6.3-astra", "max_output_tokens": 32, "input": [{"role": "user", "content": "hi"}]}, stream=True)
            s_gem = await cli.call_gemini_native("gemini-4-neon", {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}, stream=True)
            assert s_ant.status_code == 0
            assert s_chat.status_code == 0
            assert s_resp.status_code == 0
            assert s_gem.status_code == 0

    # Gemini promptFeedback SAFETY without candidates must preserve safety/blockReason in error_message
    def _gemini_safety(_method, _path, _body, _headers):
        return 200, {"Content-Type": "application/json"}, json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode()

    with _StubServer(_gemini_safety) as srv_g:
        async with UniversalAPIClient(srv_g.url, "sk-test-123", allow_insecure_local_test=True) as cli:
            rg = await cli.call_gemini_native("gemini-4-neon", {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
            assert rg.status_code == 0
            assert "safety" in (rg.error_message or "").lower() and "SAFETY" in (rg.error_message or "")

    # OpenAI Responses SSE response.failed must NOT pass as status_code == 200
    def _resp_failed_sse(_method, _path, _body, _headers):
        sse = b'event: response.failed\ndata: {"type":"response.failed","response":{"status":"failed","error":{"message":"server_error"}}}\n\n'
        return 200, {"Content-Type": "text/event-stream"}, sse

    with _StubServer(_resp_failed_sse) as srv_r:
        async with UniversalAPIClient(srv_r.url, "sk-test-123", allow_insecure_local_test=True) as cli:
            rr = await cli.call_openai_responses({"model": "gpt-6.3-astra", "input": [{"role": "user", "content": "hi"}]}, stream=True)
            assert rr.status_code == 0
            assert "server_error" in (rr.error_message or "")


@pytest.mark.asyncio
async def test_gemini_native_quotes_model_path_and_does_not_fabricate_model_echo() -> None:
    def _handler(_method, _path, _body, _headers):
        payload = {"candidates": [{"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}]}
        return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()

    with _StubServer(_handler) as srv:
        async with UniversalAPIClient(srv.url, "sk-test-123", allow_insecure_local_test=True) as cli:
            r = await cli.call_gemini_native("vendor/gemini-4-neon", {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
            assert r.status_code == 200
            assert r.model_echo is None
            assert srv.requests[-1][1] == "/v1beta/models/vendor%2Fgemini-4-neon:generateContent"


@pytest.mark.asyncio
async def test_l1_protocol_trace_is_info_not_pass_when_id_and_echo_both_empty() -> None:
    def _handler(_method, _path, _body, _headers):
        return 404, {"Content-Type": "application/json"}, b'{"error":"not found"}'

    with _StubServer(_handler) as srv:
        async with UniversalAPIClient(srv.url, "sk-test-123", allow_insecure_local_test=True) as cli:
            probe = UnifiedResponse(status_code=200, protocol="openai_chat", latency_ms=10.0, response_id="", model_echo="")
            dets, _notices, _u = await run_layer1_crypto_and_protocol(
                cli, "openai_chat", "custom-model-1", get_model_profile("custom-model-1"), probe, mode="quick"
            )
            pt = next(d for d in dets if d.id == "l1_protocol_trace")
            assert pt.status == "info"
            assert pt.weight == 0.0
            assert pt.score is None


@pytest.mark.asyncio
async def test_detect_protocol_preserves_native_error_and_short_circuits_on_402() -> None:
    # Case 1: Responses returns 400 (native error), Chat returns 404 (unsupported) -> must return Responses 400
    def _responses_only_handler(_method, path, _body, _headers):
        if path.endswith("/responses"):
            return 400, {"Content-Type": "application/json"}, b'{"error":{"message":"stream must be true"}}'
        return 404, {"Content-Type": "application/json"}, b'{"error":{"message":"only supports Responses API"}}'

    with _StubServer(_responses_only_handler) as srv:
        async with UniversalAPIClient(srv.url, "sk-test", allow_insecure_local_test=True) as cli:
            proto, resp = await cli.detect_protocol("gpt-6.3-astra", "auto")
            assert proto == "openai_responses"
            assert resp.status_code == 400
            assert "stream must be true" in (resp.error_message or "")

    # Case 2: Anthropic returns 404, OpenAI Chat returns 401 -> must surface real 401 from Chat
    def _openai_only_handler(_method, path, _body, _headers):
        if path.endswith("/messages"):
            return 404, {"Content-Type": "application/json"}, b'{"error":"not found"}'
        return 401, {"Content-Type": "application/json"}, b'{"error":{"message":"Invalid API key"}}'

    with _StubServer(_openai_only_handler) as srv:
        async with UniversalAPIClient(srv.url, "sk-test", allow_insecure_local_test=True) as cli:
            proto, resp = await cli.detect_protocol("claude-sonnet-5-5", "auto")
            assert proto == "openai_chat"
            assert resp.status_code == 401

    # Case 3: Native returns 402 -> must stop immediately without calling fallback protocols
    def _402_handler(_method, _path, _body, _headers):
        return 402, {"Content-Type": "application/json"}, b'{"error":{"message":"insufficient_credit"}}'

    with _StubServer(_402_handler) as srv:
        async with UniversalAPIClient(srv.url, "sk-test", allow_insecure_local_test=True) as cli:
            proto, resp = await cli.detect_protocol("claude-opus-5-5", "auto")
            assert proto == "anthropic_messages"
            assert resp.status_code == 402
            assert len(srv.requests) == 1

    # Case 4: Anthropic x-api-key returns 401, Bearer retry returns 402 -> must short-circuit with 402
    def _401_then_402_handler(_method, _path, _body, headers):
        if headers.get("Authorization", "").startswith("Bearer "):
            return 402, {"Content-Type": "application/json"}, b'{"error":{"message":"insufficient_credit"}}'
        return 401, {"Content-Type": "application/json"}, b'{"error":{"message":"use bearer"}}'

    with _StubServer(_401_then_402_handler) as srv:
        async with UniversalAPIClient(srv.url, "sk-test", allow_insecure_local_test=True) as cli:
            proto, resp = await cli.detect_protocol("claude-opus-5-5", "auto")
            assert proto == "anthropic_messages"
            assert resp.status_code == 402
            assert len(srv.requests) == 2


def test_connection_error_not_persisted_and_excluded_from_stats(tmp_path: Path) -> None:
    def _count_tokens_spoof(_method, _path, _body, _headers):
        return 200, {"Content-Type": "application/json"}, b'{"input_tokens": 38, "estimated": true}'

    client = _make_app(tmp_path)
    with _StubServer(_count_tokens_spoof) as srv:
        r = client.post(
            "/api/v1/checks",
            json={
                "base_url": srv.url,
                "api_key": "sk-empty-balance",
                "model": "custom-model-1",
                "mode": "full",
                "reveal_host": True,
                "save_report": True,
            },
        )
        assert r.status_code == 200
        assert "event: report_ready" in r.text
        data_line = [ln for ln in r.text.splitlines() if ln.startswith("data:")][-1]
        rep = json.loads(data_line[5:].strip())
        assert rep["status"] == "connection_error"
        assert rep["host_revealed"] is False
        assert rep["target_host_display"] is None
        rid = rep["report_id"]

    # 0 rows persisted to SQLite, and ALL server report/compare endpoints return 404!
    db_path = tmp_path / "data" / "reports.sqlite3"
    conn = sqlite3.connect(str(db_path))
    assert conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 0
    conn.close()

    assert client.get(f"/api/v1/reports/{rid}").status_code == 404
    assert client.get(f"/r/{rid}").status_code == 404
    assert client.get(f"/api/v1/compare?a={rid}&b={rid}").status_code == 404

    # Historical connection_error rows in SQLite are ALSO excluded from get_admin_stats
    store = client.app.state.store
    old_err = CheckReport(
        report_id="1122334455667788",
        created_at_utc="2026-12-19T12:00:00Z",
        status="connection_error",
        confidence=100.0,
        overall_score=None,
        requested_model="gpt-6-astra",
        canonical_model="gpt-6-astra",
        detected_family="unknown",
        claimed_family="openai",
        protocol_used="openai_chat",
        mode="full",
        target_host_hash="deadbeef12345678",
        headline_ru="Ошибка",
        headline_en="Error",
        verdict_reason_ru="Ошибка",
        verdict_reason_en="Error",
        duration_sec=0.3,
        lang="ru",
    )
    ok_rep = old_err.model_copy(update={
        "report_id": "aabbccdd11223344",
        "status": "verified",
        "overall_score": 99.0,
        "duration_sec": 200.0,
    })
    store.save_report(old_err, {}, "broken-relay.example.com")
    store.save_report(ok_rep, {}, "good-relay.example.com")

    stats = client.get("/api/v1/internal/stats?period=all", headers={"X-Internal-Secret": "s" * 40}).json()
    assert stats["totals"]["checks"] == 1
    assert stats["totals"]["verified"] == 1
    assert stats["totals"]["connection_error"] == 0
    assert stats["totals"]["verified_pct"] == 100.0
    assert stats["totals"]["avg_duration_sec"] == 200.0
    assert [h["host"] for h in stats["top_hosts"]] == ["good-relay.example.com"]
    assert store.has_report(ok_rep.report_id) is True
    assert store.has_report("0000000000000000") is False
    assert store.has_report("invalid-report-id!") is False

    # Deleting directly from SQLite is immediately reflected by has_report
    conn = sqlite3.connect(str(db_path))
    conn.execute("DELETE FROM reports WHERE report_id = ?", (ok_rep.report_id,))
    conn.commit()
    conn.close()
    assert store.has_report(ok_rep.report_id) is False


def test_updated_duration_estimates() -> None:
    est_q = estimate_check_cost("claude-sonnet-5-5", mode="quick")
    est_f = estimate_check_cost("claude-sonnet-5-5", mode="full", visual_test="pelican")
    est_fl = estimate_check_cost("claude-sonnet-5-5", mode="full", visual_test="pelican", include_long_context=True)
    est_v = estimate_check_cost("claude-sonnet-5-5", mode="visual", visual_test="pelican")
    assert est_q["estimated_seconds"] == 90
    assert est_f["estimated_seconds"] == 185
    assert est_fl["estimated_seconds"] == 225
    assert est_v["estimated_seconds"] == 20
