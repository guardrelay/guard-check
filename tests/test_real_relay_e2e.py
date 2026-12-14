"""Real HTTP End-to-End Tests against live local Honest Relay vs Fake/Tampered/Buffered Relays."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from guard_check.config import ServerConfig
from guard_check.engine.layer2_tokenizer import TOKENIZER_PROBES
from guard_check.engine.runner import run_check_sync
from guard_check.models.schemas import CheckRequest
from guard_check.storage.db import ReportStore

# Empirically measured Claude 5.5 (`anthropic_v5`) and OpenAI (`openai_o200k`) token vectors
CLAUDE_V5_COUNTS = {
    "en_prose": 30, "ru_cyrillic": 35, "cjk_mixed": 31, "arabic": 50,
    "emoji_zwj": 43, "digits_12": 15, "python_code": 44, "json_compact": 45,
    "whitespace_tabs": 16, "punct_symbols": 25, "math_unicode": 38, "url_uuid": 45,
    "contractions": 26, "camel_snake": 37, "rare_latin": 38, "base64_chunk": 52,
}
OPENAI_O200K_COUNTS = {
    "en_prose": 14, "ru_cyrillic": 23, "cjk_mixed": 28, "arabic": 21,
    "emoji_zwj": 33, "digits_12": 15, "python_code": 31, "json_compact": 30,
    "whitespace_tabs": 10, "punct_symbols": 14, "math_unicode": 28, "url_uuid": 36,
    "contractions": 15, "camel_snake": 14, "rare_latin": 25, "base64_chunk": 36,
}


def _count_text_tokens(text: str, table: dict[str, int]) -> int:
    total = 9
    for pk, pv in TOKENIZER_PROBES.items():
        c = text.count(pv)
        if c:
            total += c * table[pk]
    if total == 9:
        total += max(1, len(text) // 4)
    return total


def _make_relay_app(mode: str) -> FastAPI:
    """Create a real ASGI HTTP server simulating:
    - mode="honest_claude": real signature + prefix binding + Claude v5 tokenizer + live chunked SSE
    - mode="tamper_accept": accepts 1-byte tampered thinking signatures (negative control #1!)
    - mode="wrong_tokenizer": claims claude-opus-5-5 but uses OpenAI o200k token counts (negative control #2!)
    - mode="buffered_stream": delays 1.3s then dumps entire stream in 1 chunk (negative control #3!)
    """
    app = FastAPI()
    tok_table = OPENAI_O200K_COUNTS if mode == "wrong_tokenizer" else CLAUDE_V5_COUNTS
    valid_sigs: dict[str, str] = {}  # sig -> prefix_hash

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(req: Request):
        body = await req.json()
        msgs = body.get("messages") or []
        txt = "".join(str(m.get("content") or "") for m in msgs)
        return {"input_tokens": _count_text_tokens(txt, tok_table)}

    @app.post("/v1/messages")
    async def messages(req: Request):
        body = await req.json()
        model = body.get("model", "claude-opus-5-5")
        msgs = body.get("messages") or []
        sys_txt = json.dumps(body.get("system") or "", sort_keys=True)
        is_stream = bool(body.get("stream"))

        # Check replay of assistant thinking block
        if len(msgs) >= 3 and isinstance(msgs[1].get("content"), list):
            for blk in msgs[1]["content"]:
                if isinstance(blk, dict) and blk.get("type") == "thinking":
                    sig = str(blk.get("signature") or "")
                    if mode != "tamper_accept":
                        if sig not in valid_sigs:
                            return JSONResponse(status_code=400, content={"error": {"type": "invalid_request_error", "message": "messages.1.content.0: Invalid `signature` in `thinking` block"}})
                        ph = hashlib.sha256((sys_txt + json.dumps(msgs[0], sort_keys=True)).encode()).hexdigest()
                        if valid_sigs[sig] != ph:
                            return JSONResponse(status_code=400, content={"error": {"type": "invalid_request_error", "message": "messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation."}})

        last_content = msgs[-1].get("content")
        last_txt = last_content if isinstance(last_content, str) else json.dumps(last_content)

        # Streaming SSE response (supports L5 streaming physics, L2 parity, and L6 streaming visual tests)
        if is_stream:
            if "pelican" in last_txt.lower() and "svg" in last_txt.lower():
                stream_chunks = [
                    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 420">',
                    '<circle cx="180" cy="310" r="65" fill="none" stroke="#9ad" stroke-width="6"/>',
                    '<circle cx="420" cy="310" r="65" fill="none" stroke="#9ad" stroke-width="6"/>',
                    '<line x1="180" y1="310" x2="300" y2="220" stroke="#cde" stroke-width="6"/>',
                    '<line x1="300" y1="220" x2="420" y2="310" stroke="#cde" stroke-width="6"/>',
                    '<ellipse cx="300" cy="170" rx="58" ry="38" fill="#eef"/>',
                    '<path d="M350 155 L440 175 L350 190 Z" fill="#f5b864"/></svg>',
                ]
            elif "hexagon" in last_txt.lower() and "canvas" in last_txt.lower():
                stream_chunks = [
                    "<!DOCTYPE html><html><head><style>body{margin:0;background:#101315}</style></head>",
                    "<body><canvas id='c' width='400' height='300'></canvas>",
                    "<script>const c=document.getElementById('c').getContext('2d');let a=0;",
                    "function tick(){a+=0.02;c.clearRect(0,0,400,300);c.fillStyle='#8fd';c.fillRect(200+Math.cos(a)*60,150+Math.sin(a)*60,12,12);requestAnimationFrame(tick);}tick();</script></body></html>",
                ]
            else:
                stream_chunks = [
                    w + " "
                    for w in (
                        "An optical triangular glass prism separates polychromatic white light into distinct "
                        "spectral wavelengths because refractive index varies with wavelength via Snell law "
                        "refraction at both slanted borosilicate faces producing clean angular chromatic dispersion "
                        "across visible spectrum bands from emerald through ice cyan to deep optical sapphire."
                    ).split(" ")
                ]
            in_tok_s = _count_text_tokens(last_txt, tok_table)

            async def _gen():
                yield f'event: message_start\ndata: {json.dumps({"type":"message_start","message":{"id":"msg_e2e_01","model":model,"usage":{"input_tokens":in_tok_s}}})}\n\n'
                if mode == "buffered_stream":
                    await asyncio.sleep(1.3)
                    full = "".join(stream_chunks)
                    yield f'event: content_block_delta\ndata: {json.dumps({"type":"content_block_delta","delta":{"type":"text_delta","text":full}})}\n\n'
                else:
                    for ch in stream_chunks:
                        await asyncio.sleep(0.012)
                        yield f'event: content_block_delta\ndata: {json.dumps({"type":"content_block_delta","delta":{"type":"text_delta","text":ch}})}\n\n'
                yield 'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":52}}\n\n'
                yield 'event: message_stop\ndata: {"type":"message_stop"}\n\n'

            return StreamingResponse(_gen(), media_type="text/event-stream")

        # Thinking block generation
        if body.get("thinking") and len(msgs) == 1:
            ph = hashlib.sha256((sys_txt + json.dumps(msgs[0], sort_keys=True)).encode()).hexdigest()
            sig = base64.b64encode(hashlib.sha256(f"sig:{ph}:{time.time_ns()}".encode()).digest() * 4).decode("ascii")
            valid_sigs[sig] = ph
            return {
                "id": "msg_e2e_think",
                "model": model,
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "Modular arithmetic check...", "signature": sig},
                    {"type": "text", "text": "42"},
                ],
                "usage": {"input_tokens": 64, "output_tokens": 120},
            }

        # Prompt caching probe (cache_control on system list OR first user message content list)
        has_msg_cache = (
            isinstance(msgs[0].get("content"), list)
            and any(isinstance(b, dict) and b.get("cache_control") for b in msgs[0]["content"])
        ) if msgs else False
        if (isinstance(body.get("system"), list) and body["system"]) or has_msg_cache:
            q_txt = last_txt
            if isinstance(msgs[-1].get("content"), list) and msgs[-1]["content"]:
                last_blk = msgs[-1]["content"][-1]
                if isinstance(last_blk, dict) and isinstance(last_blk.get("text"), str):
                    q_txt = last_blk["text"]
            is_second = "topic of Entry 2" in q_txt or "digit 2" in q_txt or q_txt.strip().endswith("2.")
            return {
                "id": "msg_e2e_cache",
                "model": model,
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Alpine meadows" if is_second else "Maritime lighthouses"}],
                "usage": {
                    "input_tokens": 16,
                    "cache_creation_input_tokens": 0 if is_second else 4800,
                    "cache_read_input_tokens": 4800 if is_second else 0,
                    "output_tokens": 6,
                },
            }

        # Dubias 300 integers
        if "300" in last_txt and "355" in last_txt:
            nums = " ".join(str(((i * 37 + 19) % 355) + 1) for i in range(300))
            return {"id": "msg_e2e_dub", "model": model, "stop_reason": "end_turn", "content": [{"type": "text", "text": nums}], "usage": {"input_tokens": 40, "output_tokens": 600}}

        # Tool calling round-trip
        if body.get("tools"):
            if len(msgs) == 1:
                m_sid = re.search(r'S-\d+', last_txt)
                sid = m_sid.group(0) if m_sid else "S-100"
                return {
                    "id": "msg_e2e_tool1",
                    "model": model,
                    "stop_reason": "tool_use",
                    "content": [{"type": "tool_use", "id": "toolu_e2e_1", "name": "lookup_sensor", "input": {"sensor_id": sid}}],
                    "usage": {"input_tokens": 50, "output_tokens": 20},
                }
            m_cal = re.search(r"CAL-\d+", last_txt)
            return {"id": "msg_e2e_tool2", "model": model, "stop_reason": "end_turn", "content": [{"type": "text", "text": m_cal.group(0) if m_cal else "CAL-0"}], "usage": {"input_tokens": 60, "output_tokens": 10}}

        # Structured arithmetic JSON probe
        m_math = re.search(r"product = (\d+) \* (\d+)", last_txt)
        if m_math:
            a, b = int(m_math.group(1)), int(m_math.group(2))
            return {"id": "msg_e2e_json", "model": model, "stop_reason": "end_turn", "content": [{"type": "text", "text": json.dumps({"product": a * b, "sum": a + b})}], "usage": {"input_tokens": 30, "output_tokens": 18}}

        # Pelican SVG visual test
        if "pelican" in last_txt.lower() and "svg" in last_txt.lower():
            svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 420">'
                '<circle cx="180" cy="310" r="65" fill="none" stroke="#9ad" stroke-width="6"/>'
                '<circle cx="420" cy="310" r="65" fill="none" stroke="#9ad" stroke-width="6"/>'
                '<line x1="180" y1="310" x2="300" y2="220" stroke="#cde" stroke-width="6"/>'
                '<line x1="300" y1="220" x2="420" y2="310" stroke="#cde" stroke-width="6"/>'
                '<ellipse cx="300" cy="170" rx="58" ry="38" fill="#eef"/>'
                '<path d="M350 155 L440 175 L350 190 Z" fill="#f5b864"/>'
                '</svg>'
            )
            return {"id": "msg_e2e_svg", "model": model, "stop_reason": "end_turn", "content": [{"type": "text", "text": svg}], "usage": {"input_tokens": 80, "output_tokens": 220}}

        # Hexagon ball HTML5 Canvas test
        if "hexagon" in last_txt.lower() and "canvas" in last_txt.lower():
            html = (
                "<!DOCTYPE html><html><head><style>body{margin:0;background:#101315}</style></head>"
                "<body><canvas id='c' width='400' height='300'></canvas>"
                "<script>const c=document.getElementById('c').getContext('2d');let a=0;"
                "function tick(){a+=0.02;c.clearRect(0,0,400,300);c.fillStyle='#8fd';c.fillRect(200+Math.cos(a)*60,150+Math.sin(a)*60,12,12);requestAnimationFrame(tick);}tick();</script></body></html>"
            )
            return {"id": "msg_e2e_hex", "model": model, "stop_reason": "end_turn", "content": [{"type": "text", "text": html}], "usage": {"input_tokens": 80, "output_tokens": 260}}

        return {"id": "msg_e2e_ok", "model": model, "stop_reason": "end_turn", "content": [{"type": "text", "text": "OK"}], "usage": {"input_tokens": _count_text_tokens(last_txt, tok_table), "output_tokens": 4}}

    return app


def _start_bg_server(app: FastAPI) -> tuple[str, uvicorn.Server, threading.Thread]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", server, th


@pytest.mark.asyncio
async def test_real_http_honest_vs_fake_relays_and_zero_key_persistence(tmp_path: Path) -> None:
    canary_key = "gc-test-canary-" + "9876543210" * 2
    cfg = ServerConfig(data_dir=tmp_path, allow_insecure_local_test=True)
    store = ReportStore(cfg.db_path)

    # 1. Honest Claude Relay -> VERIFIED + 0 key persistence
    url1, srv1, _ = _start_bg_server(_make_relay_app("honest_claude"))
    try:
        rep_ok = await run_check_sync(
            CheckRequest(base_url=url1, api_key=canary_key, model="claude-opus-5-5", protocol="anthropic_messages", mode="quick", visual_test=None, save_report=True),
            cfg, store,
        )
        assert rep_ok.status == "verified", f"Expected verified, got {rep_ok.status}: {rep_ok.verdict_reason_en}"
        l3_cache = next(d for L in rep_ok.layers for d in L.detectors if d.id == "l3_prompt_caching")
        assert l3_cache.status == "pass", f"Expected l3_prompt_caching pass, got {l3_cache.status}: {l3_cache.evidence}"
        assert rep_ok.target_host_display is None  # hidden by default!
        # Zero-key-persistence scan across raw SQLite file AND JSON report!
        assert canary_key not in rep_ok.model_dump_json()
        assert canary_key.encode() not in cfg.db_path.read_bytes()
    finally:
        srv1.should_exit = True

    # 2. Tamper-accepting fake relay -> SUSPECTED_SUBSTITUTION (negative control #1!)
    url2, srv2, _ = _start_bg_server(_make_relay_app("tamper_accept"))
    try:
        rep_tamp = await run_check_sync(
            CheckRequest(base_url=url2, api_key=canary_key, model="claude-opus-5-5", protocol="anthropic_messages", mode="quick", visual_test=None, save_report=True),
            cfg, store,
        )
        assert rep_tamp.status == "suspected_substitution"
    finally:
        srv2.should_exit = True

    # 3. Wrong-tokenizer substitution relay -> SUSPECTED_SUBSTITUTION (negative control #2!)
    url3, srv3, _ = _start_bg_server(_make_relay_app("wrong_tokenizer"))
    try:
        rep_tok = await run_check_sync(
            CheckRequest(base_url=url3, api_key=canary_key, model="claude-opus-5-5", protocol="anthropic_messages", mode="quick", visual_test=None, save_report=True),
            cfg, store,
        )
        assert rep_tok.status == "suspected_substitution"
    finally:
        srv3.should_exit = True

    # 4. Buffered fake streaming relay -> buffered_suspected == True (negative control #3!)
    url4, srv4, _ = _start_bg_server(_make_relay_app("buffered_stream"))
    try:
        rep_buf = await run_check_sync(
            CheckRequest(base_url=url4, api_key=canary_key, model="claude-opus-5-5", protocol="anthropic_messages", mode="quick", visual_test=None, save_report=True),
            cfg, store,
        )
        assert rep_buf.stream_metrics.buffered_suspected is True
    finally:
        srv4.should_exit = True


def test_http_sse_checks_contract_matches_frontend(tmp_path: Path) -> None:
    """Regression guard: real HTTP SSE POST /api/v1/checks yields `started`, `stage` (with percent),
    `detector`, and `report_ready` (raw CheckReport JSON payload)."""
    import xml.etree.ElementTree as ET
    from fastapi.testclient import TestClient
    from guard_check.server import create_app

    cfg = ServerConfig(data_dir=tmp_path, allow_insecure_local_test=True, rate_limit_per_min=30)
    app = create_app(cfg)
    url1, srv1, _ = _start_bg_server(_make_relay_app("honest_claude"))
    try:
        client = TestClient(app)
        with client.stream(
            "POST",
            "/api/v1/checks",
            json={
                "base_url": url1,
                "api_key": "sk-canary-sse-9999",
                "model": "claude-opus-5-5",
                "protocol": "anthropic_messages",
                "mode": "full",
                "visual_tests": ["pelican", "hexagon_ball"],
            },
        ) as resp:
            assert resp.status_code == 200
            events: list[tuple[str, dict]] = []
            cur_ev = ""
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    cur_ev = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    events.append((cur_ev, json.loads(line[5:].strip())))

        ev_names = [e[0] for e in events]
        assert "started" in ev_names
        assert "stage" in ev_names
        assert "detector" in ev_names
        assert "report_ready" in ev_names
        stage_evs = [d for n, d in events if n == "stage"]
        assert all("percent" in s and "label_ru" in s and "label_en" in s for s in stage_evs)
        final_rep = next(d for n, d in events if n == "report_ready")
        assert final_rep["status"] == "verified"
        assert len(final_rep["visual_artifacts"]) == 2
        pel = next(a for a in final_rep["visual_artifacts"] if a["test_kind"] == "pelican")
        assert pel["raw_svg_sanitized"] and ET.fromstring(pel["raw_svg_sanitized"]) is not None
    finally:
        srv1.should_exit = True
