"""Regression & negative-control tests for Round 1 verified checker fixes (Layers 1–6)."""
from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from guard_check.engine.layer1_crypto import _forge_b64_same_len, run_layer1_crypto_and_protocol
from guard_check.engine.layer2_tokenizer import (
    BILLING_PARITY_PROMPT,
    TOKENIZER_PROBES,
    run_layer2_tokenizer_and_billing,
)
from guard_check.engine.layer3_capabilities import (
    _generate_dynamic_vision_png,
    _make_diverse_cache_prefix,
    run_layer3_capabilities,
)
from guard_check.engine.layer4_fingerprint import rank_model_candidates, run_layer4_fingerprint
from guard_check.engine.layer5_streaming import run_layer5_streaming
from guard_check.engine.layer6_visual import run_layer6_visual_test
from guard_check.engine.scorer import compute_verdict
from guard_check.models.catalog import get_model_profile, load_baselines
from guard_check.protocols.client import UnifiedResponse


# ---------------------------------------------------------------------------
# Layer 1 — Cryptographic signature verification (valid + 1-byte tamper + forged)
# ---------------------------------------------------------------------------

def test_l1_claude_full_score_100_and_forged_negative_control() -> None:
    prof = get_model_profile("claude-sonnet-5-5")
    probe = UnifiedResponse(200, "anthropic_messages", 40.0, text="OK", model_echo="claude-sonnet-5-5", response_id="msg_01abc")
    valid_sig = base64.b64encode(b"A" * 96).decode("ascii")

    class _Client:
        def __init__(self, accept_forged: bool = False) -> None:
            self.accept_forged = accept_forged
            self.calls = 0

        async def call_anthropic(self, payload: dict[str, Any], **kwargs) -> UnifiedResponse:
            self.calls += 1
            msgs = payload["messages"]
            if len(msgs) == 1:
                return UnifiedResponse(
                    200, "anthropic_messages", 50.0, text="42",
                    thinking_blocks=[{"type": "thinking", "thinking": "step", "signature": valid_sig}],
                    full_content_blocks=[
                        {"type": "thinking", "thinking": "step", "signature": valid_sig},
                        {"type": "text", "text": "42"},
                    ],
                    usage={"input_tokens": 50, "output_tokens": 30},
                )
            sig = msgs[1]["content"][0]["signature"]
            if sig == valid_sig:
                return UnifiedResponse(200, "anthropic_messages", 30.0, text="even", usage={"input_tokens": 80, "output_tokens": 5})
            # Distinguish 1-byte tamper vs totally forged random signature (call #3 vs #4)
            if self.accept_forged and self.calls >= 4:
                return UnifiedResponse(200, "anthropic_messages", 30.0, text="even")
            return UnifiedResponse(400, "anthropic_messages", 20.0, error_message="Invalid signature")

    dets_ok, _, _ = asyncio.run(run_layer1_crypto_and_protocol(_Client(False), "anthropic_messages", "claude-sonnet-5-5", prof, probe, mode="full"))
    sig_ok = next(d for d in dets_ok if d.id == "l1_crypto_signature")
    assert sig_ok.status == "pass"
    assert sig_ok.score == 1.0
    assert sig_ok.evidence["forged_random_status"] == 400

    # Negative control: fake endpoint rejecting 1-byte tamper but accepting random forged base64 MUST FAIL!
    dets_bad, _, _ = asyncio.run(run_layer1_crypto_and_protocol(_Client(True), "anthropic_messages", "claude-sonnet-5-5", prof, probe, mode="full"))
    sig_bad = next(d for d in dets_bad if d.id == "l1_crypto_signature")
    assert sig_bad.status == "fail"
    assert sig_bad.score == 0.0
    st, *_ = compute_verdict(dets_bad, "claude-sonnet-5-5", "claude", [])
    assert st == "suspected_substitution"

    assert _forge_b64_same_len(valid_sig) != valid_sig


# ---------------------------------------------------------------------------
# Layer 2 — Billing parity on ~150-token prompt (jitter PASS vs +35% inflation WARN)
# ---------------------------------------------------------------------------

def test_l2_billing_parity_jitter_pass_vs_inflation_warn_and_hi_info() -> None:
    prof = get_model_profile("gemini-4-neon")
    gem_tok = load_baselines()["tokenizers"]["google_gemini"]

    class _Client:
        def __init__(self, stream_extra: int, hi_tokens: int = 12) -> None:
            self.stream_extra = stream_extra
            self.hi_tokens = hi_tokens

        async def send_simple(self, protocol, model, user_text, *, stream=False, **kwargs) -> UnifiedResponse:
            if user_text == "hi":
                return UnifiedResponse(200, protocol, 15.0, text="hi", usage={"prompt_tokens": self.hi_tokens, "completion_tokens": 2})
            if user_text == BILLING_PARITY_PROMPT:
                tok = 155 + (self.stream_extra if stream else 0)
                return UnifiedResponse(200, protocol, 15.0, text="OK", usage={"prompt_tokens": tok, "completion_tokens": 2})
            tok = 3300
            for pk, pv in TOKENIZER_PROBES.items():
                if pv in user_text:
                    tok = 3300 + round(gem_tok[pk] * 10)
                    break
            return UnifiedResponse(200, protocol, 15.0, text="OK", usage={"prompt_tokens": tok, "completion_tokens": 2})

    # +8 token jitter on ~155 tokens (~4.9%) + elevated "hi" (450 tokens) -> parity PASS + neutral INFO
    dets_ok, notices_ok, _ = asyncio.run(run_layer2_tokenizer_and_billing(_Client(stream_extra=8, hi_tokens=450), "openai_chat", "gemini-4-neon", prof, mode="quick"))
    par_ok = next(d for d in dets_ok if d.id == "l2_billing_parity")
    assert par_ok.status == "pass"
    assert par_ok.score == 1.0
    assert any(n["code"] == "elevated_base_input_tokens" for n in notices_ok)

    # Negative control: +35% streaming billing inflation (+55 tokens) -> WARN!
    dets_bad, _, _ = asyncio.run(run_layer2_tokenizer_and_billing(_Client(stream_extra=55), "openai_chat", "gemini-4-neon", prof, mode="quick"))
    par_bad = next(d for d in dets_bad if d.id == "l2_billing_parity")
    assert par_bad.status == "warn"
    assert par_bad.score == 0.4


# ---------------------------------------------------------------------------
# Layer 3 — Catalog vision flags, 480x180 TrueType PNG, 400 unsupported_media WARN, caching
# ---------------------------------------------------------------------------

def test_l3_catalog_vision_and_dynamic_png_and_media_warn_and_cache() -> None:
    assert get_model_profile("glm-5.3").supports_vision is False
    for vis_id in ("glm-5.3-flash", "glm-5.4", "grok-4.6", "grok-4.7", "grok-4.7-build-fast"):
        assert get_model_profile(vis_id).supports_vision is True

    b64_png, code, color, shape = _generate_dynamic_vision_png()
    assert code.startswith("VRF-")
    assert color in ("red", "blue", "green")
    assert shape in ("circle", "square", "triangle")
    img = Image.open(io.BytesIO(base64.b64decode(b64_png)))
    assert img.size == (480, 180)

    prefix0 = _make_diverse_cache_prefix("abc123", 26500, variant=0)
    assert len(prefix0) >= 26500
    assert len(prefix0.split()) >= 3200
    assert "Calibration Run Nonce" not in prefix0
    assert "kilns" not in prefix0

    # Test L3 with: (a) large vendor wrapper cache delta (+8192 on 18000 input -> PASS),
    # (b) HTTP 400 unsupported_media on vision -> honest WARN (0.35), NOT pass/info!
    class _GrokNoVisionClient:
        def __init__(self) -> None:
            self.cache_n = 0

        async def send_simple(self, protocol, model, user_text, *, system=None, **kwargs) -> UnifiedResponse:
            if system and len(system) > 10000:
                self.cache_n += 1
                cr = 0 if self.cache_n == 1 else 8192
                return UnifiedResponse(
                    200, protocol, 40.0, text=str(self.cache_n),
                    usage={"prompt_tokens": 18200, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": cr}},
                )
            return UnifiedResponse(200, protocol, 20.0, text='{"product": 1, "sum": 1}', usage={"prompt_tokens": 30, "completion_tokens": 10})

        async def call_openai_chat(self, payload: dict[str, Any], **kwargs) -> UnifiedResponse:
            msgs = payload.get("messages") or []
            if any(isinstance(m.get("content"), list) for m in msgs):
                return UnifiedResponse(400, "openai_chat", 15.0, error_message="Передача изображений здесь недоступна. [unsupported_media · req_123]")
            return UnifiedResponse(200, "openai_chat", 20.0, text="OK", usage={"prompt_tokens": 20, "completion_tokens": 5})

    prof_grok = get_model_profile("grok-4.7")
    dets_g, _ = asyncio.run(run_layer3_capabilities(_GrokNoVisionClient(), "openai_chat", "grok-4.7", prof_grok, mode="full"))
    cache_d = next(d for d in dets_g if d.id == "l3_prompt_caching")
    assert cache_d.status == "pass"
    assert cache_d.score == 1.0
    vis_d = next(d for d in dets_g if d.id == "l3_vision_dynamic")
    assert vis_d.status == "warn"
    assert vis_d.score == 0.35
    assert vis_d.evidence.get("media_unsupported") is True

    # Safety refusal on Call 1 triggers alternate corpus fallback and succeeds
    class _SafetyFallbackClient:
        def __init__(self) -> None:
            self.calls = 0

        async def call_anthropic(self, payload: dict[str, Any], **kwargs) -> UnifiedResponse:
            self.calls += 1
            if self.calls == 1:
                return UnifiedResponse(400, "anthropic_messages", 20.0, error_message="Запрос отклонён (cyber_refusal)")
            cr = 0 if self.calls == 2 else 4500
            return UnifiedResponse(
                200, "anthropic_messages", 30.0, text="1",
                usage={"input_tokens": 20, "cache_creation_input_tokens": 4500 if cr == 0 else 0, "cache_read_input_tokens": cr, "output_tokens": 2},
            )

    prof_fable = get_model_profile("claude-fable-5")
    dets_f, _ = asyncio.run(run_layer3_capabilities(_SafetyFallbackClient(), "anthropic_messages", "claude-fable-5", prof_fable, mode="quick"))
    c_f = next(d for d in dets_f if d.id == "l3_prompt_caching")
    assert c_f.status == "pass"
    assert c_f.score == 1.0


# ---------------------------------------------------------------------------
# Layer 4 — Bayesian Relaycheck smoothing + tier substitution negative controls
# ---------------------------------------------------------------------------

def test_l4_bayesian_rc_smoothing_and_tier_substitution_guards() -> None:
    models = load_baselines()["models"]
    ref_grok = models["grok-4.7"]
    # Single-sample Relaycheck mismatch (0/1 vs 1/1) must NOT swing score by > 0.035!
    r_hit = rank_model_candidates(ref_grok["dubias"], {"euro_city": ref_grok["relaycheck"].get("euro_city", "Paris")}, models, matched_tokenizer_family="xai_grok")
    r_miss = rank_model_candidates(ref_grok["dubias"], {"euro_city": "ZZZZZZ"}, models, matched_tokenizer_family="xai_grok")
    s_hit = next(c.similarity for c in r_hit if c.model == "grok-4.7")
    s_miss = next(c.similarity for c in r_miss if c.model == "grok-4.7")
    assert abs(s_hit - s_miss) < 0.035

    # Negative control: real same-tokenizer in-family tier substitution pairs must still have clear gap >= 0.14!
    sub_pairs = [
        ("claude-opus-5-5", "claude-haiku-5-5", "anthropic_v5"),
        ("claude-opus-5-5", "claude-fable-5-2", "anthropic_v5"),
        ("gemini-4-neon", "gemini-4-hydrogen", "google_gemini"),
        ("gpt-6.3-astra", "gpt-6-luna", "openai_o200k"),
    ]
    for claimed, served, tok in sub_pairs:
        ranked = rank_model_candidates(models[served]["dubias"], models[served].get("relaycheck") or {}, models, matched_tokenizer_family=tok)
        top1 = ranked[0]
        claimed_c = next(c for c in ranked if c.model == claimed)
        assert top1.model == served
        assert (top1.similarity - claimed_c.similarity) >= 0.14, f"{claimed}<-{served} gap too small"


def test_l4_zero_hellinger_and_whitespace_rc_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions P1-1 & P1-2:
    1) top1.hellinger_distance == 0.0 must NEVER coerce to 1.0 via `or 1.0` and bypass `h_gap < 0.045`.
    2) Whitespace-only Relaycheck reply (`'   \\n  '`) must trigger retry cleanly without `IndexError`.
    """
    from guard_check.engine import layer4_fingerprint as l4_mod
    from guard_check.models.schemas import CandidateMatch

    models = load_baselines()["models"]
    ref_sonnet = models["claude-sonnet-5-5"]
    sp = ref_sonnet["dubias"]["dist_sparse"]
    nums = []
    for k, p in sp.items():
        nums.extend([k] * max(1, round(p * 300)))
    nums_str = " ".join(nums[:300])

    rc_attempts: dict[str, int] = {}

    class _WhitespaceRetryClient:
        async def send_simple(self, protocol, model, user_text, **kwargs) -> UnifiedResponse:
            if "300" in user_text:
                return UnifiedResponse(200, protocol, 10.0, text=nums_str)
            key = user_text[:20]
            rc_attempts[key] = rc_attempts.get(key, 0) + 1
            if rc_attempts[key] == 1:
                # Whitespace-only reply on first try (must NOT crash with IndexError!)
                return UnifiedResponse(200, protocol, 10.0, text="   \n  \t ")
            return UnifiedResponse(200, protocol, 10.0, text="42")

    # Part A: whitespace-only Relaycheck triggers clean retry without IndexError
    prof_sonnet = get_model_profile("claude-sonnet-5-5")
    d4_ws, cands_ws, _ = asyncio.run(
        run_layer4_fingerprint(
            _WhitespaceRetryClient(), "anthropic_messages", "claude-sonnet-5-5",
            prof_sonnet, mode="quick", matched_tokenizer_family="anthropic_v5",
        )
    )
    assert all(cnt == 2 for cnt in rc_attempts.values())
    assert cands_ws[0].model == "claude-sonnet-5-5"
    assert next(d for d in d4_ws if d.id == "l4_dubias_fingerprint").status == "pass"

    # Part B: exact P1-1 negative control — top1 has hellinger_distance == 0.0,
    # claimed is rank #3 with gap=0.06 (< 0.085) and h_gap=0.06 (>= 0.045).
    # Under buggy `or 1.0`, `0.06 - 1.0 = -0.94 < 0.045` falsely passed; fixed code MUST warn!
    synthetic_ranking = [
        CandidateMatch(model="claude-sonnet-5-5", family="claude", similarity=0.91, hellinger_distance=0.0, tokenizer_match=True),
        CandidateMatch(model="claude-opus-4-8", family="claude", similarity=0.88, hellinger_distance=0.04, tokenizer_match=True),
        CandidateMatch(model="claude-opus-5-5", family="claude", similarity=0.85, hellinger_distance=0.06, tokenizer_match=True),
        CandidateMatch(model="claude-haiku-5-5", family="claude", similarity=0.72, hellinger_distance=0.21, tokenizer_match=True),
    ]
    monkeypatch.setattr(l4_mod, "rank_model_candidates", lambda *a, **kw: synthetic_ranking)
    prof_opus = get_model_profile("claude-opus-5-5")
    d4_zero, _, _ = asyncio.run(
        run_layer4_fingerprint(
            _WhitespaceRetryClient(), "anthropic_messages", "claude-opus-5-5",
            prof_opus, mode="quick", matched_tokenizer_family="anthropic_v5",
        )
    )
    dub_zero = next(d for d in d4_zero if d.id == "l4_dubias_fingerprint")
    assert dub_zero.status == "warn"


def test_l3_media_unsupported_narrow_russian_and_l5_empty_text_warn() -> None:
    """Regressions P2-2 & P2-3:
    1) Generic Russian 400 mentioning 'изображение' for policy/size must NOT classify as media_unsupported.
    2) Reasoning-only SSE stream with empty visible text must return WARN (not false PASS).
    """
    from guard_check.engine.layer3_capabilities import _is_media_unsupported_400

    assert _is_media_unsupported_400(400, "Передача изображений здесь недоступна. [unsupported_media]") is True
    assert _is_media_unsupported_400(400, "Изображение превышает максимальный размер 10 МБ.") is False

    prof = get_model_profile("k3.1-pro")

    class _ThinkingOnlyClient:
        async def send_simple(self, protocol, model, user_text, **kwargs) -> UnifiedResponse:
            r_ts = [200.0 + i * 40.0 for i in range(40)]
            return UnifiedResponse(
                200, protocol, 1800.0, ttft_ms=200.0, text="",
                usage={"prompt_tokens": 50, "completion_tokens": 0, "thoughts_tokens": 200},
                chunk_timestamps_ms=r_ts,
                reasoning_chunk_timestamps_ms=r_ts,
                all_chunk_timestamps_ms=r_ts,
            )

    dets, _, _ = asyncio.run(run_layer5_streaming(_ThinkingOnlyClient(), "openai_chat", "k3.1-pro", prof))
    assert dets[0].status == "warn"
    assert dets[0].evidence["text_chunks_count"] == 0


# ---------------------------------------------------------------------------
# Layer 5 — Reasoning SSE timeline PASS vs fake buffered SSE WARN
# ---------------------------------------------------------------------------

def test_l5_live_reasoning_stream_passes_while_buffered_dump_warns() -> None:
    prof = get_model_profile("k3.1-pro")
    long_text = "Prism refraction disperses white light across wavelengths. " * 12

    class _LiveReasonClient:
        async def send_simple(self, protocol, model, user_text, **kwargs) -> UnifiedResponse:
            r_ts = [350.0 + i * 38.0 for i in range(240)]
            t_ts = [9500.0 + i * 3.0 for i in range(10)]
            return UnifiedResponse(
                200, protocol, 9540.0, ttft_ms=350.0, text=long_text,
                usage={"prompt_tokens": 80, "completion_tokens": 520},
                chunk_timestamps_ms=t_ts,
                reasoning_chunk_timestamps_ms=r_ts,
                all_chunk_timestamps_ms=r_ts + t_ts,
            )

    dets_ok, metrics_ok, _ = asyncio.run(run_layer5_streaming(_LiveReasonClient(), "openai_chat", "k3.1-pro", prof))
    assert dets_ok[0].status == "pass"
    assert metrics_ok.buffered_suspected is False
    assert metrics_ok.tokens_per_sec is not None and metrics_ok.tokens_per_sec < 200.0

    # Negative control: 0 reasoning chunks, 2.5s silence, then 10 text chunks dumped in 28ms -> WARN!
    class _BufferedClient:
        async def send_simple(self, protocol, model, user_text, **kwargs) -> UnifiedResponse:
            t_ts = [2500.0 + i * 3.0 for i in range(10)]
            return UnifiedResponse(
                200, protocol, 2530.0, ttft_ms=2500.0, text=long_text,
                usage={"prompt_tokens": 80, "completion_tokens": 120},
                chunk_timestamps_ms=t_ts,
                reasoning_chunk_timestamps_ms=[],
                all_chunk_timestamps_ms=t_ts,
            )

    dets_bad, metrics_bad, _ = asyncio.run(run_layer5_streaming(_BufferedClient(), "openai_chat", "k3.1-pro", prof))
    assert dets_bad[0].status == "warn"
    assert metrics_bad.buffered_suspected is True


# ---------------------------------------------------------------------------
# Layer 6 — Streaming enabled, GLM thinking disabled, reasoning max_tokens, truncated WARN
# ---------------------------------------------------------------------------

def test_l6_streaming_glm_thinking_disabled_and_truncated_warn() -> None:
    seen: list[dict[str, Any]] = []

    class _CaptureClient:
        def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
            self.text = text
            self.stop_reason = stop_reason

        async def send_simple(self, protocol, model, user_text, **kwargs) -> UnifiedResponse:
            seen.append({"model": model, **kwargs})
            return UnifiedResponse(
                200, protocol, 500.0, text=self.text, stop_reason=self.stop_reason,
                usage={"prompt_tokens": 100, "completion_tokens": 200},
            )

    # GLM passes thinking: disabled + stream=True
    prof_glm = get_model_profile("glm-5.4")
    svg_ok = '<svg viewBox="0 0 600 420"><circle cx="100" cy="100" r="30"/><circle cx="200" cy="100" r="30"/><line x1="1" y1="1" x2="2" y2="2"/><rect x="1" y="1" width="10" height="10"/><path d="M0 0 L10 10"/></svg>'
    det_glm, _, _, _ = asyncio.run(run_layer6_visual_test(_CaptureClient(svg_ok), "openai_chat", "glm-5.4", prof_glm, "pelican", "0123456789abcdef"))
    assert det_glm.status == "pass"
    assert seen[-1]["stream"] is True
    assert seen[-1]["extra"] == {"thinking": {"type": "disabled"}}

    # Reasoning model gets max_tokens=12288 on sandbox_html; truncated HTML (missing rAF) returns WARN + audit diagnostics
    prof_claude = get_model_profile("claude-sonnet-5-5")
    det_trunc, _, _, _ = asyncio.run(run_layer6_visual_test(_CaptureClient("<!DOCTYPE html><html><body><canvas id='c'></canvas>", stop_reason="max_tokens"), "anthropic_messages", "claude-sonnet-5-5", prof_claude, "hexagon_ball", "0123456789abcdef"))
    assert seen[-1]["stream"] is True
    assert seen[-1]["max_tokens"] == 12288
    assert det_trunc.status == "warn"
    assert det_trunc.evidence["stop_reason"] == "max_tokens"


# ---------------------------------------------------------------------------
# Client HTTP streaming & retry paths (429 retry, stream_options fallback, Gemini incremental usage)
# ---------------------------------------------------------------------------

def test_client_retry_stream_options_fallback_and_gemini_incremental_usage() -> None:
    import json
    import httpx
    from guard_check.engine.layer1_crypto import _mutate_b64_1byte, _mutate_str_1char
    from guard_check.protocols.client import UniversalAPIClient

    # P2-2: 1-char and empty mutation safety (0 IndexError)
    assert _mutate_b64_1byte("x") != "x"
    assert _mutate_b64_1byte("") == "A"
    assert _mutate_str_1char("x") != "x"
    assert _mutate_str_1char("") == "A"

    calls = {"retry": 0, "chat_stream": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8"))
        if path.endswith("/chat/completions") and not body.get("stream"):
            calls["retry"] += 1
            if calls["retry"] == 1:
                return httpx.Response(429, headers={"retry-after": "0.1"}, json={"error": {"message": "rate limited"}})
            return httpx.Response(200, json={
                "id": "chatcmpl-retry-ok",
                "model": body["model"],
                "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 2},
            })
        if path.endswith("/chat/completions") and body.get("stream"):
            calls["chat_stream"] += 1
            if "stream_options" in body:
                return httpx.Response(400, json={"error": {"message": "stream_options unsupported"}})
            sse = (
                'data: {"id":"chatcmpl-s1","model":"glm-5.4","choices":[{"delta":{"content":"hello "}}]}\n\n'
                'data: {"id":"chatcmpl-s1","model":"glm-5.4","choices":[{"delta":{"content":"world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":4}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))
        if ":streamGenerateContent" in path:
            sse = (
                'data: {"modelVersion":"gemini-4-neon","candidates":[{"content":{"parts":[{"text":"thinking...","thought":true}]}}],"usageMetadata":{"promptTokenCount":55,"thoughtsTokenCount":140}}\n\n'
                'data: {"modelVersion":"gemini-4-neon","candidates":[{"content":{"parts":[{"text":"Final answer"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":55,"candidatesTokenCount":18}}\n\n'
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))
        return httpx.Response(404, json={"error": "not found"})

    async def _run() -> None:
        client = UniversalAPIClient("http://127.0.0.1:9999", "test-key", allow_insecure_local_test=True)
        await client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        try:
            r_retry = await client.send_simple_with_retry("openai_chat", "glm-5.4", "hi")
            assert r_retry.status_code == 200 and calls["retry"] == 2

            r_chat = await client.call_openai_chat({"model": "glm-5.4", "messages": [{"role": "user", "content": "hi"}]}, stream=True)
            assert r_chat.status_code == 200 and calls["chat_stream"] == 2
            assert r_chat.text == "hello world"
            assert r_chat.stop_reason == "stop"

            r_gem = await client.call_gemini_native("gemini-4-neon", {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}, stream=True)
            assert r_gem.status_code == 200
            assert r_gem.text == "Final answer"
            assert r_gem.reasoning_content == "thinking..."
            assert r_gem.stop_reason == "STOP"
            assert len(r_gem.reasoning_chunk_timestamps_ms) == 1
            assert len(r_gem.all_chunk_timestamps_ms) == 2
            assert r_gem.usage == {"prompt_tokens": 55, "completion_tokens": 18, "thoughts_tokens": 140}
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_mit_catalog_contains_only_public_families() -> None:
    from guard_check.models.catalog import PROFILES_BY_ID

    allowed_families = {"claude", "openai", "gemini", "grok", "glm", "kimi", "muse"}
    assert len(PROFILES_BY_ID) == 36
    for mid, prof in PROFILES_BY_ID.items():
        assert prof.family in allowed_families, f"Unexpected family {prof.family} for {mid}"


def test_r2_gemini_baseline_outlier_trim_detect_protocol_retry_and_twin_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from guard_check.engine import layer4_fingerprint as l4_mod
    from guard_check.engine.layer2_tokenizer import match_tokenizer_vector
    from guard_check.models.schemas import CandidateMatch
    from guard_check.protocols.client import UniversalAPIClient

    # 1. Fixed google_gemini baseline + 1-outlier spike trim (56/56 cross-tokenizer catch preserved!)
    bl_toks = load_baselines()["tokenizers"]
    assert bl_toks["google_gemini"]["ru_cyrillic"] == 22.8
    noisy_gem = dict(bl_toks["google_gemini"])
    noisy_gem["contractions"] = 94.9  # +70.6 single-request wrapper spike
    ranked_gem = match_tokenizer_vector(noisy_gem, bl_toks)
    assert ranked_gem[0]["tokenizer"] == "google_gemini"
    assert ranked_gem[0]["mean_rel_err"] < 0.01
    # Verify close pair openai_o200k vs meta_muse is NOT trimmed away!
    ranked_o200k = match_tokenizer_vector(bl_toks["openai_o200k"], bl_toks)
    muse_row = next(r for r in ranked_o200k if r["tokenizer"] == "meta_muse")
    assert ranked_o200k[0]["tokenizer"] == "openai_o200k"
    assert muse_row["mean_l1"] >= 0.9

    # 2. detect_protocol retries transient 429 on anthropic_messages instead of falling back to openai_chat
    seen_paths: list[str] = []

    def _proto_handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path.endswith("/messages") and len(seen_paths) == 1:
            return httpx.Response(429, headers={"retry-after": "0.1"}, json={"error": {"message": "busy"}})
        return httpx.Response(200, json={
            "id": "msg_ok", "model": "claude-fable-5", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "OK"}], "usage": {"input_tokens": 10, "output_tokens": 2},
        })

    async def _check_proto() -> str:
        c = UniversalAPIClient("http://127.0.0.1:9999", "test-key", allow_insecure_local_test=True)
        await c.aclose()
        c._client = httpx.AsyncClient(transport=httpx.MockTransport(_proto_handler))
        try:
            proto, resp = await c.detect_protocol("claude-fable-5", "auto")
            assert resp.status_code == 200
            # Empty-string ReadTimeout formats cleanly with class name
            assert c._fmt_exc(httpx.ReadTimeout("")) == "ReadTimeout"
            return proto
        finally:
            await c.aclose()

    assert asyncio.run(_check_proto()) == "anthropic_messages"
    assert seen_paths == ["/v1/messages", "/v1/messages"]

    # 3. L4 identical-checkpoint twin clause passes rank #4 with h_gap=0.0105 & gap=0.0321
    twin_ranking = [
        CandidateMatch(model="k3", family="kimi", similarity=0.8192, hellinger_distance=0.1740, tokenizer_match=True),
        CandidateMatch(model="k3.1-pro-highspeed", family="kimi", similarity=0.8037, hellinger_distance=0.1786, tokenizer_match=True),
        CandidateMatch(model="k3.1-pro", family="kimi", similarity=0.8017, hellinger_distance=0.1809, tokenizer_match=True),
        CandidateMatch(model="k3-256k", family="kimi", similarity=0.7871, hellinger_distance=0.1845, tokenizer_match=True),
        CandidateMatch(model="kimi-for-coding", family="kimi", similarity=0.7799, hellinger_distance=0.1924, tokenizer_match=True),
    ]
    monkeypatch.setattr(l4_mod, "rank_model_candidates", lambda *a, **kw: twin_ranking)

    class _DummyNumClient:
        async def send_simple(self, protocol, model, user_text, **kwargs) -> UnifiedResponse:
            if "300" in user_text:
                return UnifiedResponse(200, protocol, 10.0, text=" ".join(str((i % 355) + 1) for i in range(300)))
            return UnifiedResponse(200, protocol, 10.0, text="47")

    # 3. L4 identical-checkpoint twin clause passes rank #4 ONLY in full mode (count >= 600),
    #    and stays strict (warn) in quick mode (count = 300) to avoid tier-substitution false positives!
    d4_twin_quick, _, _ = asyncio.run(
        run_layer4_fingerprint(_DummyNumClient(), "openai_chat", "k3-256k", get_model_profile("k3-256k"), mode="quick", matched_tokenizer_family="moonshot_kimi")
    )
    assert next(d for d in d4_twin_quick if d.id == "l4_dubias_fingerprint").status == "warn"

    d4_twin_full, _, _ = asyncio.run(
        run_layer4_fingerprint(_DummyNumClient(), "openai_chat", "k3-256k", get_model_profile("k3-256k"), mode="full", matched_tokenizer_family="moonshot_kimi")
    )
    assert next(d for d in d4_twin_full if d.id == "l4_dubias_fingerprint").status == "pass"


def test_t13_protocol_fallback_safety_429_notices_and_disjoint_cache_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify T13 plain-language notices, disjoint L3 fallback corpus (P1-4), and clean SSE error handling (P0-2)."""
    import httpx
    from fastapi.testclient import TestClient
    from guard_check.config import ServerConfig
    from guard_check.engine.layer3_capabilities import (
        _CACHE_PARAGRAPHS_FALLBACK,
        _CACHE_PARAGRAPHS_PRIMARY,
        _make_diverse_cache_prefix,
        run_layer3_capabilities,
    )
    from guard_check.protocols.client import UniversalAPIClient
    from guard_check.server import create_app

    # 1. Disjoint cache corpora (variant=0 vs variant=1 share ZERO paragraphs)
    assert set(_CACHE_PARAGRAPHS_PRIMARY).isdisjoint(set(_CACHE_PARAGRAPHS_FALLBACK))
    p0 = _make_diverse_cache_prefix("deadbeef1234", 26500, variant=0)
    p1 = _make_diverse_cache_prefix("deadbeef1234", 25500, variant=1)
    assert len(p0) >= 26500 and len(p1) >= 25500
    assert not any(para in p1 for para in _CACHE_PARAGRAPHS_PRIMARY)
    assert not any(para in p0 for para in _CACHE_PARAGRAPHS_FALLBACK)

    # 2. Protocol fallback metadata populated when native protocol fails and fallback succeeds
    def _fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            return httpx.Response(429, headers={"retry-after": "0.05"}, json={"error": {"message": "rate limited"}})
        return httpx.Response(200, json={
            "id": "chatcmpl_fb", "model": "claude-fable-5",
            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        })

    async def _run_fb() -> tuple[str, dict | None]:
        c = UniversalAPIClient("http://127.0.0.1:9999", "test-key", allow_insecure_local_test=True)
        await c.aclose()
        c._client = httpx.AsyncClient(transport=httpx.MockTransport(_fallback_handler))
        try:
            proto, resp = await c.detect_protocol("claude-fable-5", "auto")
            assert resp.status_code == 200
            return proto, c.protocol_fallback_info
        finally:
            await c.aclose()

    fb_proto, fb_info = asyncio.run(_run_fb())
    assert fb_proto == "openai_chat"
    assert fb_info is not None
    assert fb_info["native_protocol"] == "anthropic_messages"
    assert fb_info["native_status"] == 429
    assert fb_info["used_protocol"] == "openai_chat"

    # 3. L3 caching flags safety_refusal / rate_limited cleanly in evidence and summary
    class _SafetyRefusalClient:
        async def call_anthropic(self, payload, stream=False) -> UnifiedResponse:
            return UnifiedResponse(400, "anthropic_messages", 10.0, error_message="cyber_refusal: blocked by usage policy")

        async def send_simple(self, protocol, model, user_text, **kwargs) -> UnifiedResponse:
            return UnifiedResponse(200, protocol, 10.0, text="ok")

    d3_safe, _ = asyncio.run(
        run_layer3_capabilities(_SafetyRefusalClient(), "anthropic_messages", "claude-opus-5", get_model_profile("claude-opus-5"), mode="quick")
    )
    c_det = next(d for d in d3_safe if d.id == "l3_prompt_caching")
    assert c_det.evidence.get("safety_refusal") is True
    assert "не признак подмены" in c_det.summary_ru

    # 4. SSE server catches unhandled run_check_stream exceptions cleanly -> emits event: error, 0 unretrieved tasks
    import guard_check.server as srv_mod

    async def _boom_stream(*args, **kwargs):
        yield {"event": "started", "data": {"report_id": "0123456789ab"}}
        raise RuntimeError("boom-db-failure")

    monkeypatch.setattr(srv_mod, "run_check_stream", _boom_stream)
    cfg = ServerConfig(data_dir=tmp_path, allow_insecure_local_test=True, rate_limit_per_min=30)
    app = create_app(cfg)
    tc = TestClient(app)
    with tc.stream(
        "POST",
        "/api/v1/checks",
        json={"base_url": "http://127.0.0.1:9999", "api_key": "sk-test-err", "model": "claude-opus-5-5"},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: started" in body
    assert "event: error" in body
    assert "internal_error" in body
    assert "RuntimeError" in body


def test_sse_asgi_disconnect_during_wait_and_during_send_cleans_up_without_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-1 & P1-2 regression guard on real Starlette ASGI:
    1) Disconnect during q.get() wait MUST let async cleanup (client.aclose) finish cleanly (no double-cancel).
    2) Disconnect during await send(...) MUST immediately cancel producer (no background LLM calls) and
       release check_semaphore without waiting for GC so the very next request with max_concurrent_checks=1 succeeds.
    """
    import json
    import guard_check.server as srv_mod
    from guard_check.config import ServerConfig
    from guard_check.server import create_app

    cfg = ServerConfig(
        data_dir=tmp_path,
        allow_insecure_local_test=True,
        max_concurrent_checks=1,
        rate_limit_per_min=30,
    )
    app = create_app(cfg)

    async def _run_asgi_disconnect_case(disconnect_stage: str) -> tuple[list[str], list[int]]:
        cleanup_trace: list[str] = []
        steps_ran: list[int] = []
        ready_to_disconnect = asyncio.Event()
        disconnect_now = asyncio.Event()

        async def _fake_stream(*args, **kwargs):
            try:
                for step in range(5):
                    steps_ran.append(step)
                    yield {"event": "stage", "data": {"step": step}}
                    if disconnect_stage == "wait" and step == 0:
                        ready_to_disconnect.set()
                        await asyncio.sleep(10.0)
                    else:
                        await asyncio.sleep(0.08)
            finally:
                cleanup_trace.append("aclose_start")
                try:
                    await asyncio.sleep(0.05)
                    cleanup_trace.append("aclose_done")
                except BaseException as exc:
                    cleanup_trace.append(f"aclose_aborted:{type(exc).__name__}")
                    raise

        monkeypatch.setattr(srv_mod, "run_check_stream", _fake_stream)

        body_bytes = json.dumps({
            "base_url": "http://127.0.0.1:9999",
            "api_key": "sk-test-dc",
            "model": "claude-opus-5-5",
        }).encode("utf-8")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/checks",
            "raw_path": b"/api/v1/checks",
            "query_string": b"",
            "headers": [
                (b"host", b"127.0.0.1"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }

        sent_body = False
        body_chunks = 0

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_now.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            nonlocal body_chunks
            if msg["type"] == "http.response.body" and msg.get("body"):
                body_chunks += 1
                if disconnect_stage == "send" and body_chunks == 1:
                    disconnect_now.set()
                    await asyncio.sleep(10.0)
                elif disconnect_stage == "wait" and body_chunks == 1:
                    async def _trigger():
                        await ready_to_disconnect.wait()
                        await asyncio.sleep(0.05)
                        disconnect_now.set()
                    asyncio.create_task(_trigger())

        await asyncio.wait_for(app(scope, receive, send), timeout=5.0)
        # Wait briefly WITHOUT gc.collect() to prove producer actually stopped!
        steps_after_dc = list(steps_ran)
        await asyncio.sleep(0.25)
        assert steps_ran == steps_after_dc, f"Producer leaked background steps after disconnect: {steps_ran}"

        # Immediately verify semaphore (max_concurrent_checks=1) is NOT deadlocked!
        async def _quick_stream(*args, **kwargs):
            yield {"event": "started", "data": {"ok": True}}

        monkeypatch.setattr(srv_mod, "run_check_stream", _quick_stream)
        sent2 = False
        out2: list[bytes] = []

        async def receive2():
            nonlocal sent2
            if not sent2:
                sent2 = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await asyncio.sleep(5.0)
            return {"type": "http.disconnect"}

        async def send2(msg):
            if msg["type"] == "http.response.body" and msg.get("body"):
                out2.append(msg["body"])

        await asyncio.wait_for(app(scope, receive2, send2), timeout=3.0)
        assert b"event: started" in b"".join(out2)
        return cleanup_trace, steps_ran

    trace_wait, _ = asyncio.run(_run_asgi_disconnect_case("wait"))
    assert trace_wait == ["aclose_start", "aclose_done"], f"P1-1 failed: {trace_wait}"

    trace_send, steps_send = asyncio.run(_run_asgi_disconnect_case("send"))
    assert trace_send == ["aclose_start", "aclose_done"], f"P1-2 cleanup failed: {trace_send}"
    assert len(steps_send) <= 2, f"P1-2 producer kept running: {steps_send}"
