"""Negative-control tests for verdict engine."""
from __future__ import annotations

from guard_check.engine.scorer import compute_verdict
from guard_check.models.schemas import CandidateMatch, DetectorResult


def _det(did: str, layer: int, status: str, weight: float, score: float | None) -> DetectorResult:
    return DetectorResult(
        id=did, layer=layer, name_ru=did, name_en=did,
        status=status, weight=weight, score=score, summary_ru=did, summary_en=did,
    )


def test_tampered_crypto_always_fails_verdict() -> None:
    dets = [
        _det("l1_crypto_signature", 1, "fail", 3.0, 0.0),
        _det("l2_tokenizer_matrix", 2, "pass", 2.4, 1.0),
        _det("l4_dubias_fingerprint", 4, "pass", 1.8, 0.95),
        _det("l5_sse_physics", 5, "pass", 1.0, 1.0),
    ]
    st, conf, *_ = compute_verdict(dets, "claude-opus-5-5", "claude", [])
    assert st == "suspected_substitution"
    assert conf >= 90.0


def test_wrong_vendor_tokenizer_always_fails_verdict() -> None:
    dets = [
        _det("l1_protocol_trace", 1, "pass", 0.7, 1.0),
        _det("l2_tokenizer_matrix", 2, "fail", 3.0, 0.0),
        _det("l5_sse_physics", 5, "pass", 1.0, 1.0),
    ]
    st, *_ = compute_verdict(dets, "claude-opus-5-5", "claude", [])
    assert st == "suspected_substitution"


def test_proxy_info_notices_never_cause_false_red() -> None:
    dets = [
        _det("l1_protocol_trace", 1, "pass", 0.7, 1.0),
        _det("l1_crypto_signature", 1, "info", 0.0, None),
        _det("l2_tokenizer_matrix", 2, "pass", 2.4, 0.98),
        _det("l3_prompt_caching", 3, "info", 0.0, None),
        _det("l4_dubias_fingerprint", 4, "pass", 1.8, 0.85),
        _det("l5_sse_physics", 5, "pass", 1.0, 1.0),
    ]
    st, conf, score, *_ = compute_verdict(dets, "claude-sonnet-5-5", "claude", [
        CandidateMatch(model="claude-sonnet-5-5", family="claude", similarity=0.88),
    ])
    assert st == "verified"
    assert score is not None and score >= 90.0


def test_insufficient_data_returns_incomplete_never_guesses() -> None:
    dets = [
        _det("l1_crypto_signature", 1, "info", 0.0, None),
        _det("l2_tokenizer_matrix", 2, "warn", 1.0, None),
    ]
    st, *_ = compute_verdict(dets, "unknown-model-x", "unknown", [])
    assert st == "incomplete"


def test_noisy_heuristic_tokenizer_vector_warns_instead_of_false_fail() -> None:
    """Negative control: an estimated ascii/4 + non_ascii fallback counter (40%+ err to every
    real tokenizer) must produce `warn`, NEVER a false `fail` / `suspected_substitution`,
    while a genuinely matching foreign tokenizer (<=16% err) still triggers hard `fail`.
    """
    import asyncio
    from guard_check.engine.layer2_tokenizer import TOKENIZER_PROBES, run_layer2_tokenizer_and_billing
    from guard_check.models.catalog import get_model_profile, load_baselines
    from guard_check.protocols.client import UnifiedResponse

    class _FakeClient:
        def __init__(self, mode: str) -> None:
            self._mode = mode

        async def send_simple(self, protocol, model, user_text, **kwargs):
            if user_text == "hi":
                return UnifiedResponse(200, protocol, 10.0, text="hi", usage={"prompt_tokens": 12, "completion_tokens": 2})
            if self._mode == "heuristic":
                # Simulate ascii/4 + non_ascii heuristic counter (reproduces k3.1-pro fallback)
                asc = sum(1 for ch in user_text if ord(ch) < 128)
                non_asc = len(user_text) - asc
                tok = round(asc / 4.0 + non_asc)
            else:
                # Simulate genuine openai_o200k tokenizer served under a kimi model name!
                o200k = load_baselines()["tokenizers"]["openai_o200k"]
                tok = 3300
                for pk, ptxt in TOKENIZER_PROBES.items():
                    if ptxt in user_text:
                        tok = 3300 + round(o200k[pk] * 10)
                        break
            return UnifiedResponse(200, protocol, 10.0, text="OK", usage={"prompt_tokens": tok, "completion_tokens": 2})

    prof = get_model_profile("k3.1-pro")
    dets_h, _, _ = asyncio.run(run_layer2_tokenizer_and_billing(_FakeClient("heuristic"), "openai_chat", "k3.1-pro", prof, mode="quick"))
    tok_h = next(d for d in dets_h if d.id == "l2_tokenizer_matrix")
    assert tok_h.status == "warn"
    assert tok_h.evidence["best_match"]["mean_rel_err"] > 0.16
    st_h, _, _, det_fam_h, *_ = compute_verdict(
        dets_h + [_det("l1_protocol_trace", 1, "pass", 0.7, 1.0), _det("l4_dubias_fingerprint", 4, "pass", 1.8, 0.85)],
        "k3.1-pro",
        "kimi",
        [],
    )
    assert st_h != "suspected_substitution"
    assert det_fam_h == "kimi"

    dets_f, _, _ = asyncio.run(run_layer2_tokenizer_and_billing(_FakeClient("foreign_o200k"), "openai_chat", "k3.1-pro", prof, mode="quick"))
    tok_f = next(d for d in dets_f if d.id == "l2_tokenizer_matrix")
    assert tok_f.status_code if hasattr(tok_f, "status_code") else tok_f.status == "fail"
    assert tok_f.evidence["best_match"]["tokenizer"] == "openai_o200k"
    st_f, _, _, det_fam_f, *_ = compute_verdict(dets_f, "k3.1-pro", "kimi", [])
    assert st_f == "suspected_substitution"
    assert det_fam_f == "openai"


def test_close_cross_vendor_tokenizer_substitution_always_fails() -> None:
    """P0-4 regression guard: openai_o200k <-> meta_muse (4.95%/5.61% err) and openai_o200k -> moonshot_kimi
    (7.33% err) MUST be caught as `fail` / `suspected_substitution`, never false `pass`."""
    import asyncio
    from guard_check.engine.layer2_tokenizer import TOKENIZER_PROBES, run_layer2_tokenizer_and_billing
    from guard_check.models.catalog import get_model_profile, load_baselines
    from guard_check.protocols.client import UnifiedResponse

    toks = load_baselines()["tokenizers"]

    class _TokClient:
        def __init__(self, actual_tok: str) -> None:
            self._vec = toks[actual_tok]

        async def send_simple(self, protocol, model, user_text, **kwargs):
            if user_text == "hi":
                return UnifiedResponse(200, protocol, 5.0, text="ok", usage={"prompt_tokens": 10, "completion_tokens": 2})
            tok = 3300
            for pk, ptxt in TOKENIZER_PROBES.items():
                if ptxt in user_text:
                    tok = 3300 + round(self._vec[pk] * 10)
                    break
            return UnifiedResponse(200, protocol, 5.0, text="ok", usage={"prompt_tokens": tok, "completion_tokens": 2})

    for claimed, actual in (
        ("muse-wonder-1.0", "openai_o200k"),
        ("gpt-6.3-astra", "meta_muse"),
        ("k3.1-pro", "openai_o200k"),
    ):
        prof = get_model_profile(claimed)
        dets, _, _ = asyncio.run(run_layer2_tokenizer_and_billing(_TokClient(actual), "openai_chat", claimed, prof, mode="full"))
        td = next(d for d in dets if d.id == "l2_tokenizer_matrix")
        assert td.status == "fail", f"Substitution {claimed} -> {actual} was not flagged as fail: {td}"
        st, *_ = compute_verdict(dets, claimed, prof.family, [])
        assert st == "suspected_substitution"


def test_in_family_tier_substitution_never_verifies_96_pct() -> None:
    """P1-2 regression guard: serving Haiku 5.5 under Opus 5.5 (or Luna under Astra) must trigger
    in-family tier mismatch warning (`incomplete`), never `verified`."""
    import asyncio
    from guard_check.engine.layer4_fingerprint import run_layer4_fingerprint
    from guard_check.models.catalog import get_model_profile, load_baselines
    from guard_check.protocols.client import UnifiedResponse

    bl_models = load_baselines()["models"]

    def _nums_from_baseline(mid: str) -> str:
        # Reconstruct synthetic 300-number sequence matching target baseline sparse distribution
        sp = bl_models[mid]["dubias"]["dist_sparse"]
        out = []
        for k, p in sp.items():
            cnt = max(1, round(p * 300))
            out.extend([k] * cnt)
        return " ".join(out[:300])

    class _TierClient:
        def __init__(self, actual_model: str) -> None:
            self._nums = _nums_from_baseline(actual_model)
            self._rc = bl_models[actual_model]["relaycheck"]

        async def send_simple(self, protocol, model, user_text, **kwargs):
            if "300" in user_text:
                return UnifiedResponse(200, protocol, 10.0, text=self._nums, usage={"prompt_tokens": 30, "completion_tokens": 400})
            for k, v in self._rc.items():
                if k == "two_digit" and "2-digit" in user_text:
                    return UnifiedResponse(200, protocol, 5.0, text=str(v))
                if k == "euro_city" and "European" in user_text:
                    return UnifiedResponse(200, protocol, 5.0, text=str(v))
                if k == "four_colors" and "Amber" in user_text:
                    return UnifiedResponse(200, protocol, 5.0, text=str(v))
            return UnifiedResponse(200, protocol, 5.0, text="OK")

    prof = get_model_profile("claude-opus-5-5")
    d4, cands, _ = asyncio.run(
        run_layer4_fingerprint(_TierClient("claude-haiku-5-5"), "anthropic_messages", "claude-opus-5-5", prof, mode="quick", matched_tokenizer_family="anthropic_v5")
    )
    dub = next(d for d in d4 if d.id == "l4_dubias_fingerprint")
    assert dub.status == "warn" and dub.evidence.get("tier_mismatch_suspected") is True
    st, *_ = compute_verdict(
        [_det("l1_crypto_signature", 1, "pass", 2.2, 1.0), _det("l2_tokenizer_matrix", 2, "pass", 2.4, 1.0)] + d4,
        "claude-opus-5-5",
        "claude",
        cands,
    )
    assert st == "incomplete"


def test_forged_cross_verifier_signature_fails_layer1() -> None:
    """P1-1 regression guard: if a fake relay accepts its own valid replay & rejects tamper,
    but official Anthropic cross-verifier rejects the signature (400, not prefix mismatch),
    Layer 1 MUST fail."""
    import asyncio
    from guard_check.engine.layer1_crypto import run_layer1_crypto_and_protocol
    from guard_check.models.catalog import get_model_profile
    from guard_check.protocols.client import UnifiedResponse

    class _FakeRelay:
        async def call_anthropic(self, payload, **kwargs):
            msgs = payload["messages"]
            if len(msgs) == 1:
                return UnifiedResponse(
                    200, "anthropic_messages", 10.0, text="42",
                    thinking_blocks=[{"type": "thinking", "thinking": "x", "signature": "ZmFrZV9zaWduYXR1cmVfMTIzNDU2"}],
                    full_content_blocks=[
                        {"type": "thinking", "thinking": "x", "signature": "ZmFrZV9zaWduYXR1cmVfMTIzNDU2"},
                        {"type": "text", "text": "42"},
                    ],
                )
            sig = msgs[1]["content"][0]["signature"]
            if sig == "ZmFrZV9zaWduYXR1cmVfMTIzNDU2":
                return UnifiedResponse(200, "anthropic_messages", 10.0, text="even")
            return UnifiedResponse(400, "anthropic_messages", 10.0, error_message="Invalid signature")

    class _OfficialVerifier:
        async def call_anthropic(self, payload, **kwargs):
            return UnifiedResponse(400, "anthropic_messages", 10.0, error_message="Invalid `signature` in `thinking` block")

    prof = get_model_profile("claude-sonnet-5-5")
    probe = UnifiedResponse(200, "anthropic_messages", 10.0, text="OK", model_echo="claude-sonnet-5-5", response_id="msg_123")
    d1, _, _ = asyncio.run(
        run_layer1_crypto_and_protocol(_FakeRelay(), "anthropic_messages", "claude-sonnet-5-5", prof, probe, mode="quick", verifier_client=_OfficialVerifier())
    )
    crypto = next(d for d in d1 if d.id == "l1_crypto_signature")
    assert crypto.status == "fail"
    st, *_ = compute_verdict(d1, "claude-sonnet-5-5", "claude", [])
    assert st == "suspected_substitution"


def test_rank2_in_family_tier_substitution_and_l4_fail_confidence_cap() -> None:
    """P1-2 & P1-4 regression guard:
    1) Rank #2 in-family tier substitution with gap >= 0.14 (`gemini-4-neon -> gemini-4-hydrogen`)
       must trigger `tier_mismatch_suspected` -> `incomplete`, NOT `verified`.
    2) Missing L4 (`0` numbers) must NEVER produce 98-99% confidence even with L1 crypto PASS.
    """
    import asyncio
    from guard_check.engine.layer4_fingerprint import run_layer4_fingerprint
    from guard_check.models.catalog import get_model_profile, load_baselines
    from guard_check.protocols.client import UnifiedResponse

    bl_models = load_baselines()["models"]
    sp = bl_models["gemini-4-hydrogen"]["dubias"]["dist_sparse"]
    nums = []
    for k, p in sp.items():
        nums.extend([k] * max(1, round(p * 300)))
    nums_str = " ".join(nums[:300])
    rc = bl_models["gemini-4-hydrogen"]["relaycheck"]

    class _HydClient:
        async def send_simple(self, protocol, model, user_text, **kwargs):
            if "300" in user_text:
                return UnifiedResponse(200, protocol, 10.0, text=nums_str)
            if "2-digit" in user_text and rc.get("two_digit"):
                return UnifiedResponse(200, protocol, 5.0, text=str(rc["two_digit"]))
            if "European" in user_text and rc.get("euro_city"):
                return UnifiedResponse(200, protocol, 5.0, text=str(rc["euro_city"]))
            if "Amber" in user_text and rc.get("four_colors"):
                return UnifiedResponse(200, protocol, 5.0, text=str(rc["four_colors"]))
            return UnifiedResponse(200, protocol, 5.0, text="OK")

    prof = get_model_profile("gemini-4-neon")
    d4, cands, _ = asyncio.run(
        run_layer4_fingerprint(_HydClient(), "openai_chat", "gemini-4-neon", prof, mode="quick", matched_tokenizer_family="google_gemini")
    )
    dub = next(d for d in d4 if d.id == "l4_dubias_fingerprint")
    assert dub.status == "warn" and dub.evidence.get("tier_mismatch_suspected") is True
    st, *_ = compute_verdict(
        [_det("l1_protocol_trace", 1, "pass", 0.7, 1.0), _det("l2_tokenizer_matrix", 2, "pass", 2.4, 1.0)] + d4,
        "gemini-4-neon",
        "gemini",
        cands,
    )
    assert st == "incomplete"

    # L4 0-numbers warn MUST cap confidence strictly <= 88 even with crypto pass
    st2, conf2, score2, *_ = compute_verdict(
        [
            _det("l1_crypto_signature", 1, "pass", 2.2, 1.0),
            _det("l2_tokenizer_matrix", 2, "pass", 2.4, 1.0),
            _det("l4_dubias_fingerprint", 4, "warn", 1.0, 0.15),
            _det("l5_sse_physics", 5, "pass", 1.0, 1.0),
        ],
        "claude-opus-5-5",
        "claude",
        [],
    )
    assert conf2 <= 88.0
    assert score2 is not None and score2 < 95.0


def test_openai_chat_stream_400_retries_once_and_caps_error_body() -> None:
    """Round 2 P0 & P1-5 regression guard:
    1) `call_openai_chat(..., stream=True)` on HTTP 400 MUST retry at most ONCE (without stream_options),
       never infinite recursion.
    2) Non-200 streaming response with a 5 MiB body MUST be bounded (no unbounded resp.aread() OOM).
    """
    import asyncio
    import httpx
    from guard_check.protocols.client import UniversalAPIClient

    calls = 0

    def _handler_400(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert calls <= 3, "Infinite recursion detected in call_openai_chat stream=True on HTTP 400!"
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    async def _run_400():
        cli = UniversalAPIClient("http://127.0.0.1:9999", "sk-test", allow_insecure_local_test=True)
        await cli._client.aclose()
        cli._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler_400))
        try:
            r = await cli.call_openai_chat({"model": "gpt-6.3-astra", "messages": [{"role": "user", "content": "hi"}]}, stream=True)
            assert r.status_code == 400
        finally:
            await cli.aclose()

    asyncio.run(_run_400())
    assert calls == 2

    # Test bounded non-200 error read on a 5 MiB streamed response
    bytes_yielded = 0

    class _HugeStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal bytes_yielded
            chunk = b"E" * 65536
            for _ in range(80):  # 5 MiB total
                bytes_yielded += len(chunk)
                yield chunk

    async def _run_huge():
        cli = UniversalAPIClient("http://127.0.0.1:9999", "sk-test", allow_insecure_local_test=True)
        await cli._client.aclose()
        cli._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(500, stream=_HugeStream())))
        try:
            r = await cli.call_anthropic({"model": "claude-opus-5-5", "messages": []}, stream=True)
            assert r.status_code == 500
        finally:
            await cli.aclose()

    asyncio.run(_run_huge())
    assert bytes_yielded <= 512 * 1024, f"Streamed error read was unbounded: {bytes_yielded} bytes"


def test_foreign_family_top1_never_passes_layer4_even_with_small_gap() -> None:
    """Round 4 P1 regression guard: if top1 belongs to a FOREIGN family (e.g. claude-fable-5-2
    under claimed k3.1-pro when tokenizer is heuristic/None) with gap < 0.14, L4 MUST NOT pass."""
    import asyncio
    from guard_check.engine.layer4_fingerprint import run_layer4_fingerprint
    from guard_check.models.catalog import get_model_profile, load_baselines
    from guard_check.protocols.client import UnifiedResponse

    bl_models = load_baselines()["models"]
    sp = bl_models["claude-fable-5-2"]["dubias"]["dist_sparse"]
    nums = []
    for k, p in sp.items():
        nums.extend([k] * max(1, round(p * 300)))
    nums_str = " ".join(nums[:300])

    class _FableClient:
        async def send_simple(self, protocol, model, user_text, **kwargs):
            if "300" in user_text:
                return UnifiedResponse(200, protocol, 10.0, text=nums_str)
            return UnifiedResponse(200, protocol, 5.0, text="Paris")

    prof = get_model_profile("k3.1-pro")
    d4, cands, _ = asyncio.run(
        run_layer4_fingerprint(_FableClient(), "openai_chat", "k3.1-pro", prof, mode="quick", matched_tokenizer_family=None)
    )
    dub = next(d for d in d4 if d.id == "l4_dubias_fingerprint")
    assert cands[0].family == "claude"
    assert dub.status in ("warn", "fail"), f"Foreign top1 got unexpected pass: {dub}"
    st, *_ = compute_verdict(
        [_det("l1_protocol_trace", 1, "pass", 0.7, 1.0), _det("l2_tokenizer_matrix", 2, "warn", 0.8, 0.3)] + d4,
        "k3.1-pro",
        "kimi",
        cands,
    )
    assert st != "verified"
