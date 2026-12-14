"""Canonicalizer, per-model parameter compatibility, and cost estimator tests."""
from __future__ import annotations

import pytest

from guard_check.models.catalog import (
    PROFILES_BY_ID,
    canonicalize_model_name,
    estimate_check_cost,
    get_model_profile,
    load_baselines,
)


@pytest.mark.parametrize("raw,expected", [
    ("anthropic/claude-opus-5-5", "claude-opus-5-5"),
    ("claude-sonnet-5.5", "claude-sonnet-5-5"),
    ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
    ("opus", "claude-opus-5-5"),
    ("openai/gpt-6.3-astra:exacto", "gpt-6.3-astra"),
    ("moonshot/kimi-k3.1-pro", "k3.1-pro"),
    ("k3.1-pro", "k3.1-pro"),
    ("x-ai/grok-4.7", "grok-4.7"),
    ("zhipu/glm-5.4", "glm-5.4"),
    ("google/gemini-4-neon", "gemini-4-neon"),
    ("meta/muse-ember-1.1", "muse-ember-1.1"),
    ("deepseek/deepseek-chat", "deepseek-v3"),
    ("qwen/qwen3-max", "qwen-3-max"),
])
def test_canonicalizer(raw: str, expected: str) -> None:
    assert canonicalize_model_name(raw) == expected


def test_per_model_parameter_safety() -> None:
    # Reasoning / modern models MUST NOT send temperature=0 or logprobs blindly
    for m in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2", "claude-opus-4-7",
              "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-luna", "grok-4.7", "glm-5.4", "k3.1-pro"):
        p = get_model_profile(m)
        assert p.supports_temperature is False, f"{m} must not send temperature=0"
        assert p.supports_logprobs is False, f"{m} must not send logprobs"

    # Empirically verified Claude 5/4.7+ tokenizer vs Haiku 4.5 tokenizer
    assert get_model_profile("claude-opus-5-5").tokenizer_family == "anthropic_v5"
    assert get_model_profile("claude-opus-4-7").tokenizer_family == "anthropic_v5"
    assert get_model_profile("claude-haiku-4-5-20251001").tokenizer_family == "anthropic_v45"

    # Arbitrary third-party / legacy / future Claude models (incl. Bedrock, Vertex, OpenRouter suffixes)
    for legacy_c in (
        "claude-sonnet-4-6", "claude-opus-4-6", "claude-haiku-4-6", "claude-sonnet-4.5",
        "claude-3-5-sonnet", "claude-sonnet-4", "sonnet-4.6", "claude-v2", "claude-instant-1.2",
        "anthropic.claude-sonnet-4-20250514-v1:0", "us.anthropic.claude-opus-4-20250514-v1:0",
        "claude-sonnet-4-20250514-thinking", "claude-sonnet-4@20250514",
    ):
        p_leg = get_model_profile(legacy_c)
        assert p_leg.tokenizer_family == "anthropic_v45" and p_leg.thinking_mode == "enabled_budget" and p_leg.min_output_headroom == 1536, legacy_c
    for modern_c in (
        "claude-sonnet-4.7", "claude-sonnet-4.8", "claude-opus-4-9", "claude-5.6-sonnet",
        "claude-sonnet-5-6", "claude-sonnet-6", "claude-opus-6",
        "claude-sonnet-4-7@20260501", "claude-opus-4-7@20260401",
        "claude-opus-4-7[1m]", "claude-opus-4-8[1m]", "claude-sonnet-4_7",
        "anthropic/claude-sonnet-4.7:online", "anthropic/claude-opus-4.8:floor",
        "claude-sonnet-4-7_beta", "claude-dev1-sonnet-5-5", "us-east-1.anthropic.claude-opus-5-5",
    ):
        p_mod = get_model_profile(modern_c)
        assert p_mod.tokenizer_family == "anthropic_v5" and p_mod.thinking_mode == "adaptive" and p_mod.min_output_headroom == 512, modern_c
    assert canonicalize_model_name("claude-sonnet-4.5") == "claude-sonnet-4-5"
    assert canonicalize_model_name("claude-sonnet-4.7") == "claude-sonnet-4-7"

    for o_mod in ("o1", "o3", "o4-mini", "openai/o3:online", "openai/o1:floor", "o3:high"):
        p_o = get_model_profile(o_mod)
        assert p_o.default_protocol == "openai_responses" and p_o.thinking_mode == "responses_encrypted" and p_o.min_output_headroom == 1024, o_mod
    p_dsv3 = get_model_profile("deepseek-chat")
    assert p_dsv3.family == "deepseek" and p_dsv3.supports_vision is False and p_dsv3.supports_temperature is False
    p_dsr1 = get_model_profile("deepseek-reasoner")
    assert p_dsr1.family == "deepseek" and p_dsr1.supports_vision is False and p_dsr1.thinking_mode == "reasoning_content" and p_dsr1.min_output_headroom == 1024

    # Negative control for P1-1: genuine anthropic_v45 vector on manual claude-sonnet-4-6 matches expected tokenizer (0% err),
    # and genuine anthropic_v5 vector on future claude-sonnet-6 matches expected tokenizer (0% err)
    from guard_check.engine.layer2_tokenizer import match_tokenizer_vector
    bl_toks = load_baselines()["tokenizers"]
    ranked_c46 = match_tokenizer_vector(bl_toks["anthropic_v45"], bl_toks)
    assert ranked_c46[0]["tokenizer"] == get_model_profile("claude-sonnet-4-6").tokenizer_family and ranked_c46[0]["mean_rel_err"] == 0.0
    ranked_c6 = match_tokenizer_vector(bl_toks["anthropic_v5"], bl_toks)
    assert ranked_c6[0]["tokenizer"] == get_model_profile("claude-sonnet-6").tokenizer_family and ranked_c6[0]["mean_rel_err"] == 0.0

    # Catalog contains strictly the 36 empirically calibrated 7-family models backed by baselines.json
    allowed_families = {"claude", "openai", "gemini", "muse", "kimi", "glm", "grok"}
    assert len(PROFILES_BY_ID) == 36
    assert set(PROFILES_BY_ID) == set(load_baselines()["models"])
    assert all(p.family in allowed_families for p in PROFILES_BY_ID.values())


def test_cost_estimator() -> None:
    est_q = estimate_check_cost("claude-sonnet-5-5", mode="quick")
    est_f = estimate_check_cost("claude-sonnet-5-5", mode="full", include_long_context=True)
    assert est_f["estimated_cost_usd"] > est_q["estimated_cost_usd"] > 0
