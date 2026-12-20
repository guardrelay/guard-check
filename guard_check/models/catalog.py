"""Canonical model name normalizer and empirically calibrated per-model parameter profiles.

Covers all 36 empirically calibrated 7-family models (with safe dynamic fallback for arbitrary custom models)
with ZERO hardcoded private infrastructure or excluded families.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelProfile:
    canonical_id: str
    family: str
    display_name: str
    tokenizer_family: str
    default_protocol: str
    supports_temperature: bool
    supports_logprobs: bool
    max_tokens_field: str
    thinking_mode: str                  # "adaptive", "enabled_budget", "responses_encrypted", "gemini_thought", "reasoning_content", "none"
    cache_min_tokens: int
    supports_vision: bool
    supports_tools: bool
    supports_json_schema: bool
    expected_id_prefixes: tuple[str, ...]
    price_in_per_1m: float
    price_out_per_1m: float
    min_output_headroom: int = 256      # Always-thinking / reasoning models need larger max_tokens headroom


# Core 36 empirically calibrated 7-family models (all backed by baselines.json)
_RAW_PROFILES: list[ModelProfile] = [
    # --- Claude (11 calibrated) ---
    ModelProfile("claude-opus-5-5", "claude", "Claude Opus 5.5", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 15.0, 75.0, 512),
    ModelProfile("claude-opus-5", "claude", "Claude Opus 5", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 15.0, 75.0, 512),
    ModelProfile("claude-sonnet-5-5", "claude", "Claude Sonnet 5.5", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 3.0, 15.0, 512),
    ModelProfile("claude-sonnet-5", "claude", "Claude Sonnet 5", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 3.0, 15.0, 512),
    ModelProfile("claude-haiku-5-5", "claude", "Claude Haiku 5.5", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 1.0, 5.0, 512),
    ModelProfile("claude-haiku-4-5", "claude", "Claude Haiku 4.5", "anthropic_v45", "anthropic_messages", True, False, "max_tokens", "enabled_budget", 4200, True, True, True, ("msg_",), 1.0, 5.0, 1536),
    ModelProfile("claude-fable-5-2", "claude", "Claude Fable 5.2", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 5.0, 25.0, 512),
    ModelProfile("claude-fable-5-1", "claude", "Claude Fable 5.1", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 5.0, 25.0, 512),
    ModelProfile("claude-fable-5", "claude", "Claude Fable 5", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 5.0, 25.0, 512),
    ModelProfile("claude-opus-4-8", "claude", "Claude Opus 4.8", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 15.0, 75.0, 512),
    ModelProfile("claude-opus-4-7", "claude", "Claude Opus 4.7", "anthropic_v5", "anthropic_messages", False, False, "max_tokens", "adaptive", 2200, True, True, True, ("msg_",), 15.0, 75.0, 512),

    # --- OpenAI / Codex GPT-6 (7 calibrated) ---
    ModelProfile("gpt-6.3-astra", "openai", "GPT-6.3 Astra", "openai_o200k", "openai_responses", False, False, "max_completion_tokens", "responses_encrypted", 2200, True, True, True, ("resp_", "chatcmpl-"), 5.0, 20.0, 1024),
    ModelProfile("gpt-6.2-astra", "openai", "GPT-6.2 Astra", "openai_o200k", "openai_responses", False, False, "max_completion_tokens", "responses_encrypted", 2200, True, True, True, ("resp_", "chatcmpl-"), 5.0, 20.0, 1024),
    ModelProfile("gpt-6.2-sol", "openai", "GPT-6.2 Sol", "openai_o200k", "openai_responses", False, False, "max_completion_tokens", "responses_encrypted", 2200, True, True, True, ("resp_", "chatcmpl-"), 3.0, 12.0, 1024),
    ModelProfile("gpt-6.1-terra", "openai", "GPT-6.1 Terra", "openai_o200k", "openai_responses", False, False, "max_completion_tokens", "responses_encrypted", 2200, True, True, True, ("resp_", "chatcmpl-"), 2.5, 10.0, 1024),
    ModelProfile("gpt-6-astra", "openai", "GPT-6 Astra", "openai_o200k", "openai_responses", False, False, "max_completion_tokens", "responses_encrypted", 2200, True, True, True, ("resp_", "chatcmpl-"), 5.0, 20.0, 1024),
    ModelProfile("gpt-6.1-sol", "openai", "GPT-6.1 Sol", "openai_o200k", "openai_responses", False, False, "max_completion_tokens", "responses_encrypted", 2200, True, True, True, ("resp_", "chatcmpl-"), 3.0, 12.0, 1024),
    ModelProfile("gpt-6-luna", "openai", "GPT-6 Luna", "openai_o200k", "openai_responses", False, False, "max_completion_tokens", "responses_encrypted", 2200, True, True, True, ("resp_", "chatcmpl-"), 1.0, 4.0, 1024),

    # --- Google Gemini (3 core) ---
    ModelProfile("gemini-4-neon", "gemini", "Gemini 4 Neon", "google_gemini", "gemini_native", True, False, "max_tokens", "gemini_thought", 2200, True, True, True, ("chatcmpl-", "resp_"), 2.5, 15.0, 1024),
    ModelProfile("gemini-4-carbon", "gemini", "Gemini 4 Carbon", "google_gemini", "gemini_native", True, False, "max_tokens", "gemini_thought", 2200, True, True, True, ("chatcmpl-", "resp_"), 1.25, 10.0, 1024),
    ModelProfile("gemini-4-hydrogen", "gemini", "Gemini 4 Hydrogen", "google_gemini", "gemini_native", True, False, "max_tokens", "gemini_thought", 2200, True, True, True, ("chatcmpl-", "resp_"), 0.3, 2.5, 512),

    # --- Meta Muse (4 core) ---
    ModelProfile("muse-wonder-1.0", "muse", "Muse Wonder 1.0", "meta_muse", "openai_chat", True, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("chatcmpl-", "resp_"), 2.0, 8.0, 1024),
    ModelProfile("muse-wonder-full-1.0", "muse", "Muse Wonder Full 1.0", "meta_muse", "openai_chat", True, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("chatcmpl-", "resp_"), 3.0, 12.0, 1024),
    ModelProfile("muse-spark-1.3", "muse", "Muse Spark 1.3", "meta_muse", "openai_chat", True, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("chatcmpl-", "resp_"), 1.0, 4.0, 1024),
    ModelProfile("muse-ember-1.1", "muse", "Muse Ember 1.1", "meta_muse", "openai_chat", True, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("chatcmpl-", "resp_"), 0.5, 2.0, 1024),

    # --- Moonshot Kimi (5 core — exact public ID `k3.1-pro`!) ---
    ModelProfile("k3.1-pro", "kimi", "Kimi K3.1 Pro", "moonshot_kimi", "openai_chat", False, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("chatcmpl-", "cmpl-"), 1.2, 4.8, 1024),
    ModelProfile("k3.1-pro-highspeed", "kimi", "Kimi K3.1 Pro HighSpeed", "moonshot_kimi", "openai_chat", False, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("chatcmpl-", "cmpl-"), 2.4, 9.6, 1024),
    ModelProfile("k3", "kimi", "Kimi K3", "moonshot_kimi", "openai_chat", False, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("chatcmpl-", "cmpl-"), 0.8, 3.2, 1024),
    ModelProfile("k3-256k", "kimi", "Kimi K3 256K", "moonshot_kimi", "openai_chat", False, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("chatcmpl-", "cmpl-"), 0.8, 3.2, 1024),
    ModelProfile("kimi-for-coding", "kimi", "Kimi for Coding", "moonshot_kimi", "openai_chat", False, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("chatcmpl-", "cmpl-"), 1.0, 4.0, 1024),

    # --- Z.AI GLM (3 core) ---
    ModelProfile("glm-5.4", "glm", "GLM 5.4", "zai_glm", "openai_chat", False, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("202", "chatcmpl-"), 1.0, 4.0, 512),
    ModelProfile("glm-5.3", "glm", "GLM 5.3", "zai_glm", "openai_chat", False, False, "max_tokens", "reasoning_content", 2200, False, True, True, ("202", "chatcmpl-"), 0.8, 3.2, 512),
    ModelProfile("glm-5.3-flash", "glm", "GLM 5.3 Flash", "zai_glm", "openai_chat", False, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("202", "chatcmpl-"), 0.2, 0.8, 512),

    # --- xAI Grok (3 core) ---
    ModelProfile("grok-4.7", "grok", "Grok 4.7", "xai_grok", "openai_chat", False, False, "max_tokens", "responses_encrypted", 2200, True, True, True, ("",), 3.0, 15.0, 1024),
    ModelProfile("grok-4.7-build-fast", "grok", "Grok 4.7 Build Fast", "xai_grok", "openai_chat", False, False, "max_tokens", "reasoning_content", 2200, True, True, True, ("",), 2.0, 10.0, 1024),
    ModelProfile("grok-4.6", "grok", "Grok 4.6", "xai_grok", "openai_chat", False, False, "max_tokens", "responses_encrypted", 2200, True, True, True, ("",), 2.0, 10.0, 1024),
]

PROFILES_BY_ID: dict[str, ModelProfile] = {p.canonical_id: p for p in _RAW_PROFILES}

_VENDOR_PREFIX_RE = re.compile(
    r"^(?:anthropic|openai|google|x-ai|xai|moonshot|moonshotai|zhipu|zai|z-ai|meta|meta-llama|deepseek|qwen|alibaba|openrouter|bedrock|vertex|azure|models)/",
    re.IGNORECASE,
)
_DATE_SUFFIX_RE = re.compile(r"-(?:20\d{2}-?\d{2}-?\d{2}|\d{8})$")
_ROUTING_SUFFIX_RE = re.compile(r"(?::(?:free|nitro|exacto|thinking|extended|beta)|@(?:latest|default))$", re.IGNORECASE)
_CLAUDE_DOT_VER_RE = re.compile(r"(?<=\d)\.(?=\d)")
_CLAUDE_VER_RE = re.compile(r"(?:^|[-._/])v?(\d{1,2})(?:[-._](\d{1,2})(?=$|[^a-z0-9]))?(?=$|[^a-z0-9])")

_ALIASES: dict[str, str] = {
    "opus": "claude-opus-5-5",
    "sonnet": "claude-sonnet-5-5",
    "haiku": "claude-haiku-5-5",
    "fable": "claude-fable-5-2",
    "claude-opus-5.5": "claude-opus-5-5",
    "claude-sonnet-5.5": "claude-sonnet-5-5",
    "claude-haiku-5.5": "claude-haiku-5-5",
    "claude-haiku-4.5": "claude-haiku-4-5",
    "claude-fable-5.2": "claude-fable-5-2",
    "claude-fable-5.1": "claude-fable-5-1",
    "claude-opus-4.8": "claude-opus-4-8",
    "claude-opus-4.7": "claude-opus-4-7",
    "claude-sonnet-4.6": "claude-sonnet-4-6",
    "claude-opus-4.6": "claude-opus-4-6",
    "kimi-k3.1-pro": "k3.1-pro",
    "kimi-k3.1-pro-highspeed": "k3.1-pro-highspeed",
    "kimi-k3": "k3",
    "kimi-k3-256k": "k3-256k",
    "gpt6.3-astra": "gpt-6.3-astra",
    "gpt6.2-astra": "gpt-6.2-astra",
    "gpt6.2-sol": "gpt-6.2-sol",
    "gpt6.1-terra": "gpt-6.1-terra",
    "gpt6-astra": "gpt-6-astra",
    "gpt6.1-sol": "gpt-6.1-sol",
    "gpt6-luna": "gpt-6-luna",
    "deepseek-chat": "deepseek-v3",
    "deepseek-reasoner": "deepseek-r1",
    "qwen3-max": "qwen-3-max",
}


def canonicalize_model_name(raw_model: str) -> str:
    """Normalize aggregator/router prefixes, date snapshots, and aliases to canonical model ID."""
    s = (raw_model or "").strip().lower()
    for _ in range(3):
        s2 = _VENDOR_PREFIX_RE.sub("", s)
        if s2 == s:
            break
        s = s2
    s = _ROUTING_SUFFIX_RE.sub("", s)
    # Strip trailing date snapshots like -20251001 or -2026-03-05
    s_nodate = _DATE_SUFFIX_RE.sub("", s)
    if s_nodate in PROFILES_BY_ID:
        return s_nodate
    if s_nodate in _ALIASES:
        return _ALIASES[s_nodate]
    if s in PROFILES_BY_ID:
        return s
    if s in _ALIASES:
        return _ALIASES[s]
    # Normalize digit.digit dots in all claude-* names (e.g. claude-sonnet-4.7 -> claude-sonnet-4-7)
    if s_nodate.startswith("claude-"):
        dash = _CLAUDE_DOT_VER_RE.sub("-", s_nodate)
        if dash in PROFILES_BY_ID:
            return dash
        if dash in _ALIASES:
            return _ALIASES[dash]
        return dash
    return s_nodate or s


def infer_family(model_id: str) -> str:
    c = canonicalize_model_name(model_id)
    if c in PROFILES_BY_ID:
        return PROFILES_BY_ID[c].family
    if any(k in c for k in ("claude", "opus", "sonnet", "haiku", "fable")):
        return "claude"
    if any(k in c for k in ("gpt-", "o1", "o3", "o4", "codex", "chatgpt")):
        return "openai"
    if "gemini" in c:
        return "gemini"
    if "grok" in c:
        return "grok"
    if "glm" in c or "chatglm" in c:
        return "glm"
    if "kimi" in c or c.startswith("k3") or c.startswith("k2"):
        return "kimi"
    if "muse" in c:
        return "muse"
    if "deepseek" in c:
        return "deepseek"
    if "qwen" in c:
        return "qwen"
    if "llama" in c:
        return "llama"
    return "unknown"


def get_model_profile(raw_model: str) -> ModelProfile:
    cid = canonicalize_model_name(raw_model)
    if cid in PROFILES_BY_ID:
        return PROFILES_BY_ID[cid]
    fam = infer_family(cid)
    # Safe conservative defaults for arbitrary custom/discovered models (never listed in PROFILES_BY_ID)
    is_legacy_claude = False
    if fam == "claude":
        ver_haystack = cid.split("claude", 1)[1] if "claude" in cid else cid
        vm = _CLAUDE_VER_RE.search(ver_haystack)
        if vm:
            maj = int(vm.group(1))
            minor = int(vm.group(2)) if vm.group(2) is not None else 0
            is_legacy_claude = maj < 4 or (maj == 4 and minor <= 6)
    is_openai_o_series = fam == "openai" and bool(re.match(r"^o[134](?:$|[^a-z0-9])", cid))
    is_deepseek_reasoner = fam == "deepseek" and ("r1" in cid or "reasoner" in cid)

    tok_fam = {
        "claude": "anthropic_v45" if is_legacy_claude else "anthropic_v5",
        "openai": "openai_o200k",
        "gemini": "google_gemini",
        "grok": "xai_grok",
        "glm": "zai_glm",
        "kimi": "moonshot_kimi",
        "muse": "meta_muse",
        "deepseek": "deepseek",
        "qwen": "qwen",
    }.get(fam, "unknown")

    if fam == "claude":
        def_proto = "anthropic_messages"
    elif fam == "gemini":
        def_proto = "gemini_native"
    elif is_openai_o_series:
        def_proto = "openai_responses"
    else:
        def_proto = "openai_chat"

    if fam == "claude":
        think_mode = "enabled_budget" if is_legacy_claude else "adaptive"
        headroom = 1536 if is_legacy_claude else 512
    elif is_openai_o_series:
        think_mode = "responses_encrypted"
        headroom = 1024
    elif is_deepseek_reasoner:
        think_mode = "reasoning_content"
        headroom = 1024
    else:
        think_mode = "none"
        headroom = 512

    return ModelProfile(
        canonical_id=cid,
        family=fam,
        display_name=raw_model.strip(),
        tokenizer_family=tok_fam,
        default_protocol=def_proto,
        supports_temperature=False,
        supports_logprobs=False,
        max_tokens_field="max_completion_tokens" if fam == "openai" else "max_tokens",
        thinking_mode=think_mode,
        cache_min_tokens=4200 if is_legacy_claude else 2200,
        supports_vision=(fam != "deepseek"),
        supports_tools=True,
        supports_json_schema=True,
        expected_id_prefixes=("msg_",) if fam == "claude" else (("resp_", "chatcmpl-") if is_openai_o_series else ("chatcmpl-", "resp_")),
        price_in_per_1m=3.0,
        price_out_per_1m=12.0,
        min_output_headroom=headroom,
    )


def estimate_check_cost(
    model: str,
    mode: str = "full",
    include_long_context: bool = False,
    visual_test: str | None = "pelican",
    visual_tests: list[str] | None = None,
) -> dict[str, Any]:
    prof = get_model_profile(model)
    n_visual = len(visual_tests) if visual_tests is not None else (1 if visual_test else 0)
    if mode == "visual":
        n_v = max(1, n_visual)
        in_tok, out_tok = 350 * n_v, 2200 * n_v
        requests = n_v
        est_sec = 20 * n_v
    elif mode == "quick":
        in_tok, out_tok = 6500, 1400
        requests = 9
        est_sec = 90
    else:
        in_tok, out_tok = 19500, 5200
        requests = 24
        est_sec = 165
        if n_visual > 0:
            in_tok += 350 * n_visual
            out_tok += 2200 * n_visual
            requests += n_visual
            est_sec += 20 * n_visual
        if include_long_context:
            in_tok += 64000
            out_tok += 400
            requests += 2
            est_sec += 40
    cost = (in_tok / 1_000_000.0) * prof.price_in_per_1m + (out_tok / 1_000_000.0) * prof.price_out_per_1m
    return {
        "canonical_model": prof.canonical_id,
        "family": prof.family,
        "mode": mode,
        "estimated_requests": requests,
        "estimated_input_tokens": in_tok,
        "estimated_output_tokens": out_tok,
        "estimated_cost_usd": round(cost, 4),
        "estimated_seconds": est_sec,
    }


@lru_cache(maxsize=1)
def load_baselines() -> dict[str, Any]:
    p = Path(__file__).resolve().parent / "baselines.json"
    if not p.exists():
        return {"tokenizers": {}, "models": {}}
    return json.loads(p.read_text(encoding="utf-8"))
