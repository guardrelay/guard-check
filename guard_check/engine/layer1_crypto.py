"""Layer 1 — Cryptographic Signature Verification & Protocol Fingerprint.

Empirically calibrated against live official APIs (Anthropic, OpenAI, xAI, Z.AI, Google):
- Anthropic `thinking.signature`: proves authentic Anthropic infrastructure cryptographic verification
  (valid replay=200, 1-byte sig tamper=400, forged random same-length base64 signature=400). Live probes on
  Anthropic API (both adaptive/summarized Claude 5.5 and enabled-budget Claude 4.5) confirmed Anthropic accepts
  mutated user/system/thinking text with HTTP 200 when the signature itself is intact, so Layer 1 verifies
  signature integrity directly via 1-byte tamper + forged random base64 (and optional cross-account check).
  Cross-model replay within Anthropic returns 200, so specific tier (Opus/Sonnet/Haiku/Fable) is resolved
  jointly with Layers 2-5.
  If a proxy injects a system prefix, cross-account verification receives "system prompt differs" -> classified
  strictly as neutral `INFO`, NEVER a false red substitution verdict!
- OpenAI & xAI `/v1/responses` `reasoning.encrypted_content`: proves authentic Responses AEAD decryption
  (valid replay=200, 1-char tamper=400).
- Protocol Trace: response ID pattern, model echo canonical match, system_fingerprint, service_tier,
  and foreign-vendor field leakage detection.
"""
from __future__ import annotations

import base64
import hashlib
import secrets
from typing import Any

from guard_check.models.catalog import ModelProfile, canonicalize_model_name, infer_family
from guard_check.models.schemas import DetectorResult
from guard_check.protocols.client import UnifiedResponse, UniversalAPIClient


def _mutate_b64_1byte(s: str) -> str:
    if not s:
        return "A"
    try:
        raw = bytearray(base64.b64decode(s))
        if len(raw) >= 4:
            raw[len(raw) // 2] ^= 0x01
            return base64.b64encode(bytes(raw)).decode("ascii")
    except Exception:
        pass
    mid = len(s) // 2
    ch = "A" if s[mid] != "A" else "B"
    return s[:mid] + ch + s[mid + 1:]


def _forge_b64_same_len(s: str) -> str:
    """Generate fresh random base64 bytes of identical decoded length (never equal to s)."""
    n_bytes = 96
    try:
        raw = base64.b64decode(s)
        if len(raw) >= 16:
            n_bytes = len(raw)
    except Exception:
        n_bytes = max(48, (len(s) * 3) // 4)
    forged = base64.b64encode(secrets.token_bytes(n_bytes)).decode("ascii")
    if forged == s:
        forged = _mutate_b64_1byte(forged)
    return forged


def _mutate_str_1char(s: str) -> str:
    if not s:
        return "A"
    mid = len(s) // 2
    ch = "A" if s[mid] != "A" else "B"
    return s[:mid] + ch + s[mid + 1:]


def _make_nonce_math_prompt() -> tuple[str, int]:
    """Fresh non-cacheable modular arithmetic prompt so replays can never be served from canned responses."""
    a = secrets.randbelow(5) + 2
    b = secrets.randbelow(7) + 3
    c = secrets.randbelow(9) + 2
    # Solve n mod 7 = a, n mod 11 = b, n mod 13 = c
    ans = 0
    for n in range(1, 1002):
        if n % 7 == a and n % 11 == b and n % 13 == c:
            ans = n
            break
    prompt = (
        f"Find the smallest positive integer n such that n mod 7 = {a}, n mod 11 = {b}, "
        f"and n mod 13 = {c}. Reply with ONLY the final integer."
    )
    return prompt, ans


async def run_layer1_crypto_and_protocol(
    client: UniversalAPIClient,
    protocol: str,
    model: str,
    profile: ModelProfile,
    probe_resp: UnifiedResponse,
    *,
    mode: str = "full",
    verifier_client: UniversalAPIClient | None = None,
    verifier_cache_fn: Any = None,
) -> tuple[list[DetectorResult], list[dict[str, str]], dict[str, int]]:
    detectors: list[DetectorResult] = []
    info_notices: list[dict[str, str]] = []
    usage_acc = {"input_tokens": 0, "output_tokens": 0}

    def _add_usage(u: dict[str, Any]) -> None:
        if not isinstance(u, dict):
            return
        usage_acc["input_tokens"] += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        usage_acc["output_tokens"] += int(u.get("output_tokens") or u.get("completion_tokens") or 0)

    # 1. Protocol & Model Echo Trace
    model_echo = probe_resp.model_echo or ""
    echo_canon = canonicalize_model_name(model_echo) if model_echo else ""
    echo_family = infer_family(model_echo) if model_echo else "unknown"
    claimed_family = profile.family
    rid = probe_resp.response_id or ""
    raw_keys = set(probe_resp.raw_keys)

    foreign_leaks: list[str] = []
    if claimed_family == "claude":
        if "cost_in_usd_ticks" in str(probe_resp.usage):
            foreign_leaks.append("xai:cost_in_usd_ticks")
        if probe_resp.system_fingerprint and probe_resp.system_fingerprint.startswith("fp_"):
            foreign_leaks.append(f"openai/xai:system_fingerprint={probe_resp.system_fingerprint}")
    elif claimed_family == "openai":
        if rid.startswith("msg_"):
            foreign_leaks.append(f"anthropic:id={rid[:12]}")
        if "cost_in_usd_ticks" in str(probe_resp.usage):
            foreign_leaks.append("xai:cost_in_usd_ticks")
    elif claimed_family == "glm":
        if rid.startswith("msg_"):
            foreign_leaks.append(f"anthropic:id={rid[:12]}")

    if foreign_leaks:
        detectors.append(DetectorResult(
            id="l1_protocol_trace",
            layer=1,
            name_ru="Протокольный след и эхо модели",
            name_en="Protocol trace & model echo",
            status="fail",
            weight=1.0,
            score=0.0,
            summary_ru=f"Обнаружены чужие поля другого поставщика: {', '.join(foreign_leaks)}.",
            summary_en=f"Foreign vendor fields detected: {', '.join(foreign_leaks)}.",
            evidence={
                "response_id": rid,
                "model_echo": model_echo,
                "canonical_echo": echo_canon,
                "system_fingerprint": probe_resp.system_fingerprint,
                "service_tier": probe_resp.service_tier,
                "foreign_leaks": foreign_leaks,
            },
        ))
    elif model_echo and echo_family != "unknown" and claimed_family != "unknown" and echo_family != claimed_family:
        detectors.append(DetectorResult(
            id="l1_protocol_trace",
            layer=1,
            name_ru="Протокольный след и эхо модели",
            name_en="Protocol trace & model echo",
            status="fail",
            weight=1.0,
            score=0.0,
            summary_ru=f"Запрошена модель семейства {claimed_family}, но сервер вернул model={model_echo} ({echo_family}).",
            summary_en=f"Requested family {claimed_family}, but endpoint echoed model={model_echo} ({echo_family}).",
            evidence={"response_id": rid, "model_echo": model_echo, "claimed": profile.canonical_id, "echo_family": echo_family},
        ))
    elif echo_canon and echo_canon != profile.canonical_id and echo_family == claimed_family:
        detectors.append(DetectorResult(
            id="l1_protocol_trace",
            layer=1,
            name_ru="Протокольный след и эхо модели",
            name_en="Protocol trace & model echo",
            status="warn",
            weight=0.7,
            score=0.45,
            summary_ru=f"Сервер вернул другое имя модели в том же семействе: {model_echo} вместо {profile.canonical_id}.",
            summary_en=f"Endpoint echoed a different model within the same family: {model_echo} vs {profile.canonical_id}.",
            evidence={"response_id": rid, "model_echo": model_echo, "canonical_echo": echo_canon, "claimed": profile.canonical_id},
        ))
    elif not rid and not model_echo:
        detectors.append(DetectorResult(
            id="l1_protocol_trace",
            layer=1,
            name_ru="Протокольный след и эхо модели",
            name_en="Protocol trace & model echo",
            status="info",
            weight=0.0,
            score=None,
            summary_ru=f"Протокол {protocol}: сервер не вернул ID ответа и эхо модели; след протокола не учитывается в балле.",
            summary_en=f"Protocol {protocol}: endpoint omitted both response ID and model echo; protocol trace excluded from score.",
            evidence={
                "response_id": "",
                "model_echo": "",
                "system_fingerprint": probe_resp.system_fingerprint,
                "service_tier": probe_resp.service_tier,
                "headers_sample": {k: v for k, v in list(probe_resp.headers.items())[:10]},
            },
        ))
    else:
        detectors.append(DetectorResult(
            id="l1_protocol_trace",
            layer=1,
            name_ru="Протокольный след и эхо модели",
            name_en="Protocol trace & model echo",
            status="pass",
            weight=0.7,
            score=1.0,
            summary_ru=f"Протокол {protocol}, ID {rid[:18] or '—'}, эхо модели {model_echo or '—'} согласованы.",
            summary_en=f"Protocol {protocol}, ID {rid[:18] or '—'}, model echo {model_echo or '—'} match expected schema.",
            evidence={
                "response_id": rid,
                "model_echo": model_echo,
                "system_fingerprint": probe_resp.system_fingerprint,
                "service_tier": probe_resp.service_tier,
                "headers_sample": {k: v for k, v in list(probe_resp.headers.items())[:10]},
            },
        ))

    # 2. Cryptographic Thinking / Reasoning Verification
    math_prompt, expected_ans = _make_nonce_math_prompt()

    if profile.family == "claude" and protocol == "anthropic_messages":
        is_budget = profile.thinking_mode == "enabled_budget"
        thinking_cfg = (
            {"type": "enabled", "budget_tokens": 1024}
            if is_budget
            else {"type": "adaptive", "display": "summarized"}
        )
        gen_max = 2048
        replay_max = 1536 if is_budget else 256
        sys_p = "You are a precise mathematical verifier."

        gen = await client.call_anthropic({
            "model": model,
            "max_tokens": gen_max,
            "system": sys_p,
            "thinking": thinking_cfg,
            "messages": [{"role": "user", "content": math_prompt}],
        })
        _add_usage(gen.usage)

        sig_block = next((b for b in gen.thinking_blocks if b.get("type") == "thinking" and b.get("signature")), None)
        redacted_block = next((b for b in gen.thinking_blocks if b.get("type") == "redacted_thinking" and b.get("data")), None)

        if gen.status_code != 200:
            detectors.append(DetectorResult(
                id="l1_crypto_signature",
                layer=1,
                name_ru="Криптоподпись thinking.signature",
                name_en="Anthropic thinking.signature crypto proof",
                status="warn",
                weight=0.5,
                score=None,
                summary_ru=f"Не удалось получить блок размышлений (HTTP {gen.status_code}): {gen.error_message or 'ошибка'}.",
                summary_en=f"Could not obtain thinking block (HTTP {gen.status_code}): {gen.error_message or 'error'}.",
                evidence={"status": gen.status_code, "error": gen.error_message},
            ))
        elif sig_block is None and redacted_block is None:
            # No thinking block returned (e.g. proxy suppresses thinking display or non-Claude backend)
            info_notices.append({
                "code": "hidden_thinking",
                "ru": "Сервер не вернул открытый блок thinking с подписью (возможно, отображение размышлений скрыто настройками прокси). Проверка продолжена по остальным 5 слоям.",
                "en": "Endpoint returned no signed thinking block (thinking display may be hidden by a proxy). Verification continued via the remaining 5 layers.",
            })
            detectors.append(DetectorResult(
                id="l1_crypto_signature",
                layer=1,
                name_ru="Криптоподпись thinking.signature",
                name_en="Anthropic thinking.signature crypto proof",
                status="info",
                weight=0.0,
                score=None,
                summary_ru="Блок thinking.signature не возвращён (возможно, скрыт прокси); вердикт опирается на токенизатор, кеш, отпечаток и поток.",
                summary_en="No thinking.signature returned (may be suppressed by proxy); verdict relies on tokenizer, caching, fingerprint, and streaming layers.",
                evidence={"block_types": [b.get("type") for b in gen.full_content_blocks]},
            ))
        else:
            # We HAVE a cryptographic block! Run valid replay + 1-byte tamper replay + forged random signature replay!
            valid_r = await client.call_anthropic({
                "model": model,
                "max_tokens": replay_max,
                "system": sys_p,
                "thinking": thinking_cfg,
                "messages": [
                    {"role": "user", "content": math_prompt},
                    {"role": "assistant", "content": gen.full_content_blocks},
                    {"role": "user", "content": "Is that integer even or odd? One word."},
                ],
            })
            _add_usage(valid_r.usage)

            tampered_blocks = []
            for blk in gen.full_content_blocks:
                b2 = dict(blk)
                if b2.get("type") == "thinking" and b2.get("signature"):
                    b2["signature"] = _mutate_b64_1byte(str(b2["signature"]))
                elif b2.get("type") == "redacted_thinking" and b2.get("data"):
                    b2["data"] = _mutate_b64_1byte(str(b2["data"]))
                tampered_blocks.append(b2)

            tamper_r = await client.call_anthropic({
                "model": model,
                "max_tokens": replay_max,
                "system": sys_p,
                "thinking": thinking_cfg,
                "messages": [
                    {"role": "user", "content": math_prompt},
                    {"role": "assistant", "content": tampered_blocks},
                    {"role": "user", "content": "Is that integer even or odd? One word."},
                ],
            })
            _add_usage(tamper_r.usage)

            forged_r = None
            if mode == "full":
                forged_blocks = []
                for blk in gen.full_content_blocks:
                    b3 = dict(blk)
                    if b3.get("type") == "thinking" and b3.get("signature"):
                        b3["signature"] = _forge_b64_same_len(str(b3["signature"]))
                    elif b3.get("type") == "redacted_thinking" and b3.get("data"):
                        b3["data"] = _forge_b64_same_len(str(b3["data"]))
                    forged_blocks.append(b3)
                forged_r = await client.call_anthropic({
                    "model": model,
                    "max_tokens": replay_max,
                    "system": sys_p,
                    "thinking": thinking_cfg,
                    "messages": [
                        {"role": "user", "content": math_prompt},
                        {"role": "assistant", "content": forged_blocks},
                        {"role": "user", "content": "Is that integer even or odd? One word."},
                    ],
                })
                _add_usage(forged_r.usage)

            # Optional cross-account verification against official Anthropic (if server has verifier_key)
            cross_evidence: dict[str, Any] | None = None
            if verifier_client is not None and sig_block is not None:
                sig_hash = hashlib.sha256(str(sig_block["signature"]).encode("utf-8")).hexdigest()
                cached_cross = verifier_cache_fn("get", sig_hash) if verifier_cache_fn else None
                if cached_cross is not None:
                    cross_evidence = cached_cross
                else:
                    # Atomically reserve budget ONLY on actual cache miss right before hitting official Anthropic
                    reserved_slot = verifier_cache_fn("reserve", sig_hash) if verifier_cache_fn else True
                    if reserved_slot:
                        ver_model = profile.canonical_id if is_budget else "claude-sonnet-5-5"
                        ver_thinking = thinking_cfg if is_budget else {"type": "adaptive", "display": "summarized"}
                        ver_max = 1536 if is_budget else 64
                        cr = await verifier_client.call_anthropic({
                            "model": ver_model,
                            "max_tokens": ver_max,
                            "system": sys_p,
                            "thinking": ver_thinking,
                            "messages": [
                                {"role": "user", "content": math_prompt},
                                {"role": "assistant", "content": gen.full_content_blocks},
                                {"role": "user", "content": "Even or odd?"},
                            ],
                        })
                        err_low = (cr.error_message or "").lower()
                        prefix_bound = ("system` prompt differs" in err_low) or ("bound to a different conversation" in err_low)
                        v_in = int((cr.usage or {}).get("input_tokens") or 0)
                        v_out = int((cr.usage or {}).get("output_tokens") or 0)
                        actual_cost = max(0.0005, round((v_in / 1e6) * 3.0 + (v_out / 1e6) * 15.0, 5))
                        cross_evidence = {
                            "status": cr.status_code,
                            "prefix_mismatch": prefix_bound,
                            "error": cr.error_message,
                        }
                        if verifier_cache_fn:
                            verifier_cache_fn("set", sig_hash, cross_evidence, actual_cost)
                if cross_evidence and cross_evidence.get("prefix_mismatch"):
                    info_notices.append({
                        "code": "proxy_system_prefix",
                        "ru": "Обнаружен системный префикс прокси (подпись привязана к исходному контексту диалога на стороне прокси). Для чистой кросс-аккаунтной сверки используйте ключ без активного системного префикса.",
                        "en": "A proxy system prefix was detected (the thinking signature is cryptographically bound to the proxy's system context). Use a key without an active system prefix for clean cross-account verification.",
                    })

            sig_len = len(str(sig_block["signature"])) if sig_block else len(str(redacted_block["data"]))
            ev = {
                "signature_chars": sig_len,
                "redacted": redacted_block is not None and sig_block is None,
                "same_valid_status": valid_r.status_code,
                "tamper_1byte_status": tamper_r.status_code,
                "tamper_1byte_error": tamper_r.error_message,
                "forged_random_status": forged_r.status_code if forged_r else None,
                "forged_random_error": forged_r.error_message if forged_r else None,
                "cross_verifier": cross_evidence,
                "note_tier_scope": "Anthropic thinking.signature cryptographically proves authentic Anthropic backend integrity (valid replay=200, 1-byte tamper=400, forged random signature=400); exact model tier (Opus/Sonnet/Haiku/Fable) is verified jointly via Layers 2-5.",
            }

            cross_rejected_forged = bool(
                cross_evidence
                and cross_evidence.get("status") == 400
                and not cross_evidence.get("prefix_mismatch")
            )
            forged_accepted = bool(forged_r is not None and forged_r.status_code == 200)
            forged_ok = (forged_r is None) or (forged_r.status_code == 400)

            if cross_rejected_forged:
                detectors.append(DetectorResult(
                    id="l1_crypto_signature",
                    layer=1,
                    name_ru="Криптоподпись thinking.signature",
                    name_en="Anthropic thinking.signature crypto proof",
                    status="fail",
                    weight=3.0,
                    score=0.0,
                    summary_ru="Критично: независимая сверка на официальном Anthropic API отвергла подпись thinking.signature (HTTP 400, не связано с системным префиксом) — подпись не принадлежит Anthropic.",
                    summary_en="Critical: independent cross-account verification on official Anthropic API rejected thinking.signature (HTTP 400, not a system-prefix mismatch) — signature is forged or non-Anthropic.",
                    evidence=ev,
                ))
            elif tamper_r.status_code == 200 or forged_accepted:
                detectors.append(DetectorResult(
                    id="l1_crypto_signature",
                    layer=1,
                    name_ru="Криптоподпись thinking.signature",
                    name_en="Anthropic thinking.signature crypto proof",
                    status="fail",
                    weight=3.0,
                    score=0.0,
                    summary_ru="Критично: сервер ПРИНЯЛ (HTTP 200) блок размышлений с испорченной или случайной подписью — криптопроверка поддельна или отключена.",
                    summary_en="Critical: endpoint ACCEPTED (HTTP 200) a thinking block with a tampered or forged random signature — signature verification is fake or stripped.",
                    evidence=ev,
                ))
            elif valid_r.status_code == 200 and tamper_r.status_code == 400 and forged_ok:
                detectors.append(DetectorResult(
                    id="l1_crypto_signature",
                    layer=1,
                    name_ru="Криптоподпись thinking.signature",
                    name_en="Anthropic thinking.signature crypto proof",
                    status="pass",
                    weight=2.2,
                    score=1.0,
                    summary_ru=(
                        f"Криптоподпись ({sig_len} симв.) подтверждена: валидный повтор принят (200), "
                        f"порча 1 байта отклонена (400)"
                        + (", случайная подделка отклонена (400)." if forged_r and forged_r.status_code == 400 else ".")
                    ),
                    summary_en=(
                        f"Cryptographic signature ({sig_len} chars) verified: valid replay accepted (200), "
                        f"1-byte tamper rejected (400)"
                        + (", forged random signature rejected (400)." if forged_r and forged_r.status_code == 400 else ".")
                    ),
                    evidence=ev,
                ))
            else:
                detectors.append(DetectorResult(
                    id="l1_crypto_signature",
                    layer=1,
                    name_ru="Криптоподпись thinking.signature",
                    name_en="Anthropic thinking.signature crypto proof",
                    status="warn",
                    weight=1.0,
                    score=0.35,
                    summary_ru=f"Неоднозначный ответ криптоповтора (valid={valid_r.status_code}, tamper={tamper_r.status_code}, forged={forged_r.status_code if forged_r else '—'}).",
                    summary_en=f"Inconclusive crypto replay (valid={valid_r.status_code}, tamper={tamper_r.status_code}, forged={forged_r.status_code if forged_r else '—'}).",
                    evidence=ev,
                ))

    elif profile.thinking_mode == "responses_encrypted" and protocol in ("openai_responses", "openai_chat"):
        # Try OpenAI/xAI Responses encrypted_content tamper proof even if main protocol is openai_chat!
        gen = await client.call_openai_responses({
            "model": model,
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "input": [{"role": "user", "content": math_prompt}],
            "max_output_tokens": 1024,
        })
        _add_usage(gen.usage)
        if gen.status_code == 200 and gen.encrypted_items:
            enc_len = len(str(gen.encrypted_items[0].get("encrypted_content", "")))
            valid_r = await client.call_openai_responses({
                "model": model,
                "store": False,
                "input": [{"role": "user", "content": math_prompt}] + gen.responses_output + [{"role": "user", "content": "Even or odd? One word."}],
                "max_output_tokens": 128,
            })
            _add_usage(valid_r.usage)

            tamp_out = []
            for it in gen.responses_output:
                it2 = dict(it)
                if it2.get("type") == "reasoning" and it2.get("encrypted_content"):
                    it2["encrypted_content"] = _mutate_str_1char(str(it2["encrypted_content"]))
                tamp_out.append(it2)
            tamper_r = await client.call_openai_responses({
                "model": model,
                "store": False,
                "input": [{"role": "user", "content": math_prompt}] + tamp_out + [{"role": "user", "content": "Even or odd? One word."}],
                "max_output_tokens": 128,
            })
            _add_usage(tamper_r.usage)
            ev = {
                "encrypted_content_chars": enc_len,
                "same_valid_status": valid_r.status_code,
                "tamper_1char_status": tamper_r.status_code,
                "tamper_1char_error": tamper_r.error_message,
                "note_tier_scope": "Responses encrypted_content cryptographically proves authentic vendor AEAD verification; specific tier is confirmed jointly via Layers 2-5.",
            }
            if valid_r.status_code == 200 and tamper_r.status_code == 400:
                detectors.append(DetectorResult(
                    id="l1_crypto_signature",
                    layer=1,
                    name_ru="Криптоблок reasoning.encrypted_content",
                    name_en="Responses encrypted_content AEAD proof",
                    status="pass",
                    weight=2.0,
                    score=1.0,
                    summary_ru=f"Зашифрованный блок рассуждений ({enc_len} симв.) подтверждён: валидный повтор принят (200), порча 1 символа отклонена (400).",
                    summary_en=f"Encrypted reasoning block ({enc_len} chars) verified: valid replay accepted (200), 1-char tamper rejected (400).",
                    evidence=ev,
                ))
            elif tamper_r.status_code == 200:
                detectors.append(DetectorResult(
                    id="l1_crypto_signature",
                    layer=1,
                    name_ru="Криптоблок reasoning.encrypted_content",
                    name_en="Responses encrypted_content AEAD proof",
                    status="fail",
                    weight=3.0,
                    score=0.0,
                    summary_ru="Критично: сервер ПРИНЯЛ (HTTP 200) испорченный encrypted_content без проверки подлинности.",
                    summary_en="Critical: endpoint ACCEPTED (HTTP 200) a tampered encrypted_content block without cryptographic verification.",
                    evidence=ev,
                ))
            else:
                detectors.append(DetectorResult(
                    id="l1_crypto_signature",
                    layer=1,
                    name_ru="Криптоблок reasoning.encrypted_content",
                    name_en="Responses encrypted_content AEAD proof",
                    status="warn",
                    weight=0.8,
                    score=0.4,
                    summary_ru=f"Неполная проверка encrypted_content (valid={valid_r.status_code}, tamper={tamper_r.status_code}).",
                    summary_en=f"Inconclusive encrypted_content replay (valid={valid_r.status_code}, tamper={tamper_r.status_code}).",
                    evidence=ev,
                ))
        else:
            detectors.append(DetectorResult(
                id="l1_crypto_signature",
                layer=1,
                name_ru="Криптоблок reasoning.encrypted_content",
                name_en="Responses encrypted_content AEAD proof",
                status="info",
                weight=0.0,
                score=None,
                summary_ru=f"Эндпоинт не вернул encrypted_content на /responses (HTTP {gen.status_code}); проверка продолжена по слоям 2–5.",
                summary_en=f"Endpoint did not return encrypted_content on /responses (HTTP {gen.status_code}); continuing via Layers 2–5.",
                evidence={"responses_status": gen.status_code, "error": gen.error_message},
            ))

    elif profile.family == "gemini" and protocol == "gemini_native":
        gen = await client.call_gemini_native(model, {
            "contents": [{"role": "user", "parts": [{"text": math_prompt}]}],
            "generationConfig": {"maxOutputTokens": 1024, "thinkingConfig": {"includeThoughts": True}},
        })
        _add_usage(gen.usage)
        if gen.status_code == 200 and gen.thought_signatures and gen.full_content_blocks:
            valid_r = await client.call_gemini_native(model, {
                "contents": [
                    {"role": "user", "parts": [{"text": math_prompt}]},
                    {"role": "model", "parts": gen.full_content_blocks},
                    {"role": "user", "parts": [{"text": "Even or odd? One word."}]},
                ],
                "generationConfig": {"maxOutputTokens": 256, "thinkingConfig": {"includeThoughts": True}},
            })
            _add_usage(valid_r.usage)

            tamp_parts = []
            for p in gen.full_content_blocks:
                p2 = dict(p)
                if p2.get("thoughtSignature"):
                    p2["thoughtSignature"] = _mutate_b64_1byte(str(p2["thoughtSignature"]))
                tamp_parts.append(p2)
            tamper_r = await client.call_gemini_native(model, {
                "contents": [
                    {"role": "user", "parts": [{"text": math_prompt}]},
                    {"role": "model", "parts": tamp_parts},
                    {"role": "user", "parts": [{"text": "Even or odd? One word."}]},
                ],
                "generationConfig": {"maxOutputTokens": 256, "thinkingConfig": {"includeThoughts": True}},
            })
            _add_usage(tamper_r.usage)
            ev = {
                "count": len(gen.thought_signatures),
                "sig_len": len(gen.thought_signatures[0]),
                "same_valid_status": valid_r.status_code,
                "tamper_1byte_status": tamper_r.status_code,
                "tamper_1byte_error": tamper_r.error_message,
            }
            if valid_r.status_code == 200 and tamper_r.status_code == 400:
                detectors.append(DetectorResult(
                    id="l1_crypto_signature",
                    layer=1,
                    name_ru="Подпись thoughtSignature Gemini",
                    name_en="Gemini thoughtSignature crypto proof",
                    status="pass",
                    weight=1.6,
                    score=1.0,
                    summary_ru=f"Подпись thoughtSignature ({len(gen.thought_signatures[0])} симв.) подтверждена: валидный повтор 200, порча 1 байта отклонена (400).",
                    summary_en=f"Gemini thoughtSignature ({len(gen.thought_signatures[0])} chars) verified: valid replay 200, 1-byte tamper rejected (400).",
                    evidence=ev,
                ))
            else:
                detectors.append(DetectorResult(
                    id="l1_crypto_signature",
                    layer=1,
                    name_ru="Подпись thoughtSignature Gemini",
                    name_en="Gemini thoughtSignature crypto proof",
                    status="info",
                    weight=0.0,
                    score=None,
                    summary_ru=f"Получен thoughtSignature ({len(gen.thought_signatures[0])} симв.), но строгий отказ при порче не подтверждён (valid={valid_r.status_code}, tamper={tamper_r.status_code}); вердикт опирается на слои 2–5.",
                    summary_en=f"Received thoughtSignature ({len(gen.thought_signatures[0])} chars), but tamper rejection was not enforced (valid={valid_r.status_code}, tamper={tamper_r.status_code}); relying on Layers 2–5.",
                    evidence=ev,
                ))
        else:
            detectors.append(DetectorResult(
                id="l1_crypto_signature",
                layer=1,
                name_ru="Подпись thoughtSignature Gemini",
                name_en="Gemini thoughtSignature crypto proof",
                status="info",
                weight=0.0,
                score=None,
                summary_ru="Нативный thoughtSignature не возвращён в этом канале; проверка опирается на токенизатор, кеш и отпечаток.",
                summary_en="No native thoughtSignature returned on this channel; relying on tokenizer, cache, and behavioral layers.",
                evidence={"status": gen.status_code},
            ))
    else:
        detectors.append(DetectorResult(
            id="l1_crypto_signature",
            layer=1,
            name_ru="Криптоподпись рассуждений",
            name_en="Reasoning cryptographic signature",
            status="info",
            weight=0.0,
            score=None,
            summary_ru=f"Для {profile.family} по протоколу {protocol} публичная криптоподпись не предусмотрена; подлинность проверяется слоями 2–6.",
            summary_en=f"No public reasoning signature scheme for {profile.family} over {protocol}; authenticity verified via Layers 2–6.",
            evidence={"family": profile.family, "protocol": protocol},
        ))

    return detectors, info_notices, usage_acc
