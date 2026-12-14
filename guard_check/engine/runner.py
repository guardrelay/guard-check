"""Async orchestrator running all 6 layers with live SSE event emission and zero key persistence."""
from __future__ import annotations

import hashlib
import secrets
import time
from typing import Any, AsyncIterator

from guard_check.config import ServerConfig
from guard_check.engine.layer1_crypto import run_layer1_crypto_and_protocol
from guard_check.engine.layer2_tokenizer import run_layer2_tokenizer_and_billing
from guard_check.engine.layer3_capabilities import run_layer3_capabilities
from guard_check.engine.layer4_fingerprint import run_layer4_fingerprint
from guard_check.engine.layer5_streaming import run_layer5_streaming
from guard_check.engine.layer6_visual import run_layer6_visual_test
from guard_check.engine.scorer import aggregate_layers, compute_verdict
from guard_check.models.catalog import canonicalize_model_name, get_model_profile
from guard_check.models.schemas import (
    CandidateMatch,
    CheckReport,
    CheckRequest,
    DetectorResult,
    StreamMetrics,
    VisualArtifact,
    VisualRequest,
)
from guard_check.protocols.client import UniversalAPIClient
from guard_check.security.redact import redact_secrets
from guard_check.security.ssrf import SSRFBlockedError
from guard_check.storage.db import ReportStore


def _make_report_id() -> str:
    # Strictly hex >= 12 (16 lowercase hex chars = 64 bits entropy)
    return secrets.token_hex(8)


def _hash_host(host: str) -> str:
    return hashlib.sha256(host.lower().encode("utf-8")).hexdigest()[:16]


async def run_check_stream(
    req: CheckRequest,
    config: ServerConfig,
    store: ReportStore,
) -> AsyncIterator[dict[str, Any]]:
    """Execute a full/quick/visual check, yielding live SSE progress dictionaries."""
    t_start = time.perf_counter()
    report_id = _make_report_id()
    profile = get_model_profile(req.model)
    canon_model = canonicalize_model_name(req.model)

    yield {
        "event": "started",
        "data": {
            "report_id": report_id,
            "requested_model": req.model,
            "canonical_model": canon_model,
            "family": profile.family,
            "mode": req.mode,
        },
    }

    try:
        client = UniversalAPIClient(
            req.base_url,
            req.api_key,
            deny_cidrs=config.deny_cidrs,
            allow_insecure_local_test=config.allow_insecure_local_test,
        )
    except SSRFBlockedError as exc:
        yield {
            "event": "error",
            "data": {
                "code": "ssrf_blocked",
                "message_ru": f"Адрес заблокирован политикой безопасности: {exc}",
                "message_en": f"Target address blocked by security policy: {exc}",
            },
        }
        return

    host = client.host
    host_hash = _hash_host(host)
    host_display = host if req.reveal_host else None

    all_detectors: list[DetectorResult] = []
    all_info: list[dict[str, str]] = []
    candidates: list[CandidateMatch] = []
    stream_metrics = StreamMetrics()
    visual_artifacts: list[VisualArtifact] = []
    sandbox_htmls: dict[str, str] = {}
    usage_totals = {"input_tokens": 0, "output_tokens": 0}

    def _add_u(u: dict[str, int]) -> None:
        usage_totals["input_tokens"] += int(u.get("input_tokens") or 0)
        usage_totals["output_tokens"] += int(u.get("output_tokens") or 0)

    try:
        async with client:
            # Step 0: Protocol detection & live connectivity check
            yield {"event": "stage", "data": {"layer": 0, "percent": 8, "status": "running", "label_ru": "Определение протокола и связи", "label_en": "Detecting protocol & connectivity"}}
            protocol, probe = await client.detect_protocol(req.model, req.protocol)

            if probe.status_code != 200:
                err_clean = redact_secrets(probe.error_message or f"HTTP {probe.status_code}", req.api_key)
                duration = round(time.perf_counter() - t_start, 2)
                report = CheckReport(
                    report_id=report_id,
                    created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    status="connection_error",
                    confidence=100.0,
                    overall_score=None,
                    requested_model=req.model,
                    canonical_model=canon_model,
                    detected_family="unknown",
                    claimed_family=profile.family,
                    model_echo=probe.model_echo,
                    protocol_used=protocol,
                    mode=req.mode,
                    host_revealed=req.reveal_host,
                    target_host_display=host_display,
                    target_host_hash=host_hash,
                    headline_ru=f"Ошибка подключения (HTTP {probe.status_code or 'сети'})",
                    headline_en=f"Connection error (HTTP {probe.status_code or 'network'})",
                    verdict_reason_ru=f"Не удалось получить ответ от эндпоинта: {err_clean}",
                    verdict_reason_en=f"Endpoint did not return a valid response: {err_clean}",
                    duration_sec=duration,
                    lang=req.lang,
                )
                if req.save_report:
                    store.save_report(report, sandbox_htmls={}, raw_host_for_stats=host)
                yield {"event": "report_ready", "data": report.model_dump()}
                return

            _add_u({
                "input_tokens": int(probe.usage.get("input_tokens") or probe.usage.get("prompt_tokens") or 0),
                "output_tokens": int(probe.usage.get("output_tokens") or probe.usage.get("completion_tokens") or 0),
            })

            def _add_info_unique(notice: dict[str, str]) -> None:
                if not any(n.get("code") == notice.get("code") for n in all_info):
                    all_info.append(notice)

            if client.protocol_fallback_info:
                fb = client.protocol_fallback_info
                ns = fb.get("native_status")
                status_note_ru = f" (HTTP {ns})" if ns else ""
                status_note_en = f" (HTTP {ns})" if ns else ""
                _add_info_unique({
                    "code": "protocol_fallback",
                    "ru": (
                        f"Родной протокол {fb.get('native_protocol')} временно не ответил{status_note_ru}, "
                        f"поэтому проверка переключилась на {fb.get('used_protocol')}. "
                        "Криптоподпись и прямой счётчик токенов в запасном режиме могут быть недоступны — повторите проверку через минуту."
                    ),
                    "en": (
                        f"Native protocol {fb.get('native_protocol')} did not respond{status_note_en}, "
                        f"so verification switched to {fb.get('used_protocol')}. "
                        "Signature and direct token-counter checks may not be available in fallback mode — retry in a minute."
                    ),
                })

            selected_visuals = req.resolved_visual_tests()

            # Visual-only quick run
            if req.mode == "visual":
                vis_list = selected_visuals or ["pelican"]
                for idx_v, tk in enumerate(vis_list):
                    pct_v = min(92, 20 + int((idx_v / max(1, len(vis_list))) * 70))
                    yield {"event": "stage", "data": {"layer": 6, "percent": pct_v, "status": "running", "label_ru": f"Визуальный тест ({idx_v + 1}/{len(vis_list)})", "label_en": f"Visual test ({idx_v + 1}/{len(vis_list)})"}}
                    det, art, s_html, u6 = await run_layer6_visual_test(client, protocol, req.model, profile, tk, report_id)
                    _add_u(u6)
                    all_detectors.append(det)
                    visual_artifacts.append(art)
                    if s_html:
                        sandbox_htmls[tk] = s_html
                    yield {"event": "detector", "data": det.model_dump()}
                layers = aggregate_layers(all_detectors)
                duration = round(time.perf_counter() - t_start, 2)
                cost = round(
                    (usage_totals["input_tokens"] / 1e6) * profile.price_in_per_1m
                    + (usage_totals["output_tokens"] / 1e6) * profile.price_out_per_1m,
                    5,
                )
                passed_v = sum(1 for d in all_detectors if d.status == "pass")
                titles_ru = ", ".join(a.title_ru for a in visual_artifacts)
                titles_en = ", ".join(a.title_en for a in visual_artifacts)
                report = CheckReport(
                    report_id=report_id,
                    created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    status="incomplete",
                    confidence=60.0 if passed_v == len(all_detectors) else 35.0,
                    overall_score=round(passed_v / max(1, len(all_detectors)) * 100.0, 1),
                    requested_model=req.model,
                    canonical_model=canon_model,
                    detected_family=profile.family,
                    claimed_family=profile.family,
                    model_echo=probe.model_echo,
                    protocol_used=protocol,
                    mode="visual",
                    host_revealed=req.reveal_host,
                    target_host_display=host_display,
                    target_host_hash=host_hash,
                    headline_ru=f"Визуальный тест завершён ({titles_ru})",
                    headline_en=f"Visual test completed ({titles_en})",
                    verdict_reason_ru="Выполнены визуальные тесты (для полного вердикта подлинности запустите Быструю или Полную проверку).",
                    verdict_reason_en="Visual tests completed (run Quick or Full verification for a complete authenticity verdict).",
                    info_notices=all_info,
                    layers=layers,
                    visual_artifacts=visual_artifacts,
                    usage_totals=usage_totals,
                    estimated_cost_usd=cost,
                    duration_sec=duration,
                    lang=req.lang,
                )
                if req.save_report:
                    store.save_report(report, sandbox_htmls=sandbox_htmls, raw_host_for_stats=host)
                yield {"event": "report_ready", "data": report.model_dump()}
                return

            # Optional cross-account Anthropic verifier client (budget reserved lazily ONLY on actual cache miss!)
            verifier_client: UniversalAPIClient | None = None
            reserved_verifier_row: int | None = None
            if (
                config.anthropic_verifier_key
                and profile.family == "claude"
                and protocol == "anthropic_messages"
                and not store.is_paused()
            ):
                verifier_client = UniversalAPIClient(
                    "https://api.anthropic.com",
                    config.anthropic_verifier_key,
                    deny_cidrs=(),
                    allow_insecure_local_test=False,
                )

            def _vcache(op: str, key: str, val: Any = None, actual_cost: float = 0.002) -> Any:
                nonlocal reserved_verifier_row
                if op == "get":
                    return store.get_verifier_cache(key)
                if op == "reserve":
                    reserved_verifier_row = store.try_reserve_verifier_slot(
                        config.verifier_daily_budget_usd,
                        config.verifier_hourly_limit,
                        est_cost_usd=0.002,
                    )
                    return reserved_verifier_row is not None
                store.set_verifier_cache(key, val)
                if reserved_verifier_row is not None:
                    store.update_verifier_spend(reserved_verifier_row, actual_cost)
                else:
                    store.record_verifier_spend(actual_cost)
                return None

            try:
                # Layer 1: Crypto & Protocol
                yield {"event": "stage", "data": {"layer": 1, "percent": 18, "status": "running", "label_ru": "Слой 1 · Криптоподпись и протокол", "label_en": "Layer 1 · Crypto & protocol"}}
                d1, info1, u1 = await run_layer1_crypto_and_protocol(
                    client, protocol, req.model, profile, probe,
                    mode=req.mode, verifier_client=verifier_client, verifier_cache_fn=_vcache,
                )
                all_detectors.extend(d1)
                all_info.extend(info1)
                _add_u(u1)
                for d in d1:
                    yield {"event": "detector", "data": d.model_dump()}

                # Layer 2: Differential Tokenizer & Billing
                yield {"event": "stage", "data": {"layer": 2, "percent": 35, "status": "running", "label_ru": "Слой 2 · Токенизатор и биллинг", "label_en": "Layer 2 · Tokenizer & billing"}}
                d2, info2, u2 = await run_layer2_tokenizer_and_billing(client, protocol, req.model, profile, mode=req.mode)
                all_detectors.extend(d2)
                for n2 in info2:
                    _add_info_unique(n2)
                _add_u(u2)
                for d in d2:
                    yield {"event": "detector", "data": d.model_dump()}

                matched_tok_fam: str | None = None
                tok_det = next((d for d in d2 if d.id == "l2_tokenizer_matrix"), None)
                if tok_det and isinstance(tok_det.evidence, dict):
                    bm = tok_det.evidence.get("best_match") or {}
                    if bm.get("tokenizer") and float(bm.get("mean_rel_err", 1.0)) <= 0.16:
                        matched_tok_fam = str(bm["tokenizer"])

                # Layer 3: Capabilities, Caching, Vision, Optional Long Context
                yield {"event": "stage", "data": {"layer": 3, "percent": 55, "status": "running", "label_ru": "Слой 3 · Кеш, инструменты и Vision", "label_en": "Layer 3 · Cache, tools & Vision"}}
                d3, u3 = await run_layer3_capabilities(
                    client, protocol, req.model, profile,
                    mode=req.mode, include_long_context=req.include_long_context,
                )
                all_detectors.extend(d3)
                if any((d.evidence or {}).get("safety_refusal") is True for d in d3):
                    _add_info_unique({
                        "code": "upstream_safety_filter",
                        "ru": "Автоматический фильтр безопасности поставщика отклонил длинный тестовый текст в одной из проб. Это особенность модерации провайдера, а не признак подмены модели — при повторе проба обычно проходит.",
                        "en": "The upstream provider's automatic safety filter declined a long calibration text in one probe. This is a provider moderation artifact rather than a sign of model substitution — retrying usually succeeds.",
                    })
                if any((d.evidence or {}).get("rate_limited") is True for d in d3):
                    _add_info_unique({
                        "code": "upstream_rate_limit",
                        "ru": "Во время проверки сервер временно ограничил частоту запросов (HTTP 429), поэтому часть проб не получила ответа. Это не признак подмены модели — повторите проверку чуть позже.",
                        "en": "The endpoint temporarily rate-limited requests (HTTP 429) during verification, leaving some probes without a reading. This is not a sign of model substitution — retry shortly.",
                    })
                _add_u(u3)
                for d in d3:
                    yield {"event": "detector", "data": d.model_dump()}

                # Layer 4: Dubias + Relaycheck + Conditional Logprobs
                yield {"event": "stage", "data": {"layer": 4, "percent": 74, "status": "running", "label_ru": "Слой 4 · Статистический отпечаток весов", "label_en": "Layer 4 · Statistical fingerprint"}}
                d4, candidates, u4 = await run_layer4_fingerprint(
                    client, protocol, req.model, profile,
                    mode=req.mode, matched_tokenizer_family=matched_tok_fam,
                )
                all_detectors.extend(d4)
                _add_u(u4)
                for d in d4:
                    yield {"event": "detector", "data": d.model_dump()}

                # Layer 5: SSE Timing Physics
                yield {"event": "stage", "data": {"layer": 5, "percent": 88, "status": "running", "label_ru": "Слой 5 · Физика потока и скорость", "label_en": "Layer 5 · Streaming physics"}}
                d5, stream_metrics, u5 = await run_layer5_streaming(client, protocol, req.model, profile)
                all_detectors.extend(d5)
                _add_u(u5)
                for d in d5:
                    yield {"event": "detector", "data": d.model_dump()}

                # Layer 6: Visual test(s) (in full mode when selected)
                if req.mode == "full" and selected_visuals:
                    for idx_v, tk in enumerate(selected_visuals):
                        pct_v = min(98, 92 + idx_v * 2)
                        yield {"event": "stage", "data": {"layer": 6, "percent": pct_v, "status": "running", "label_ru": f"Слой 6 · Визуальный тест ({idx_v + 1}/{len(selected_visuals)})", "label_en": f"Layer 6 · Visual test ({idx_v + 1}/{len(selected_visuals)})"}}
                        d6, art6, s_html, u6 = await run_layer6_visual_test(client, protocol, req.model, profile, tk, report_id)
                        all_detectors.append(d6)
                        visual_artifacts.append(art6)
                        if s_html:
                            sandbox_htmls[tk] = s_html
                        _add_u(u6)
                        yield {"event": "detector", "data": d6.model_dump()}
            finally:
                if verifier_client is not None:
                    await verifier_client.aclose()
    except SSRFBlockedError as exc:
        yield {
            "event": "error",
            "data": {
                "code": "ssrf_blocked",
                "message_ru": f"Адрес заблокирован политикой безопасности: {exc}",
                "message_en": f"Target address blocked by security policy: {exc}",
            },
        }
        return

    layers = aggregate_layers(all_detectors)
    status, conf, overall, det_fam, hl_ru, hl_en, rsn_ru, rsn_en = compute_verdict(
        all_detectors, canon_model, profile.family, candidates,
    )
    duration = round(time.perf_counter() - t_start, 2)
    cost = round(
        (usage_totals["input_tokens"] / 1e6) * profile.price_in_per_1m
        + (usage_totals["output_tokens"] / 1e6) * profile.price_out_per_1m,
        5,
    )

    report = CheckReport(
        report_id=report_id,
        created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        status=status,
        confidence=conf,
        overall_score=overall,
        requested_model=req.model,
        canonical_model=canon_model,
        detected_family=det_fam,
        claimed_family=profile.family,
        model_echo=probe.model_echo,
        protocol_used=protocol,
        mode=req.mode,
        host_revealed=req.reveal_host,
        target_host_display=host_display,
        target_host_hash=host_hash,
        headline_ru=hl_ru,
        headline_en=hl_en,
        verdict_reason_ru=rsn_ru,
        verdict_reason_en=rsn_en,
        info_notices=all_info,
        layers=layers,
        candidate_ranking=candidates[:6],
        stream_metrics=stream_metrics,
        visual_artifacts=visual_artifacts,
        usage_totals=usage_totals,
        estimated_cost_usd=cost,
        duration_sec=duration,
        lang=req.lang,
    )
    if req.save_report:
        store.save_report(report, sandbox_htmls=sandbox_htmls, raw_host_for_stats=host)

    yield {"event": "report_ready", "data": report.model_dump()}


async def run_check_sync(req: CheckRequest, config: ServerConfig, store: ReportStore) -> CheckReport:
    final: CheckReport | None = None
    err: str | None = None
    async for ev in run_check_stream(req, config, store):
        if ev["event"] == "report_ready":
            final = CheckReport.model_validate(ev["data"])
        elif ev["event"] == "error":
            err = ev["data"].get("message_en") or "Check failed"
    if final is None:
        raise ValueError(err or "Check produced no report")
    return final
