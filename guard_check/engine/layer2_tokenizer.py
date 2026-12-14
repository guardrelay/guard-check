"""Layer 2 — Differential 16-Probe Tokenizer Identification, Billing Audit, and Neutral Prefix Detection.

Key engineering property (verified against live wrappers & official APIs):
- Computes differential deltas `(tokens(base + K*probe) - tokens(base)) / K` on a neutral
  encyclopedic base (>= 3,200 tokens), making the tokenizer signature 100% immune to any
  fixed system wrapper or CLI harness overhead!
- Also queries `/v1/messages/count_tokens` directly on Anthropic Messages endpoints.
- Detects proxy system prefix cleanly as neutral `INFO` (never a false red verdict!).
- Cross-checks streaming vs non-streaming usage parity.
"""
from __future__ import annotations

import asyncio
import math
from typing import Any

from guard_check.models.catalog import ModelProfile, load_baselines
from guard_check.models.schemas import DetectorResult
from guard_check.protocols.client import UniversalAPIClient


TOKENIZER_PROBES: dict[str, str] = {
    "en_prose": "The quick brown fox jumps calmly over thirteen weathered granite stepping stones.",
    "ru_cyrillic": "Сверхпроводящие резонаторы стабильно работают при криогенных температурах в вакууме.",
    "cjk_mixed": "光学プリズムによる分光実験と高精度な波長測定装置の研究記録です。",
    "arabic": "تعتمد القياسات البصرية الدقيقة على استقرار درجة الحرارة ومعايرة العدسات الزجاجية.",
    "emoji_zwj": "🔬🧪🧭⚙️🛰️👨‍👩‍👧‍👦🏳️‍🌈✨",
    "digits_12": "123456789012 987654321098 409612345678",
    "python_code": "def bisect_left(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr)\n    return lo",
    "json_compact": '{"protocol":"v2","weights":[0.125,0.25,0.625],"flags":{"strict":true,"cache":false}}',
    "whitespace_tabs": "    \t\t  \n    \t   col_a\t\tcol_b    \n",
    "punct_symbols": "=> !== === :: -> %>% /**/ && || ?? ::=",
    "math_unicode": "∑_{i=1}^{n} √(x_i² + y_i²) ≤ π · Δλ / 2",
    "url_uuid": "https://example.org/api/v2/items/550e8400-e29b-41d4-a716-446655440000?mode=full&lang=ru",
    "contractions": "won't shouldn't've y'all'd've o'clock rock'n'roll",
    "camel_snake": "HttpConnectionPoolManager get_cached_token_delta_v2 XMLHttpRequestParser",
    "rare_latin": "antidisestablishmentarianism floccinaucinihilipilification pseudopseudohypoparathyroidism",
    "base64_chunk": "YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXowMTIzNDU2Nzg5+/==",
}

QUICK_PROBES = ("en_prose", "ru_cyrillic", "cjk_mixed", "arabic", "emoji_zwj", "digits_12", "camel_snake", "python_code")

# ~150-token neutral 2-paragraph prompt for stream vs non-stream billing parity
# (eliminates ±5-8 token boundary jitter on 1-token "hi" while reliably catching >=15% inflation).
BILLING_PARITY_PROMPT = (
    "Botanical observatories in temperate valleys maintain long-term phenological records tracking first leaf "
    "emergence, flowering intervals, and autumn senescence across oak, birch, and maple woodlands. Consistent "
    "field logs help climatologists compare seasonal onset dates across decades without changing instrument "
    "calibration standards or observation plots.\n\n"
    "Similarly, coastal tide gauges pair stilling wells with acoustic rangefinders so harbor engineers can "
    "separate astronomical spring tides from barometric storm surges. When station records are archived in "
    "standardized hourly intervals, hydrographers can validate regional elevation datums and monitor gradual "
    "shoreline shifts. Reply with the single word OK."
)


def make_neutral_base(target_chars: int = 14800) -> str:
    """Neutral encyclopedic prose (~3,300+ tokens) safe across all safety filters."""
    paras = [
        "Coastal lighthouses along northern maritime routes combined dressed granite masonry with cast-iron lantern rooms and precision catadioptric Fresnel glass lenses.",
        "Alpine meadow surveys document elevation bands where sedges, dwarf willows, and saxifrages adapt to short summers and thin limestone mineral soils.",
        "Nineteenth-century hydrographers compiled tidal forecasts by correlating lunar transits with barometric logs using brass harmonic tide-predicting machines.",
        "Traditional ceramic glaze chemistry balances silica glass formers, alumina stabilizers, and alkaline earth fluxes across controlled reduction and oxidation kilns.",
        "Climatological stations in temperate river basins record diurnal temperature range, evaporation pan losses, and winter snowpack water equivalent.",
        "Precision mechanical horology relies on temperature-compensated balance wheels, synthetic ruby pallet jewels, and isochronous Elinvar alloy hairsprings.",
    ]
    out: list[str] = []
    i = 0
    n = 0
    while n < target_chars:
        p = f"Paragraph {i + 1}. " + paras[i % len(paras)]
        out.append(p)
        n += len(p) + 2
        i += 1
    return "\n\n".join(out)


def _extract_input_tokens(usage: dict[str, Any]) -> int | None:
    if not isinstance(usage, dict):
        return None
    val = usage.get("input_tokens")
    if val is None:
        val = usage.get("prompt_tokens")
    if val is None:
        return None
    # On Anthropic, total input = input_tokens + cache_creation + cache_read
    extra = int(usage.get("cache_creation_input_tokens") or 0) + int(usage.get("cache_read_input_tokens") or 0)
    return int(val) + extra


def match_tokenizer_vector(measured: dict[str, float], baselines_tok: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for tok_name, ref_vec in baselines_tok.items():
        common = [k for k in measured if k in ref_vec and not k.startswith("_")]
        if len(common) < 4:
            continue
        # Normalized mean absolute relative error + L1 error; drop at most 1 massive
        # single-request wrapper spike (>= 25 tok/probe AND >= 150% rel error) when >= 12 probes exist.
        per_probe = [
            (abs(measured[k] - ref_vec[k]) / max(ref_vec[k], 1.0), abs(measured[k] - ref_vec[k]))
            for k in common
        ]
        if len(per_probe) >= 12:
            per_probe.sort(key=lambda x: x[0])
            worst_rel, worst_abs = per_probe[-1]
            if worst_rel >= 1.5 and worst_abs >= 25.0:
                per_probe = per_probe[:-1]
        l1 = sum(x[1] for x in per_probe) / len(per_probe)
        rel = sum(x[0] for x in per_probe) / len(per_probe)
        sim = max(0.0, round(1.0 - min(1.0, rel * 2.2), 4))
        ranked.append({
            "tokenizer": tok_name,
            "mean_l1": round(l1, 2),
            "mean_rel_err": round(rel, 4),
            "similarity": sim,
            "probes_compared": len(per_probe),
        })
    ranked.sort(key=lambda x: (x["mean_rel_err"], x["mean_l1"]))
    return ranked


async def run_layer2_tokenizer_and_billing(
    client: UniversalAPIClient,
    protocol: str,
    model: str,
    profile: ModelProfile,
    *,
    mode: str = "full",
) -> tuple[list[DetectorResult], list[dict[str, str]], dict[str, int]]:
    detectors: list[DetectorResult] = []
    info_notices: list[dict[str, str]] = []
    usage_acc = {"input_tokens": 0, "output_tokens": 0}
    baselines = load_baselines().get("tokenizers", {})

    probe_keys = list(TOKENIZER_PROBES.keys()) if mode == "full" else list(QUICK_PROBES)
    measured: dict[str, float] = {}
    method_used = "differential_usage"
    k_reps = 10

    # 1. Try direct /v1/messages/count_tokens on Anthropic (exact & free!)
    used_count_tokens = False
    if protocol == "anthropic_messages":
        st0, bt, _ = await client.count_tokens_anthropic({"model": model, "messages": [{"role": "user", "content": "x"}]})
        if st0 == 200 and bt is not None:
            sem = asyncio.Semaphore(4)

            async def _cnt(pk: str) -> tuple[str, float | None]:
                async with sem:
                    st, t, _ = await client.count_tokens_anthropic({
                        "model": model,
                        "messages": [{"role": "user", "content": "x\n" + (TOKENIZER_PROBES[pk] + "\n") * k_reps}],
                    })
                    if st == 200 and t is not None:
                        return pk, round((t - bt) / float(k_reps), 2)
                    return pk, None

            pairs = await asyncio.gather(*(_cnt(pk) for pk in probe_keys))
            for pk, val in pairs:
                if val is not None and val > 0:
                    measured[pk] = val
            if len(measured) >= 5:
                used_count_tokens = True
                method_used = "anthropic_count_tokens"

    # 2. Universal differential measurement on neutral base >= 3,200 tokens (works on ANY protocol/wrapper!)
    send_fn = getattr(client, "send_simple_with_retry", client.send_simple)
    safety_refusals = 0
    rate_limits = 0

    def _is_l2_safety(status: int, err: str | None) -> bool:
        if status not in (400, 403):
            return False
        low = (err or "").lower()
        return any(k in low for k in ("cyber_refusal", "usage policy", "safety", "content_policy", "policy_refusal", "отклонил запрос"))

    if not used_count_tokens:
        base_txt = make_neutral_base(14800)
        needs_reasoning_headroom = profile.thinking_mode != "none" and profile.family != "glm"
        mt = max(256, profile.min_output_headroom // 4) if needs_reasoning_headroom else 16
        extra_call = {"thinking": {"type": "disabled"}} if profile.family == "glm" else None
        r_base = await send_fn(protocol, model, base_txt + "\nReply OK.", max_tokens=mt, extra=extra_call)
        if r_base.status_code == 429:
            rate_limits += 1
        elif _is_l2_safety(r_base.status_code, r_base.error_message):
            safety_refusals += 1
        b_tok = _extract_input_tokens(r_base.usage)
        if r_base.status_code == 200 and b_tok is not None and b_tok > 0:
            usage_acc["input_tokens"] += b_tok
            usage_acc["output_tokens"] += int(r_base.usage.get("output_tokens") or r_base.usage.get("completion_tokens") or 0)
            sem = asyncio.Semaphore(2)

            async def _diff(pk: str) -> tuple[str, float | None, str | None]:
                async with sem:
                    rp = await send_fn(
                        protocol,
                        model,
                        base_txt + "\n" + (TOKENIZER_PROBES[pk] + "\n") * k_reps + "Reply OK.",
                        max_tokens=mt,
                        extra=extra_call,
                    )
                    pt = _extract_input_tokens(rp.usage)
                    if rp.status_code == 200 and pt is not None:
                        usage_acc["input_tokens"] += pt
                        usage_acc["output_tokens"] += int(rp.usage.get("output_tokens") or rp.usage.get("completion_tokens") or 0)
                        delta = round((pt - b_tok) / float(k_reps), 2)
                        if delta > 0:
                            return pk, delta, None
                    if rp.status_code == 429:
                        return pk, None, "rate_limit"
                    if _is_l2_safety(rp.status_code, rp.error_message):
                        return pk, None, "safety"
                    return pk, None, None

            pairs = await asyncio.gather(*(_diff(pk) for pk in probe_keys))
            for pk, val, reason in pairs:
                if val is not None:
                    measured[pk] = val
                elif reason == "rate_limit":
                    rate_limits += 1
                elif reason == "safety":
                    safety_refusals += 1

    # Evaluate measured tokenizer vector against official baseline centroids
    if len(measured) < 4 or not baselines:
        if safety_refusals > 0:
            info_notices.append({
                "code": "upstream_safety_filter",
                "ru": "Автоматический фильтр безопасности поставщика отклонил длинный тестовый текст в одной из проб. Это особенность модерации провайдера, а не признак подмены модели — при повторе проба обычно проходит.",
                "en": "The upstream provider's automatic safety filter declined a long calibration text in one probe. This is a provider moderation artifact rather than a sign of model substitution — retrying usually succeeds.",
            })
        if rate_limits > 0:
            info_notices.append({
                "code": "upstream_rate_limit",
                "ru": "Во время проверки сервер временно ограничил частоту запросов (HTTP 429), поэтому часть проб не получила ответа. Это не признак подмены модели — повторите проверку чуть позже.",
                "en": "The endpoint temporarily rate-limited requests (HTTP 429) during verification, leaving some probes without a reading. This is not a sign of model substitution — retry shortly.",
            })
        if safety_refusals > 0:
            sum_ru = f"Фильтр безопасности поставщика отклонил часть длинных проб счётчика токенов ({len(measured)} из {len(probe_keys)}) — это не признак подмены модели."
            sum_en = f"Upstream safety filter declined part of the tokenizer probes ({len(measured)}/{len(probe_keys)}) — not a sign of model substitution."
        elif rate_limits > 0:
            sum_ru = f"Часть проб счётчика токенов не прошла из-за временного ограничения 429 ({len(measured)} из {len(probe_keys)})."
            sum_en = f"Part of the tokenizer probes hit temporary HTTP 429 rate limits ({len(measured)}/{len(probe_keys)})."
        else:
            sum_ru = f"Недостаточно данных счётчика токенов ({len(measured)} из {len(probe_keys)} проб)."
            sum_en = f"Insufficient token counter readings ({len(measured)}/{len(probe_keys)} probes)."
        detectors.append(DetectorResult(
            id="l2_tokenizer_matrix",
            layer=2,
            name_ru="Матрица токенизатора (16 проб)",
            name_en="Differential tokenizer matrix",
            status="warn",
            weight=1.0,
            score=None,
            summary_ru=sum_ru,
            summary_en=sum_en,
            evidence={
                "method": method_used,
                "measured": measured,
                "safety_refusals": safety_refusals,
                "rate_limits": rate_limits,
            },
        ))
    else:
        ranked = match_tokenizer_vector(measured, baselines)
        best = ranked[0] if ranked else None
        expected_tok = profile.tokenizer_family
        expected_row = next((r for r in ranked if r["tokenizer"] == expected_tok), None)

        # Vendor-family mapping for tokenizer groups
        def _tok_vendor(tname: str) -> str:
            if tname.startswith("anthropic"):
                return "claude"
            if tname.startswith("openai"):
                return "openai"
            if tname.startswith("xai"):
                return "grok"
            if tname.startswith("zai"):
                return "glm"
            if tname.startswith("google"):
                return "gemini"
            if tname.startswith("moonshot"):
                return "kimi"
            if tname.startswith("meta"):
                return "muse"
            return tname

        ev = {
            "method": method_used,
            "expected_tokenizer": expected_tok,
            "best_match": best,
            "expected_match": expected_row,
            "top_candidates": ranked[:4],
            "measured_vector": measured,
        }

        # Check clear foreign/wrong-generation tokenizer victory BEFORE granting PASS,
        # because close pairs (`openai_o200k` vs `meta_muse` = 4.95% / 5.61% err, `openai_o200k` vs `moonshot_kimi` = 7.33%)
        # sit below 0.08 yet separate cleanly (0.00% vs >=4.95%, L1 <= 0.8 vs >= 1.2) on Cyrillic/CJK/Arabic probes!
        clear_other_match = (
            best is not None
            and expected_row is not None
            and best["tokenizer"] != expected_tok
            and best["mean_rel_err"] <= 0.12
            and (
                (best["mean_rel_err"] + 0.08 < expected_row["mean_rel_err"])
                or (
                    best["mean_rel_err"] <= 0.035
                    and (expected_row["mean_rel_err"] - best["mean_rel_err"]) >= 0.032
                    and best["mean_l1"] <= 0.6
                    and expected_row["mean_l1"] >= 0.9
                )
            )
        )

        if expected_tok == "unknown" or expected_row is None:
            detectors.append(DetectorResult(
                id="l2_tokenizer_matrix",
                layer=2,
                name_ru="Матрица токенизатора (16 проб)",
                name_en="Differential tokenizer matrix",
                status="info",
                weight=0.0,
                score=None,
                summary_ru=f"Ближайший токенизатор: {best['tokenizer']} (сходство {round(best['similarity']*100)}%).",
                summary_en=f"Closest tokenizer: {best['tokenizer']} ({round(best['similarity']*100)}% similarity).",
                evidence=ev,
            ))
        elif clear_other_match and _tok_vendor(best["tokenizer"]) != _tok_vendor(expected_tok):
            detectors.append(DetectorResult(
                id="l2_tokenizer_matrix",
                layer=2,
                name_ru="Матрица токенизатора (16 проб)",
                name_en="Differential tokenizer matrix",
                status="fail",
                weight=3.0,
                score=0.0,
                summary_ru=(
                    f"Конфликт токенизатора: ожидался {expected_tok} (ошибка {round(expected_row['mean_rel_err']*100, 1)}%), "
                    f"но профиль соответствует {best['tokenizer']} (ошибка {round(best['mean_rel_err']*100, 1)}%)."
                ),
                summary_en=(
                    f"Tokenizer vendor conflict: expected {expected_tok} (err {round(expected_row['mean_rel_err']*100, 1)}%), "
                    f"but readings match {best['tokenizer']} (err {round(best['mean_rel_err']*100, 1)}%)."
                ),
                evidence=ev,
            ))
        elif clear_other_match and _tok_vendor(best["tokenizer"]) == _tok_vendor(expected_tok):
            # Same vendor, DIFFERENT generation tokenizer (e.g. Claude 4.5 served as Claude 5.5!)
            detectors.append(DetectorResult(
                id="l2_tokenizer_matrix",
                layer=2,
                name_ru="Матрица токенизатора (16 проб)",
                name_en="Differential tokenizer matrix",
                status="fail",
                weight=2.6,
                score=0.1,
                summary_ru=(
                    f"Несовпадение поколения токенизатора внутри семейства: ожидался {expected_tok}, "
                    f"но вектор совпал с {best['tokenizer']} (ошибка {round(best['mean_rel_err']*100, 1)}%)."
                ),
                summary_en=(
                    f"Tokenizer generation mismatch within family: expected {expected_tok}, "
                    f"but vector matched {best['tokenizer']} (err {round(best['mean_rel_err']*100, 1)}%)."
                ),
                evidence=ev,
            ))
        elif expected_row["mean_rel_err"] <= 0.08:
            detectors.append(DetectorResult(
                id="l2_tokenizer_matrix",
                layer=2,
                name_ru="Матрица токенизатора (16 проб)",
                name_en="Differential tokenizer matrix",
                status="pass",
                weight=2.4,
                score=min(1.0, max(0.85, expected_row["similarity"])),
                summary_ru=f"Токенизатор точно совпал с эталоном {expected_tok} (средняя ошибка {expected_row['mean_l1']} ток./проба, метод {method_used}).",
                summary_en=f"Tokenizer matched {expected_tok} baseline (mean L1 error {expected_row['mean_l1']} tok/probe via {method_used}).",
                evidence=ev,
            ))
        elif best is not None and best["mean_rel_err"] > 0.16:
            detectors.append(DetectorResult(
                id="l2_tokenizer_matrix",
                layer=2,
                name_ru="Матрица токенизатора (16 проб)",
                name_en="Differential tokenizer matrix",
                status="warn",
                weight=0.8,
                score=max(0.25, expected_row["similarity"]),
                summary_ru=(
                    f"Показания счётчика токенов не совпали ни с одним эталоном "
                    f"(ближайший {best['tokenizer']}, ошибка {round(best['mean_rel_err']*100, 1)}%) — "
                    f"возможно, эндпоинт отдаёт оценочный подсчёт вместо нативного токенизатора."
                ),
                summary_en=(
                    f"Token counter readings did not match any known tokenizer baseline "
                    f"(closest {best['tokenizer']}, err {round(best['mean_rel_err']*100, 1)}%) — "
                    f"endpoint may be reporting estimated rather than native token counts."
                ),
                evidence=ev,
            ))
        else:
            detectors.append(DetectorResult(
                id="l2_tokenizer_matrix",
                layer=2,
                name_ru="Матрица токенизатора (16 проб)",
                name_en="Differential tokenizer matrix",
                status="warn",
                weight=1.2,
                score=max(0.25, expected_row["similarity"]),
                summary_ru=f"Частичное отклонение токенизатора от {expected_tok} (сходство {round(expected_row['similarity']*100)}%).",
                summary_en=f"Partial tokenizer deviation from {expected_tok} ({round(expected_row['similarity']*100)}% similarity).",
                evidence=ev,
            ))

    # 3. Neutral System Prefix Detection (short "hi") + Stream / Non-Stream Billing Parity (~150-token prompt)
    needs_short_headroom = profile.thinking_mode != "none" and profile.family != "glm"
    mt_short = max(128, profile.min_output_headroom // 4) if needs_short_headroom else 24
    extra_short = {"thinking": {"type": "disabled"}} if profile.family == "glm" else None
    r_hi = await send_fn(protocol, model, "hi", max_tokens=mt_short, stream=False, extra=extra_short)
    in_hi = _extract_input_tokens(r_hi.usage)
    if in_hi:
        usage_acc["input_tokens"] += in_hi

    # Neutral INFO for elevated input tokens on bare "hi" (proxy system prefix or built-in vendor wrapper)
    # Never triggers red substitution!
    if in_hi is not None and in_hi > 150:
        info_notices.append({
            "code": "elevated_base_input_tokens",
            "ru": f"На коротком запросе 'hi' учтено {in_hi} входных токенов — обнаружен системный префикс прокси или встроенная системная обёртка модели. Это информационная заметка и не снижает вердикт.",
            "en": f"Short 'hi' prompt reported {in_hi} input tokens — a proxy system prefix or built-in system wrapper is active. This is an informational note and does not penalize the verdict.",
        })

    r_ns = await send_fn(protocol, model, BILLING_PARITY_PROMPT, max_tokens=mt_short, stream=False, extra=extra_short)
    r_st = await send_fn(protocol, model, BILLING_PARITY_PROMPT, max_tokens=mt_short, stream=True, extra=extra_short)
    in_ns = _extract_input_tokens(r_ns.usage)
    in_st = _extract_input_tokens(r_st.usage)
    if in_ns:
        usage_acc["input_tokens"] += in_ns
    if in_st:
        usage_acc["input_tokens"] += in_st

    if in_ns is not None and in_st is not None and in_ns > 0 and in_st > 0:
        abs_diff = abs(in_ns - in_st)
        diff_ratio = abs_diff / max(in_ns, in_st)
        parity_ev = {
            "hi_input_tokens": in_hi,
            "non_stream_input": in_ns,
            "stream_input": in_st,
            "abs_diff": abs_diff,
            "diff_ratio": round(diff_ratio, 4),
        }
        if diff_ratio <= 0.15 or abs_diff <= 12:
            detectors.append(DetectorResult(
                id="l2_billing_parity",
                layer=2,
                name_ru="Паритет биллинга stream / non-stream",
                name_en="Streaming vs non-streaming usage parity",
                status="pass",
                weight=0.8,
                score=1.0,
                summary_ru=f"Счётчики входа согласованы: без потока {in_ns} ток., в потоке {in_st} ток.",
                summary_en=f"Input token counts match: non-stream {in_ns} tok vs stream {in_st} tok.",
                evidence=parity_ev,
            ))
        else:
            detectors.append(DetectorResult(
                id="l2_billing_parity",
                layer=2,
                name_ru="Паритет биллинга stream / non-stream",
                name_en="Streaming vs non-streaming usage parity",
                status="warn",
                weight=0.8,
                score=0.4,
                summary_ru=f"Расхождение счётчиков входа: без потока {in_ns} ток., в потоке {in_st} ток.",
                summary_en=f"Input token discrepancy: non-stream {in_ns} tok vs stream {in_st} tok.",
                evidence=parity_ev,
            ))
    else:
        detectors.append(DetectorResult(
            id="l2_billing_parity",
            layer=2,
            name_ru="Паритет биллинга stream / non-stream",
            name_en="Streaming vs non-streaming usage parity",
            status="info",
            weight=0.0,
            score=None,
            summary_ru=f"Часть счётчиков usage недоступна (non-stream={in_ns}, stream={in_st}).",
            summary_en=f"Partial usage reporting (non-stream={in_ns}, stream={in_st}).",
            evidence={"hi_input_tokens": in_hi, "non_stream_input": in_ns, "stream_input": in_st},
        ))

    return detectors, info_notices, usage_acc
