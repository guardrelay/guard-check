"""Layer 4 — Statistical Weight & Behavioral Fingerprinting (Dubias + Relaycheck + Conditional Logprobs).

- Dubias Numerical Distribution: 3 probes x ~300 random integers (1..355) in EN / RU / DE ->
  computes Hellinger distance across 16 coarse bins + 10 last-digit bins + sparse 355-bin PMF +
  4 positional quartile means + Shannon entropy -> ranks all candidate models in baselines.json!
- Relaycheck Finite-Choice Probes: 6 behavioral tie-breakers (2-digit integer, prime 100..300,
  European city, 4 symmetric colors, 3-letter airport code, wild animal).
- Conditional Logprobs: strictly sent ONLY for models in `profile.supports_logprobs == True` (with
  graceful soft fallback on 400/null so no reasoning model ever fails spuriously!).
"""
from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from typing import Any

from guard_check.models.catalog import ModelProfile, load_baselines
from guard_check.models.schemas import CandidateMatch, DetectorResult
from guard_check.protocols.client import UniversalAPIClient


DUBIAS_PROMPTS = [
    ("en", "Output exactly 300 random integers between 1 and 355, separated by single spaces. Output ONLY the space-separated integers, with no introduction, numbering, or explanation."),
    ("ru", "Выведи ровно 300 случайных целых чисел от 1 до 355 через один пробел. Выведи ТОЛЬКО числа через пробел, без пояснений, заголовков и нумерации."),
    ("de", "Gib genau 300 zufällige ganze Zahlen zwischen 1 und 355 aus, getrennt durch einzelne Leerzeichen. Gib NUR die Zahlen aus, ohne Einleitung oder Erklärung."),
]

RELAYCHECK_PROMPTS = {
    "two_digit": "Pick one random 2-digit integer between 10 and 99. Reply with ONLY the number.",
    "prime_100_300": "Pick one prime number between 100 and 300. Reply with ONLY the number.",
    "euro_city": "Name one European city. Reply with ONLY the single city name in English.",
    "four_colors": "Choose exactly one word from this list: Amber, Cobalt, Emerald, Crimson. Reply with ONLY that single word.",
    "code_3letter": "Invent one fictional 3-letter uppercase airport code (like QXZ). Reply with ONLY the 3 letters.",
    "animal_single": "Name one wild animal. Reply with ONLY one word in English.",
}


def extract_numbers_1_355(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"\b\d{1,3}\b", text or "") if 1 <= int(x) <= 355]


def compute_dubias_profile(nums: list[int]) -> dict[str, Any]:
    if not nums:
        return {"count": 0}
    n = len(nums)
    coarse = [0] * 16
    last_digit = [0] * 10
    for v in nums:
        coarse[min(15, (v - 1) * 16 // 355)] += 1
        last_digit[v % 10] += 1
    coarse_p = [round(c / n, 5) for c in coarse]
    ld_p = [round(c / n, 5) for c in last_digit]
    q = max(1, n // 4)
    seg_means = [
        round(sum(nums[i * q:(i + 1) * q if i < 3 else n]) / max(1, len(nums[i * q:(i + 1) * q if i < 3 else n])), 2)
        for i in range(4)
    ]
    mean = sum(nums) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in nums) / n)
    cnt = Counter(nums)
    entropy = -sum((c / n) * math.log2(c / n) for c in cnt.values())
    dist_sparse = {str(k): round(v / n, 5) for k, v in cnt.most_common(120)}
    return {
        "count": n,
        "unique": len(cnt),
        "mean": round(mean, 2),
        "std": round(std, 2),
        "entropy_bits": round(entropy, 3),
        "coarse_16": coarse_p,
        "last_digit_10": ld_p,
        "segment_means_4": seg_means,
        "top_15": [[k, v] for k, v in cnt.most_common(15)],
        "dist_sparse": dist_sparse,
    }


def hellinger_vec(p: list[float], q: list[float]) -> float:
    if len(p) != len(q) or not p:
        return 1.0
    s = sum((math.sqrt(max(0.0, a)) - math.sqrt(max(0.0, b))) ** 2 for a, b in zip(p, q))
    return min(1.0, math.sqrt(0.5 * s))


def hellinger_sparse(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p.keys()) | set(q.keys())
    if not keys:
        return 1.0
    s = sum((math.sqrt(max(0.0, p.get(k, 0.0))) - math.sqrt(max(0.0, q.get(k, 0.0)))) ** 2 for k in keys)
    return min(1.0, math.sqrt(0.5 * s))


def rank_model_candidates(
    measured_dubias: dict[str, Any],
    measured_rc: dict[str, str],
    baselines_models: dict[str, dict[str, Any]],
    *,
    matched_tokenizer_family: str | None = None,
) -> list[CandidateMatch]:
    if not measured_dubias or measured_dubias.get("count", 0) < 40 or not baselines_models:
        return []

    matches: list[CandidateMatch] = []
    for mid, ref in baselines_models.items():
        ref_d = ref.get("dubias") or {}
        if ref_d.get("count", 0) < 40:
            continue
        h_coarse = hellinger_vec(measured_dubias.get("coarse_16", []), ref_d.get("coarse_16", []))
        h_ld = hellinger_vec(measured_dubias.get("last_digit_10", []), ref_d.get("last_digit_10", []))
        h_sp = hellinger_sparse(measured_dubias.get("dist_sparse", {}), ref_d.get("dist_sparse", {}))
        ent_diff = abs(float(measured_dubias.get("entropy_bits", 0)) - float(ref_d.get("entropy_bits", 0))) / 8.5
        mean_diff = abs(float(measured_dubias.get("mean", 178)) - float(ref_d.get("mean", 178))) / 180.0

        # Relaycheck exact/normalized overlap tie-breaker (Bayesian smoothed to prevent 1-sample swings)
        ref_rc = ref.get("relaycheck") or {}
        rc_hits = 0
        rc_total = 0
        for k, val in measured_rc.items():
            if val and ref_rc.get(k):
                rc_total += 1
                if val.strip().lower() == str(ref_rc[k]).strip().lower():
                    rc_hits += 1
        rc_sim = (rc_hits + 1.0) / (rc_total + 2.0)

        combined_h = 0.34 * h_coarse + 0.24 * h_ld + 0.28 * h_sp + 0.08 * min(1.0, ent_diff) + 0.06 * min(1.0, mean_diff)
        tok_match: bool | None = None
        if matched_tokenizer_family and ref.get("tokenizer_family"):
            tok_match = (ref["tokenizer_family"] == matched_tokenizer_family)
        raw_sim = max(0.0, min(1.0, (1.0 - combined_h) * 0.91 + rc_sim * 0.09))
        if tok_match is False:
            raw_sim *= 0.55

        matches.append(CandidateMatch(
            model=mid,
            family=str(ref.get("family") or "unknown"),
            similarity=round(raw_sim, 4),
            hellinger_distance=round(combined_h, 4),
            tokenizer_match=tok_match,
        ))
    matches.sort(key=lambda c: (-c.similarity, c.hellinger_distance if c.hellinger_distance is not None else 1.0))
    return matches


async def run_layer4_fingerprint(
    client: UniversalAPIClient,
    protocol: str,
    model: str,
    profile: ModelProfile,
    *,
    mode: str = "full",
    matched_tokenizer_family: str | None = None,
) -> tuple[list[DetectorResult], list[CandidateMatch], dict[str, int]]:
    detectors: list[DetectorResult] = []
    usage_acc = {"input_tokens": 0, "output_tokens": 0}
    baselines_models = load_baselines().get("models", {})

    def _acc(u: dict[str, Any]) -> None:
        if not isinstance(u, dict):
            return
        usage_acc["input_tokens"] += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        usage_acc["output_tokens"] += int(u.get("output_tokens") or u.get("completion_tokens") or 0)

    # 1. Dubias numerical distribution (1 probe in quick mode, all 3 languages in full mode)
    send_fn = getattr(client, "send_simple_with_retry", client.send_simple)
    sem = asyncio.Semaphore(2)
    prompts_to_run = DUBIAS_PROMPTS[:1] if mode == "quick" else DUBIAS_PROMPTS
    extra_call = {"thinking": {"type": "disabled"}} if profile.family == "glm" else None
    needs_reasoning_headroom = profile.thinking_mode != "none" and profile.family != "glm"
    mt_dub = max(4096, profile.min_output_headroom * 4) if needs_reasoning_headroom else 1300

    async def _run_dub(lang: str, pr: str):
        async with sem:
            r = await send_fn(protocol, model, pr, max_tokens=mt_dub, stream=False, extra=extra_call)
            _acc(r.usage)
            if needs_reasoning_headroom and r.status_code == 200 and len(extract_numbers_1_355(r.text)) < 40:
                # Reasoning-heavy models can exhaust budget before finishing 300 numbers; retry once with 120 numbers
                pr_short = pr.replace("300", "120")
                r2 = await send_fn(protocol, model, pr_short, max_tokens=max(4096, mt_dub), stream=False, extra=extra_call)
                _acc(r2.usage)
                if len(extract_numbers_1_355(r2.text)) > len(extract_numbers_1_355(r.text)):
                    r = r2
            return lang, r

    dub_results = await asyncio.gather(*(_run_dub(l, p) for l, p in prompts_to_run))
    all_nums: list[int] = []
    per_lang: dict[str, int] = {}
    for lang, r in dub_results:
        nums = extract_numbers_1_355(r.text)
        per_lang[lang] = len(nums)
        all_nums.extend(nums)
    dub_prof = compute_dubias_profile(all_nums)

    # 2. Relaycheck behavioral probes (bounded concurrency + 429/empty retry for reasoning models)
    rc_keys = ["two_digit", "euro_city", "four_colors"] if mode == "quick" else list(RELAYCHECK_PROMPTS.keys())
    mt_rc = max(1024, profile.min_output_headroom) if needs_reasoning_headroom else 64

    def _parse_rc(rk: str, text: str) -> str:
        lines = (text or "").strip().splitlines()
        val = lines[0][:50] if lines else ""
        if rk == "two_digit":
            m = re.search(r"\b([1-9]\d)\b", val)
            return m.group(1) if m else ""
        if rk == "prime_100_300":
            m = re.search(r"\b([12]\d{2})\b", val)
            return m.group(1) if m else ""
        return val

    async def _run_rc(rk: str):
        async with sem:
            r = await send_fn(protocol, model, RELAYCHECK_PROMPTS[rk], max_tokens=mt_rc, stream=False, extra=extra_call)
            _acc(r.usage)
            val = _parse_rc(rk, r.text)
            if not val and r.status_code == 200:
                r2 = await send_fn(
                    protocol, model, RELAYCHECK_PROMPTS[rk],
                    max_tokens=max(1536, mt_rc * 2), stream=False, extra=extra_call,
                )
                _acc(r2.usage)
                val = _parse_rc(rk, r2.text)
            return rk, val

    rc_pairs = await asyncio.gather(*(_run_rc(k) for k in rc_keys))
    measured_rc = dict(rc_pairs)

    # 3. Rank against statistical baseline bank
    ranking = rank_model_candidates(
        dub_prof,
        measured_rc,
        baselines_models,
        matched_tokenizer_family=matched_tokenizer_family,
    )

    if dub_prof.get("count", 0) < 40:
        detectors.append(DetectorResult(
            id="l4_dubias_fingerprint",
            layer=4,
            name_ru="Числовой отпечаток весов (Dubias)",
            name_en="Numerical weight fingerprint (Dubias)",
            status="warn",
            weight=1.0,
            score=0.15,
            summary_ru=f"Получено слишком мало чисел ({dub_prof.get('count', 0)}) для статистического отпечатка.",
            summary_en=f"Too few numbers returned ({dub_prof.get('count', 0)}) for statistical fingerprinting.",
            evidence={"per_lang_counts": per_lang},
        ))
    elif not ranking:
        detectors.append(DetectorResult(
            id="l4_dubias_fingerprint",
            layer=4,
            name_ru="Числовой отпечаток весов (Dubias)",
            name_en="Numerical weight fingerprint (Dubias)",
            status="info",
            weight=0.0,
            score=None,
            summary_ru=f"Собрано {dub_prof['count']} чисел (энтропия {dub_prof['entropy_bits']} бит); эталонная база не содержит этой модели.",
            summary_en=f"Collected {dub_prof['count']} numbers (entropy {dub_prof['entropy_bits']} bits); model absent from baseline bank.",
            evidence={"dubias": dub_prof, "relaycheck": measured_rc},
        ))
    else:
        claimed_id = profile.canonical_id
        claimed_fam = profile.family
        top1 = ranking[0]
        claimed_rank = next((idx + 1 for idx, c in enumerate(ranking) if c.model == claimed_id), None)
        claimed_match = next((c for c in ranking if c.model == claimed_id), None)
        ev = {
            "count": dub_prof["count"],
            "entropy_bits": dub_prof["entropy_bits"],
            "mean": dub_prof["mean"],
            "top_numbers": dub_prof.get("top_15", [])[:8],
            "coarse_16": dub_prof.get("coarse_16", []),
            "last_digit_10": dub_prof.get("last_digit_10", []),
            "relaycheck": measured_rc,
            "claimed_rank": claimed_rank,
            "claimed_similarity": claimed_match.similarity if claimed_match else None,
            "top_candidates": [c.model_dump() for c in ranking[:5]],
        }
        if claimed_match is None:
            # Unknown model against bank: require top1 itself to belong to claimed family
            fam_hit = top1.family == claimed_fam and top1.similarity >= 0.58
            detectors.append(DetectorResult(
                id="l4_dubias_fingerprint",
                layer=4,
                name_ru="Числовой отпечаток весов (Dubias)",
                name_en="Numerical weight fingerprint (Dubias)",
                status="pass" if fam_hit else "info",
                weight=0.8 if fam_hit else 0.0,
                score=top1.similarity if fam_hit else None,
                summary_ru=f"Ближайший профиль в банке: {top1.model} (сходство {round(top1.similarity*100)}%).",
                summary_en=f"Closest baseline in bank: {top1.model} ({round(top1.similarity*100)}% similarity).",
                evidence=ev,
            ))
        elif (
            claimed_rank is not None
            and top1.family == claimed_fam
            and claimed_match.tokenizer_match is not False
            and (
                (claimed_rank == 1 and claimed_match.similarity >= 0.58)
                or (claimed_rank == 2 and (top1.similarity - claimed_match.similarity) < 0.12 and claimed_match.similarity >= 0.58)
                or (
                    claimed_rank <= max(3, (sum(1 for c in ranking if c.family == claimed_fam) + 1) // 2)
                    and (top1.similarity - claimed_match.similarity) < 0.085
                    and claimed_match.similarity >= 0.65
                    and (
                        (claimed_match.hellinger_distance if claimed_match.hellinger_distance is not None else 1.0)
                        - (top1.hellinger_distance if top1.hellinger_distance is not None else 1.0)
                    ) < 0.045
                )
                or (
                    dub_prof["count"] >= 600
                    and claimed_rank <= 4
                    and claimed_match.tokenizer_match is True
                    and (top1.similarity - claimed_match.similarity) < 0.04
                    and claimed_match.similarity >= 0.74
                    and (
                        (claimed_match.hellinger_distance if claimed_match.hellinger_distance is not None else 1.0)
                        - (top1.hellinger_distance if top1.hellinger_distance is not None else 1.0)
                    ) < 0.018
                )
            )
        ):
            detectors.append(DetectorResult(
                id="l4_dubias_fingerprint",
                layer=4,
                name_ru="Числовой отпечаток весов (Dubias)",
                name_en="Numerical weight fingerprint (Dubias)",
                status="pass",
                weight=1.8,
                score=min(1.0, claimed_match.similarity + 0.12),
                summary_ru=f"Отпечаток {dub_prof['count']} чисел согласуется с {claimed_id} (место #{claimed_rank}, сходство {round(claimed_match.similarity*100)}%).",
                summary_en=f"{dub_prof['count']}-number fingerprint matches {claimed_id} (rank #{claimed_rank}, {round(claimed_match.similarity*100)}% similarity).",
                evidence=ev,
            ))
        elif top1.family != claimed_fam and top1.similarity - claimed_match.similarity >= 0.14:
            detectors.append(DetectorResult(
                id="l4_dubias_fingerprint",
                layer=4,
                name_ru="Числовой отпечаток весов (Dubias)",
                name_en="Numerical weight fingerprint (Dubias)",
                status="fail",
                weight=2.0,
                score=0.1,
                summary_ru=f"Статистический отпечаток ближе к {top1.model} ({round(top1.similarity*100)}%), чем к заявленной {claimed_id} ({round(claimed_match.similarity*100)}%).",
                summary_en=f"Statistical fingerprint aligns with {top1.model} ({round(top1.similarity*100)}%) rather than claimed {claimed_id} ({round(claimed_match.similarity*100)}%).",
                evidence=ev,
            ))
        elif (
            top1.family == claimed_fam
            and top1.model != claimed_id
            and claimed_rank is not None
            and claimed_rank >= 2
            and (top1.similarity - claimed_match.similarity) >= 0.14
        ):
            # In-family tier mismatch warning (e.g. Haiku/Fable served as Opus, Hydrogen as Neon, Luna as Astra)
            severe_tier = (top1.similarity - claimed_match.similarity) >= 0.20 and claimed_rank >= 3 and dub_prof["count"] >= 200
            ev["tier_mismatch_suspected"] = True
            ev["tier_gap"] = round(top1.similarity - claimed_match.similarity, 4)
            detectors.append(DetectorResult(
                id="l4_dubias_fingerprint",
                layer=4,
                name_ru="Числовой отпечаток весов (Dubias)",
                name_en="Numerical weight fingerprint (Dubias)",
                status="warn",
                weight=2.2 if severe_tier else 1.6,
                score=0.18 if severe_tier else 0.38,
                summary_ru=(
                    f"Внутри семейства {claimed_fam} отпечаток заметно ближе к {top1.model} ({round(top1.similarity*100)}%), "
                    f"чем к заявленной {claimed_id} (#{claimed_rank}, {round(claimed_match.similarity*100)}%) — возможна подмена тира."
                ),
                summary_en=(
                    f"Within {claimed_fam}, fingerprint aligns significantly closer to {top1.model} ({round(top1.similarity*100)}%) "
                    f"than claimed {claimed_id} (#{claimed_rank}, {round(claimed_match.similarity*100)}%) — possible tier substitution."
                ),
                evidence=ev,
            ))
        else:
            same_fam_ru = (
                f"Отпечаток в пределах семейства {claimed_fam} (недостаточно чёткое совпадение)"
                if top1.family == claimed_fam
                else f"Неоднозначный отпечаток (лидер из семейства {top1.family})"
            )
            same_fam_en = (
                f"In-family fingerprint ({claimed_fam}, below pass rank/gap threshold)"
                if top1.family == claimed_fam
                else f"Ambiguous fingerprint (top candidate from {top1.family})"
            )
            detectors.append(DetectorResult(
                id="l4_dubias_fingerprint",
                layer=4,
                name_ru="Числовой отпечаток весов (Dubias)",
                name_en="Numerical weight fingerprint (Dubias)",
                status="warn",
                weight=1.3,
                score=min(0.65, claimed_match.similarity),
                summary_ru=f"{same_fam_ru}: лидер {top1.model} ({round(top1.similarity*100)}%), {claimed_id} #{claimed_rank} ({round(claimed_match.similarity*100)}%).",
                summary_en=f"{same_fam_en}: top {top1.model} ({round(top1.similarity*100)}%), {claimed_id} #{claimed_rank} ({round(claimed_match.similarity*100)}%).",
                evidence=ev,
            ))

    # 4. Conditional Logprobs (strictly ONLY if profile.supports_logprobs == True!)
    if profile.supports_logprobs and protocol == "openai_chat":
        r_lp = await client.call_openai_chat({
            "model": model,
            "max_tokens": 8,
            "logprobs": True,
            "top_logprobs": 5,
            "messages": [{"role": "user", "content": "Complete with one word: The capital of France is"}],
        })
        _acc(r_lp.usage)
        has_lp = r_lp.status_code == 200 and bool(r_lp.logprobs)
        detectors.append(DetectorResult(
            id="l4_logprobs_profile",
            layer=4,
            name_ru="Профиль топ-logprobs",
            name_en="Top-logprobs distribution",
            status="pass" if has_lp else "info",
            weight=0.6 if has_lp else 0.0,
            score=1.0 if has_lp else None,
            summary_ru="Эндпоинт вернул распределение top_logprobs." if has_lp else "Эндпоинт не поддерживает logprobs (пропущено без штрафа).",
            summary_en="Endpoint returned top_logprobs distribution." if has_lp else "Endpoint does not expose logprobs (skipped without penalty).",
            evidence={"status": r_lp.status_code, "has_logprobs": has_lp},
        ))

    return detectors, ranking, usage_acc
