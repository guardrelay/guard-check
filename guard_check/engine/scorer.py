"""Transparent 6-layer weighted verdict scorer with hard negative-control overrides.

Strict honesty contract:
- 4 statuses ONLY: `verified`, `suspected_substitution`, `incomplete`, `connection_error`.
- Hard substitution overrides: tampered crypto accepted (`200`), foreign-vendor protocol leak,
  cross-vendor/wrong-generation tokenizer mismatch, or clear behavioral cross-family mismatch.
- Neutral `INFO` (proxy system prefix, suppressed thinking display, warm-up cache miss) NEVER
  penalizes the score or triggers a red verdict.
- Insufficient measured evidence ALWAYS yields `incomplete` — never guesses.
"""
from __future__ import annotations

from guard_check.models.schemas import CandidateMatch, DetectorResult, LayerSummary, VerdictStatus


LAYER_TITLES: dict[int, tuple[str, str, str]] = {
    1: ("crypto", "Криптоподпись и протокол", "Cryptographic & protocol trace"),
    2: ("tokenizer", "Токенизатор и биллинг", "Tokenizer & billing audit"),
    3: ("capabilities", "Параметры, кеш и мультимодальность", "Capabilities, cache & vision"),
    4: ("fingerprint", "Статистический отпечаток весов", "Statistical weight fingerprint"),
    5: ("streaming", "Физика SSE-потока и скорость", "SSE streaming & throughput"),
    6: ("visual", "Визуальный тест", "Visual showcase test"),
}


def aggregate_layers(detectors: list[DetectorResult]) -> list[LayerSummary]:
    by_layer: dict[int, list[DetectorResult]] = {}
    for d in detectors:
        by_layer.setdefault(d.layer, []).append(d)

    summaries: list[LayerSummary] = []
    for layer_num in sorted(by_layer.keys()):
        dets = by_layer[layer_num]
        key, title_ru, title_en = LAYER_TITLES[layer_num]
        scored = [d for d in dets if d.score is not None and d.weight > 0]
        total_w = sum(d.weight for d in scored)
        score = round(sum(d.score * d.weight for d in scored) / total_w * 100.0, 1) if total_w > 0 else None

        if any(d.status == "fail" for d in dets):
            st = "fail"
        elif any(d.status == "warn" for d in dets):
            st = "warn"
        elif any(d.status == "pass" for d in dets):
            st = "pass"
        elif any(d.status == "info" for d in dets):
            st = "info"
        else:
            st = "skip"

        summaries.append(LayerSummary(
            layer=layer_num,
            key=key,
            title_ru=title_ru,
            title_en=title_en,
            status=st,
            score=score,
            weight=round(total_w, 2),
            detectors=dets,
        ))
    return summaries


def compute_verdict(
    detectors: list[DetectorResult],
    claimed_model: str,
    claimed_family: str,
    candidates: list[CandidateMatch],
) -> tuple[VerdictStatus, float, float | None, str, str, str, str, str]:
    """Compute final verdict.
    Returns (status, confidence_0_100, overall_score_0_100, detected_family,
             headline_ru, headline_en, reason_ru, reason_en).
    """
    det_map = {d.id: d for d in detectors}
    scored = [d for d in detectors if d.score is not None and d.weight > 0]
    total_w = sum(d.weight for d in scored)
    overall = round(sum(d.score * d.weight for d in scored) / total_w * 100.0, 1) if total_w > 0 else None

    detected_family = claimed_family
    tok_det = det_map.get("l2_tokenizer_matrix")
    if tok_det and isinstance(tok_det.evidence, dict):
        bm = tok_det.evidence.get("best_match") or {}
        best_tok = bm.get("tokenizer", "") if float(bm.get("mean_rel_err", 1.0)) <= 0.16 else ""
        if best_tok:
            for pref, fam in (
                ("anthropic", "claude"),
                ("openai", "openai"),
                ("xai", "grok"),
                ("zai", "glm"),
                ("google", "gemini"),
                ("moonshot", "kimi"),
                ("meta", "muse"),
                ("deepseek", "deepseek"),
                ("qwen", "qwen"),
            ):
                if best_tok.startswith(pref):
                    detected_family = fam
                    break

    # 1. Hard negative-control override: failed crypto signature
    crypto = det_map.get("l1_crypto_signature")
    if crypto and crypto.status == "fail":
        return (
            "suspected_substitution",
            96.0,
            min(overall or 15.0, 22.0),
            detected_family,
            "Подлинность не подтверждена: криптоподпись провалена",
            "Authenticity failed: cryptographic check rejected",
            crypto.summary_ru,
            crypto.summary_en,
        )

    # 2. Hard negative-control override: protocol foreign-vendor leak or wrong-family echo
    proto = det_map.get("l1_protocol_trace")
    if proto and proto.status == "fail":
        return (
            "suspected_substitution",
            94.0,
            min(overall or 20.0, 28.0),
            detected_family,
            "Подозрение на подмену: конфликт протокола и семейства",
            "Suspected substitution: protocol & family conflict",
            proto.summary_ru,
            proto.summary_en,
        )

    # 3. Hard negative-control override: tokenizer vendor or generation conflict
    if tok_det and tok_det.status == "fail":
        return (
            "suspected_substitution",
            93.0,
            min(overall or 25.0, 32.0),
            detected_family,
            "Подозрение на подмену: конфликт токенизатора",
            "Suspected substitution: tokenizer mismatch",
            tok_det.summary_ru,
            tok_det.summary_en,
        )

    # 4. Behavioral statistical fingerprint strong cross-family mismatch
    dub = det_map.get("l4_dubias_fingerprint")
    if dub and dub.status == "fail":
        top_c = candidates[0] if candidates else None
        if top_c:
            detected_family = top_c.family
        return (
            "suspected_substitution",
            86.0,
            min(overall or 35.0, 42.0),
            detected_family,
            "Подозрение на подмену: статистический профиль другой модели",
            "Suspected substitution: statistical profile of another model",
            dub.summary_ru,
            dub.summary_en,
        )

    # 5. Insufficient measured evidence -> honest `incomplete`
    if total_w < 1.8 or overall is None:
        return (
            "incomplete",
            round(min(55.0, total_w * 25.0), 1),
            overall,
            detected_family,
            "Неполная проверка: недостаточно данных для вердикта",
            "Incomplete verification: insufficient evidence",
            "Часть слоёв не дала достаточных данных (ограничения эндпоинта или неизвестная модель вне базы эталонов).",
            "Insufficient detector coverage (endpoint limits or model outside calibrated baseline bank).",
        )

    # 6. Weighted decision
    has_crypto_pass = bool(crypto and crypto.status == "pass")
    has_tok_pass = bool(tok_det and tok_det.status == "pass")
    has_dub_pass = bool(dub and dub.status == "pass")
    tier_mismatch_suspected = bool(dub and isinstance(dub.evidence, dict) and dub.evidence.get("tier_mismatch_suspected"))

    if tier_mismatch_suspected:
        return (
            "incomplete",
            round(min(68.0, overall), 1),
            overall,
            claimed_family,
            f"Неполная проверка: сомнения в тире внутри {claimed_family}",
            f"Incomplete verification: possible in-family tier mismatch ({claimed_family})",
            dub.summary_ru if dub else f"Статистический профиль указывает на другой тир внутри {claimed_family}.",
            dub.summary_en if dub else f"Statistical fingerprint points to a different tier inside {claimed_family}.",
        )

    if overall >= 74.0 and (has_crypto_pass or has_tok_pass or has_dub_pass):
        warn_count = sum(1 for d in detectors if d.status == "warn")
        conf = min(
            99.0,
            round(
                68.0
                + (overall - 70.0) * 0.8
                + (8.0 if has_crypto_pass else 0.0)
                + (6.0 if has_tok_pass else 0.0)
                - (4.0 * warn_count),
                1,
            ),
        )
        if not has_dub_pass:
            # Crypto proof verifies vendor infrastructure but not specific model tier inside the family,
            # so missing/warned Layer 4 always caps confidence strictly below 90% (85% without crypto).
            conf = min(conf, 88.0 if has_crypto_pass else 84.0)
        proofs_ru = []
        proofs_en = []
        if has_crypto_pass:
            proofs_ru.append("криптоподпись")
            proofs_en.append("cryptographic proof")
        if has_tok_pass:
            proofs_ru.append("токенизатор")
            proofs_en.append("tokenizer matrix")
        if has_dub_pass:
            proofs_ru.append("статистический отпечаток")
            proofs_en.append("weight fingerprint")
        return (
            "verified",
            conf,
            overall,
            claimed_family,
            f"Модель {claimed_model} подтверждена",
            f"Model {claimed_model} verified",
            f"Совокупность слоёв ({', '.join(proofs_ru) or 'протокол и поток'}) согласуется с эталонным профилем {claimed_model}.",
            f"Combined layers ({', '.join(proofs_en) or 'protocol & streaming'}) align with {claimed_model} baseline.",
        )

    if overall < 48.0:
        return (
            "suspected_substitution",
            round(min(85.0, 100.0 - overall), 1),
            overall,
            detected_family,
            "Подозрение на подмену: низкое совпадение по слоям",
            "Suspected substitution: low multi-layer agreement",
            f"Суммарный индекс совпадения ({overall:.0f}%) ниже порога подлинности; проверьте детали по слоям.",
            f"Combined agreement index ({overall:.0f}%) fell below authenticity threshold; inspect layer evidence.",
        )

    return (
        "incomplete",
        round(min(72.0, overall), 1),
        overall,
        detected_family,
        "Неполная проверка: смешанные сигналы слоёв",
        "Incomplete verification: mixed layer signals",
        f"Индекс совпадения {overall:.0f}% — часть слоёв не подтверждена однозначно, прямой подмены не доказано.",
        f"Agreement index {overall:.0f}% — partial layer coverage without definitive proof of substitution.",
    )
