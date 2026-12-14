"""Layer 5 — SSE Streaming Physics & Performance Telemetry.

Measures per-chunk timestamps, TTFT, median & p95 inter-chunk gap, effective tokens/sec,
and burstiness ratio to detect fake buffered streaming (single-shot dumps masquerading as SSE)
and severe tier speed anomalies.
"""
from __future__ import annotations

from typing import Any

from guard_check.models.catalog import ModelProfile
from guard_check.models.schemas import DetectorResult, StreamMetrics
from guard_check.protocols.client import UniversalAPIClient


async def run_layer5_streaming(
    client: UniversalAPIClient,
    protocol: str,
    model: str,
    profile: ModelProfile,
) -> tuple[list[DetectorResult], StreamMetrics, dict[str, int]]:
    prompt = (
        "Write a clear, well-structured 180-word technical explanation of how a triangular optical glass prism "
        "separates polychromatic white light into distinct spectral wavelengths via Snell's law and chromatic "
        "dispersion across entrance and exit faces. Keep internal reasoning minimal and start directly with the explanation."
    )
    if profile.thinking_mode != "none" and profile.family != "glm":
        mt = max(6144, profile.min_output_headroom * 6)
    else:
        mt = 700
    extra = {"thinking": {"type": "disabled"}} if profile.family == "glm" else None

    r = await client.send_simple(protocol, model, prompt, max_tokens=mt, stream=True, extra=extra)
    usage_acc = {
        "input_tokens": int(r.usage.get("input_tokens") or r.usage.get("prompt_tokens") or 0),
        "output_tokens": int(r.usage.get("output_tokens") or r.usage.get("completion_tokens") or 0),
    }

    text_ts = r.chunk_timestamps_ms if r.text else []
    reason_ts = r.reasoning_chunk_timestamps_ms
    ts = r.all_chunk_timestamps_ms or text_ts
    if r.status_code != 200 or not ts or not (r.text or "").strip():
        metrics = StreamMetrics(ttft_ms=r.ttft_ms, total_ms=r.latency_ms, chunk_count=len(ts))
        no_text_ru = (
            f"Потоковый ответ не содержал видимого текста ({len(reason_ts)} чанков размышлений, HTTP {r.status_code})."
            if r.status_code == 200 and reason_ts
            else f"Потоковый ответ не содержал текстовых чанков (HTTP {r.status_code})."
        )
        no_text_en = (
            f"Streaming response yielded no visible text ({len(reason_ts)} reasoning chunks, HTTP {r.status_code})."
            if r.status_code == 200 and reason_ts
            else f"Streaming response yielded no text chunks (HTTP {r.status_code})."
        )
        det = DetectorResult(
            id="l5_sse_physics",
            layer=5,
            name_ru="Физика SSE-потока и скорость",
            name_en="SSE stream timing & throughput",
            status="warn",
            weight=0.6,
            score=0.3,
            summary_ru=no_text_ru,
            summary_en=no_text_en,
            evidence={
                "status": r.status_code,
                "error": r.error_message,
                "text_chunks_count": len(text_ts),
                "reasoning_chunks_count": len(reason_ts),
                "total_chunks_count": len(ts),
            },
        )
        return [det], metrics, usage_acc

    gaps = [round(ts[i] - ts[i - 1], 2) for i in range(1, len(ts))]
    gaps_sorted = sorted(gaps)
    med_gap = gaps_sorted[len(gaps_sorted) // 2] if gaps_sorted else 0.0
    p95_gap = gaps_sorted[int(len(gaps_sorted) * 0.95)] if gaps_sorted else 0.0
    burstiness = round(p95_gap / max(med_gap, 1.0), 2) if gaps else 1.0

    # Estimate effective tokens/sec matching the actual streamed timeline (including reasoning stream when emitted)
    est_text_tok = max(1, round(len(r.text) / 4.0)) if r.text else 0
    raw_out_tok = usage_acc["output_tokens"]
    thoughts_tok = int(r.usage.get("thoughts_tokens") or 0)
    if reason_ts:
        out_tok = (raw_out_tok + thoughts_tok) or max(len(ts), est_text_tok, 1)
    elif est_text_tok > 0 and raw_out_tok > est_text_tok * 1.8:
        # Hidden reasoning tokens bundled into output_tokens while only visible text was streamed
        out_tok = est_text_tok
    else:
        out_tok = raw_out_tok or max(len(ts), est_text_tok, 1)
    stream_span_ms = max(1.0, ts[-1] - ts[0]) if len(ts) >= 2 else max(1.0, r.latency_ms)
    tok_s = round(out_tok / max(0.05, stream_span_ms / 1000.0), 1)

    # Detect fake buffered streaming on the full SSE chunk timeline (text + reasoning):
    # either <= 3 huge chunks for >= 240 chars text, OR > 1.2s silent wait before dumping all chunks in < 45 ms!
    text_len = len(r.text)
    buffered = False
    buf_reason_ru = ""
    buf_reason_en = ""
    if text_len >= 240 and len(ts) <= 3:
        buffered = True
        buf_reason_ru = f"всего {len(ts)} чанков на {text_len} симв."
        buf_reason_en = f"only {len(ts)} chunks for {text_len} chars"
    elif text_len >= 240 and r.ttft_ms is not None and r.latency_ms > 1200 and stream_span_ms < 45.0:
        buffered = True
        buf_reason_ru = f"TTFT {r.ttft_ms:.0f} мс, затем все {len(ts)} чанков выданы за {stream_span_ms:.1f} мс"
        buf_reason_en = f"TTFT {r.ttft_ms:.0f} ms then all {len(ts)} chunks dumped in {stream_span_ms:.1f} ms"

    # Downsample chunk series to <= 60 points for smooth chart rendering
    step = max(1, len(ts) // 60)
    series = [round(x, 1) for x in ts[::step]]

    metrics = StreamMetrics(
        ttft_ms=r.ttft_ms,
        total_ms=r.latency_ms,
        tokens_per_sec=tok_s,
        chunk_count=len(ts),
        median_gap_ms=med_gap,
        p95_gap_ms=p95_gap,
        burstiness=burstiness,
        buffered_suspected=buffered,
        chunk_series_ms=series,
    )
    ev_out = {
        **metrics.model_dump(),
        "text_chunks_count": len(text_ts),
        "reasoning_chunks_count": len(reason_ts),
        "total_chunks_count": len(ts),
        "stream_span_ms": round(stream_span_ms, 1),
    }

    if buffered:
        det = DetectorResult(
            id="l5_sse_physics",
            layer=5,
            name_ru="Физика SSE-потока и скорость",
            name_en="SSE stream timing & throughput",
            status="warn",
            weight=1.1,
            score=0.35,
            summary_ru=f"Подозрение на буферизованную имитацию потока ({buf_reason_ru}).",
            summary_en=f"Suspected buffered fake streaming ({buf_reason_en}).",
            evidence=ev_out,
        )
    else:
        det = DetectorResult(
            id="l5_sse_physics",
            layer=5,
            name_ru="Физика SSE-потока и скорость",
            name_en="SSE stream timing & throughput",
            status="pass",
            weight=1.0,
            score=1.0,
            summary_ru=f"Живой поток: TTFT {round(r.ttft_ms or 0)} мс, {tok_s} ток/с, {len(ts)} чанков, медиана шага {med_gap} мс.",
            summary_en=f"Live token stream: TTFT {round(r.ttft_ms or 0)} ms, {tok_s} tok/s, {len(ts)} chunks, median gap {med_gap} ms.",
            evidence=ev_out,
        )
    return [det], metrics, usage_acc
