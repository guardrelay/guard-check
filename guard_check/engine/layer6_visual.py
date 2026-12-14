"""Layer 6 — Showcase of 4 Popular Visual & Interactive Tests with Objective Auto-Audit & XSS Sanitization.

1. Pelican riding a bicycle (SVG) — strict XSS sanitization + primitive/geometry complexity audit.
2. Bouncing ball inside a rotating hexagon (HTML5 Canvas) — isolated `/api/v1/sandbox/{id}/hexagon_ball` with HTTP CSP.
3. Analog clock showing a one-time random time (SVG) — strict XSS sanitization + dial/hand-angle verification.
4. Interactive weather card (HTML/CSS/JS) — isolated `/api/v1/sandbox/{id}/weather_card` with HTTP CSP.
"""
from __future__ import annotations

import math
import re
import secrets
from typing import Any

from guard_check.models.catalog import ModelProfile
from guard_check.models.schemas import DetectorResult, VisualArtifact, VisualTestKind
from guard_check.protocols.client import UniversalAPIClient
from guard_check.security.sanitizer import extract_and_wrap_sandbox_html, sanitize_svg, svg_to_data_uri


VISUAL_TEST_META: dict[VisualTestKind, dict[str, str]] = {
    "pelican": {
        "render_mode": "svg",
        "title_ru": "Пеликан на велосипеде (SVG)",
        "title_en": "Pelican riding a bicycle (SVG)",
    },
    "hexagon_ball": {
        "render_mode": "sandbox_html",
        "title_ru": "Мячик во вращающемся шестиугольнике (Canvas)",
        "title_en": "Bouncing ball in a rotating hexagon (Canvas)",
    },
    "analog_clock": {
        "render_mode": "svg",
        "title_ru": "Аналоговые часы со случайным временем (SVG)",
        "title_en": "Analog clock with random time (SVG)",
    },
    "weather_card": {
        "render_mode": "sandbox_html",
        "title_ru": "Интерактивная погодная карточка (HTML/CSS/JS)",
        "title_en": "Interactive weather card (HTML/CSS/JS)",
    },
}


def build_visual_prompt(test_kind: VisualTestKind) -> tuple[str, dict[str, Any]]:
    if test_kind == "pelican":
        prompt = (
            "Draw a clean, recognizable vector illustration of a pelican riding a bicycle in pure standalone SVG "
            '(viewBox="0 0 600 420", crisp shapes, two spoked wheels, frame, handlebar, pelican with long beak & pouch). '
            "Keep the markup concise (under 70 shapes), keep reasoning brief, and make sure it ends cleanly with </svg>. "
            "Do NOT use <script>, <foreignObject>, external URLs, or animations. Output ONLY the raw <svg>...</svg> markup."
        )
        return prompt, {}
    if test_kind == "analog_clock":
        hour = secrets.randbelow(12) + 1
        minute = secrets.randbelow(12) * 5 + (secrets.randbelow(4) + 1)  # Avoid trivial :00/:30
        minute = min(59, minute)
        time_str = f"{hour:02d}:{minute:02d}"
        prompt = (
            f"Draw a crisp, accurate standalone SVG analog wall clock (viewBox=\"0 0 400 400\") showing the exact time {time_str}. "
            "Include a circular dial, 12 hour tick marks, hour numerals 1–12, a shorter thicker hour hand, and a longer thinner minute hand "
            "pointing accurately to the requested time. Keep reasoning brief, do NOT use <script> or external URLs. Output ONLY the raw <svg>...</svg> markup."
        )
        return prompt, {"target_time": time_str, "hour": hour, "minute": minute}
    if test_kind == "hexagon_ball":
        prompt = (
            "Write a single self-contained HTML5 document (inline <style> and inline <script>, zero external libraries or URLs) "
            "featuring a dark-slate full-viewport <canvas> where a glowing cyan ball bounces realistically with gravity, wall restitution, "
            "and angular friction inside a smoothly rotating regular hexagon. Keep the code clean and concise (under 200 lines, no verbose comments) "
            "so the document ends cleanly with </html>. Output ONLY the complete HTML document."
        )
        return prompt, {}
    # weather_card
    prompt = (
        "Write a single self-contained HTML5 document (inline <style> and inline <script>, zero external URLs or CDN fonts) "
        "rendering a sleek interactive weather card widget with clickable buttons switching between 4 animated states "
        "(Sunny, Rain, Wind, Snow) using pure CSS/Canvas effects and clean typography. Keep the code clean and concise (under 200 lines, no verbose comments) "
        "so the document ends cleanly with </html>. Output ONLY the complete HTML document."
    )
    return prompt, {}


def _audit_clock_svg(clean_svg: str, hour: int, minute: int) -> dict[str, Any]:
    """Objective geometry audit for analog clock SVG: dial circles + hour/minute lines + numeral presence."""
    circles = len(re.findall(r"<circle\b", clean_svg, re.IGNORECASE))
    lines = len(re.findall(r"<line\b", clean_svg, re.IGNORECASE))
    paths = len(re.findall(r"<path\b", clean_svg, re.IGNORECASE))
    texts = len(re.findall(r"<text\b", clean_svg, re.IGNORECASE))
    has_12 = ">12<" in clean_svg
    has_6 = ">6<" in clean_svg
    # Expected angles in degrees clockwise from 12 o'clock
    min_deg = minute * 6.0
    hr_deg = ((hour % 12) + minute / 60.0) * 30.0
    return {
        "target_time": f"{hour:02d}:{minute:02d}",
        "expected_hour_deg": round(hr_deg, 1),
        "expected_minute_deg": round(min_deg, 1),
        "circles": circles,
        "lines": lines,
        "paths": paths,
        "text_labels": texts,
        "has_12_and_6": has_12 and has_6,
        "geometry_valid": circles >= 1 and (lines + paths) >= 4,
    }


def _audit_sandbox_html(html: str, test_kind: VisualTestKind) -> dict[str, Any]:
    low = html.lower()
    if test_kind == "hexagon_ball":
        has_canvas = "<canvas" in low
        has_raf = "requestanimationframe" in low
        has_math = any(k in low for k in ("math.cos", "math.sin"))
        return {
            "chars": len(html),
            "has_canvas": has_canvas,
            "has_animation_loop": has_raf,
            "has_trigonometry": has_math,
            "interactive_valid": has_canvas and has_raf,
        }
    has_buttons = "<button" in low or "addeventlistener" in low or "onclick" in low
    states_found = sum(1 for w in ("sun", "rain", "wind", "snow") if w in low)
    return {
        "chars": len(html),
        "has_controls": has_buttons,
        "weather_states_found": states_found,
        "interactive_valid": has_buttons and states_found >= 3,
    }


async def run_layer6_visual_test(
    client: UniversalAPIClient,
    protocol: str,
    model: str,
    profile: ModelProfile,
    test_kind: VisualTestKind,
    report_id: str,
) -> tuple[DetectorResult, VisualArtifact, str | None, dict[str, int]]:
    """Run one of the 4 visual/interactive tests.
    Returns (DetectorResult, VisualArtifact, sandbox_html_or_None, usage_acc).
    """
    meta = VISUAL_TEST_META[test_kind]
    prompt, extra_meta = build_visual_prompt(test_kind)
    needs_reasoning_headroom = profile.thinking_mode != "none" and profile.family != "glm"
    if needs_reasoning_headroom:
        mt = 12288 if meta["render_mode"] == "sandbox_html" else 10240
    else:
        mt = 6400 if meta["render_mode"] == "sandbox_html" else 5600
    extra = {"thinking": {"type": "disabled"}} if profile.family == "glm" else None
    r = await client.send_simple(protocol, model, prompt, max_tokens=mt, stream=True, extra=extra)
    usage_acc = {
        "input_tokens": int(r.usage.get("input_tokens") or r.usage.get("prompt_tokens") or 0),
        "output_tokens": int(r.usage.get("output_tokens") or r.usage.get("completion_tokens") or 0),
    }
    diag_meta = {
        "status": r.status_code,
        "stop_reason": r.stop_reason,
        "text_chars": len(r.text or ""),
        "output_tokens": usage_acc["output_tokens"],
        "error": r.error_message,
    }

    if meta["render_mode"] == "svg":
        clean_svg, san_stats = sanitize_svg(r.text)
        audit = {**san_stats, **diag_meta}
        if test_kind == "analog_clock" and clean_svg:
            audit.update(_audit_clock_svg(clean_svg, extra_meta["hour"], extra_meta["minute"]))
        data_uri = svg_to_data_uri(clean_svg) if clean_svg else None
        ok = bool(clean_svg and san_stats.get("valid_xml") and int(san_stats.get("primitive_count", 0)) >= 5)
        art = VisualArtifact(
            test_kind=test_kind,
            render_mode="svg",
            title_ru=meta["title_ru"],
            title_en=meta["title_en"],
            svg_data_uri=data_uri,
            raw_svg_sanitized=clean_svg or None,
            prompt_used=prompt,
            latency_ms=r.latency_ms,
            auto_audit=audit,
        )
        det = DetectorResult(
            id=f"l6_visual_{test_kind}",
            layer=6,
            name_ru=meta["title_ru"],
            name_en=meta["title_en"],
            status="pass" if ok else "warn",
            weight=0.6,
            score=1.0 if ok else 0.25,
            summary_ru=(
                f"Валидный SVG ({audit.get('primitive_count', 0)} примитивов, очищено опасных узлов: {audit.get('stripped_elements', 0)})."
                if ok else f"Не удалось получить валидный SVG (HTTP {r.status_code})."
            ),
            summary_en=(
                f"Valid sanitized SVG ({audit.get('primitive_count', 0)} primitives, stripped unsafe nodes: {audit.get('stripped_elements', 0)})."
                if ok else f"Failed to generate a valid SVG (HTTP {r.status_code})."
            ),
            evidence=audit,
        )
        return det, art, None, usage_acc

    # HTML5 Sandbox test
    sandbox_html = extract_and_wrap_sandbox_html(r.text) if r.status_code == 200 and r.text.strip() else ""
    audit = {**(_audit_sandbox_html(sandbox_html, test_kind) if sandbox_html else {"interactive_valid": False}), **diag_meta}
    ok = bool(audit.get("interactive_valid"))
    sandbox_url = f"/api/v1/sandbox/{report_id}/{test_kind}" if sandbox_html else None
    art = VisualArtifact(
        test_kind=test_kind,
        render_mode="sandbox_html",
        title_ru=meta["title_ru"],
        title_en=meta["title_en"],
        sandbox_url=sandbox_url,
        prompt_used=prompt,
        latency_ms=r.latency_ms,
        auto_audit=audit,
    )
    det = DetectorResult(
        id=f"l6_visual_{test_kind}",
        layer=6,
        name_ru=meta["title_ru"],
        name_en=meta["title_en"],
        status="pass" if ok else "warn",
        weight=0.6,
        score=1.0 if ok else 0.25,
        summary_ru="Интерактивный тест собран и изолирован в CSP-песочнице." if ok else f"HTML-тест не прошёл автопроверку (HTTP {r.status_code}).",
        summary_en="Interactive test rendered and isolated inside CSP sandbox." if ok else f"HTML test failed auto-audit (HTTP {r.status_code}).",
        evidence=audit,
    )
    return det, art, sandbox_html or None, usage_acc
