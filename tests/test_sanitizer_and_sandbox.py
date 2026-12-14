"""Negative-control tests for SVG XSS sanitizer and HTTP CSP `/api/v1/sandbox/*`."""
from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from guard_check.config import ServerConfig
from guard_check.models.schemas import CheckReport
from guard_check.security.sanitizer import SANDBOX_HTTP_CSP, extract_and_wrap_sandbox_html, sanitize_svg
from guard_check.server import create_app


def test_svg_sanitizer_strips_all_xss_vectors() -> None:
    malicious = """<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
    <svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)" viewBox="0 0 200 200">
      <script>fetch('https://evil.test')</script>
      <foreignObject width="100" height="100"><body xmlns="http://www.w3.org/1999/xhtml"><script>alert(2)</script></body></foreignObject>
      <iframe src="https://evil.test"/>
      <animate attributeName="href" to="javascript:alert(3)"/>
      <style>@import url('https://evil.test/a.css'); .x { fill: url(https://evil.test/b); }</style>
      <a href="javascript:alert(4)"><circle cx="50" cy="50" r="30" onclick="alert(5)" fill="red"/></a>
      <image href="https://evil.test/track.png" width="10" height="10"/>
      <rect x="10" y="10" width="40" height="40" fill="blue"/>
      <path d="M0 0 L50 50"/>
      <line x1="0" y1="0" x2="10" y2="10"/>
      <ellipse cx="20" cy="20" rx="5" ry="5"/>
    </svg>"""
    clean, stats = sanitize_svg(malicious)
    assert stats["valid_xml"] is True
    assert stats["stripped_doctype"] >= 1
    assert stats["stripped_elements"] >= 4
    assert stats["stripped_attributes"] >= 4
    low = clean.lower()
    for bad in ("<script", "foreignobject", "<iframe", "<animate", "onload", "onclick", "javascript:", "evil.test", "<!doctype", "<!entity", "@import"):
        assert bad not in low, f"XSS vector survived sanitization: {bad}"
    assert "<circle" in low and "<rect" in low
    # P0-2 regression guard: sanitized SVG MUST re-parse cleanly via ElementTree (no duplicate xmlns!)
    import xml.etree.ElementTree as ET
    reparsed = ET.fromstring(clean)
    assert reparsed.tag.endswith("svg")
    assert clean.count('xmlns="http://www.w3.org/2000/svg"') == 1


def test_svg_sanitizer_blocks_css_escapes_and_style_tail_and_sandbox_quotes() -> None:
    import xml.etree.ElementTree as ET
    obfuscated = """<svg xmlns="http://www.w3.org/2000/svg" xml:base="https://evil.test/" viewBox="0 0 100 100">
      <style>
        <x/>@import url("https://evil.test/tail.css");
        @import "https://evil.test/{brace}";
        @\\69mport "https://evil.test/esc.css";
        .a { fill: u\\72l(https://evil.test/img.png); background-image: image-set(url(#grad1) 1x, "https://evil.test/tr.png" 2x); stroke: url(#grad1); }
      </style>
      <rect width="50" height="50" style="fill: u\\72l(https://evil.test/inline.png); background: -webkit-image-set('https://evil.test/t2.png' 1x); stroke: url(#grad1)"/>
      <svg x="10" y="10" width="30" height="30"><circle cx="10" cy="10" r="5"/></svg>
    </svg>"""
    clean, stats = sanitize_svg(obfuscated)
    assert stats["valid_xml"] is True
    assert ET.fromstring(clean) is not None
    low = clean.lower()
    assert "evil.test" not in low
    assert "@import" not in low
    assert "image-set" not in low
    assert "xml:base" not in low
    assert "<circle" in low
    assert "url(#grad1)" in low

    # Single-quote + unquoted + mixed-quote external src & <head> inside comment/style/JS before real <head>
    tricky_html = (
        "<!-- <head> --><style>/* <head> */</style><script>const x = '<head>';</script>"
        "<script src='https://evil.test/a.js'></script>"
        '<script src="https://evil.test/a\'b.js"></script>'
        "<script src=https://evil.test/b.js></script><canvas></canvas>"
    )
    wrapped = extract_and_wrap_sandbox_html(tricky_html)
    assert "evil.test" not in wrapped
    assert "src='about:blank'" in wrapped
    assert wrapped.startswith("<!DOCTYPE html><html><head>")


def test_sandbox_endpoint_csp_and_document_403(tmp_path: Path) -> None:
    cfg = ServerConfig(data_dir=tmp_path, internal_secret="test-secret-123")
    app = create_app(cfg)
    rep_id = "abcdef0123456789"
    rep = CheckReport(
        report_id=rep_id,
        created_at_utc="2026-12-13T00:00:00Z",
        status="verified",
        confidence=95.0,
        overall_score=95.0,
        requested_model="claude-sonnet-5-5",
        canonical_model="claude-sonnet-5-5",
        detected_family="claude",
        claimed_family="claude",
        protocol_used="anthropic_messages",
        mode="full",
        target_host_hash="1234567890abcdef",
        headline_ru="ok",
        headline_en="ok",
        verdict_reason_ru="ok",
        verdict_reason_en="ok",
    )
    html = extract_and_wrap_sandbox_html('<html><body><canvas id="c"></canvas><script src="https://evil.test/x.js"></script><script>fetch("/api/v1/internal/stats")</script></body></html>')
    assert "https://evil.test/x.js" not in html
    assert "sandbox" not in html.lower().split("<script")[0]  # <meta> must NOT include unsupported `sandbox` directive

    app.state.store.save_report(rep, {"hexagon_ball": html}, "example.com")
    client = TestClient(app)

    # Direct top-level browser open (`Sec-Fetch-Dest: document`) MUST receive 403!
    r_doc = client.get(f"/api/v1/sandbox/{rep_id}/hexagon_ball", headers={"Sec-Fetch-Dest": "document"})
    assert r_doc.status_code == 403

    # Embedded iframe request MUST receive strict HTTP CSP `sandbox allow-scripts;` + X-Frame-Options: SAMEORIGIN
    r_frame = client.get(f"/api/v1/sandbox/{rep_id}/hexagon_ball", headers={"Sec-Fetch-Dest": "iframe"})
    assert r_frame.status_code == 200
    assert r_frame.headers["content-security-policy"] == SANDBOX_HTTP_CSP
    assert r_frame.headers["x-frame-options"] == "SAMEORIGIN"
    assert r_frame.headers["referrer-policy"] == "no-referrer"
    assert "noindex" in r_frame.headers["x-robots-tag"]
