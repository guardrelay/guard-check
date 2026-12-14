"""Strict XSS sanitizer for model-generated SVG and isolated HTML sandbox responses.

- SVG sanitizer: strips <script>, <foreignObject>, <iframe>, <object>, <embed>, <applet>,
  <animate>, <set>, <animateTransform>, <animateMotion>, <handler>, <!DOCTYPE>, <!ENTITY>,
  all on* event handlers, javascript:/vbscript:/data:text/html URIs, CSS escapes/comments,
  @import rules, and any external href/url(...) outside local `#id` fragments.
  Always re-parses the serialized SVG via ElementTree to guarantee valid XML (no duplicate xmlns).
- HTML sandbox: served ONLY via `/api/v1/sandbox/{id}/{test}` with strict HTTP CSP header
  `sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline';
  img-src data:; connect-src 'none'; form-action 'none'; frame-ancestors 'self'` +
  `X-Frame-Options: SAMEORIGIN` + HTTP 403 on top-level `Sec-Fetch-Dest: document`.
  Note: `<meta http-equiv="Content-Security-Policy">` intentionally omits directives unsupported
  in `<meta>` (`sandbox`, `frame-ancestors`) so browsers log zero console warnings.
"""
from __future__ import annotations

import base64
import re
import xml.etree.ElementTree as ET


SANDBOX_HTTP_CSP = (
    "sandbox allow-scripts; "
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src data:; "
    "connect-src 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'self'"
)

SANDBOX_META_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src data:; "
    "connect-src 'none'; "
    "form-action 'none'"
)

_FORBIDDEN_SVG_TAGS = {
    "script",
    "foreignobject",
    "iframe",
    "object",
    "embed",
    "applet",
    "handler",
    "animate",
    "set",
    "animatetransform",
    "animatemotion",
    "animatecolor",
    "discard",
    "audio",
    "video",
    "link",
    "meta",
    "base",
}

_DOCTYPE_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)[^>]*>", re.IGNORECASE | re.DOTALL)
_SVG_TOKEN_RE = re.compile(r"</?svg\b[^>]*>", re.IGNORECASE)
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_HEX_ESC_RE = re.compile(r"\\([0-9a-fA-F]{1,6})[ \t\r\n\f]?")
_CSS_CHAR_ESC_RE = re.compile(r"\\([^\n\r\f])")
# Match @import including quoted strings containing `{` or `}` or `;`
_CSS_IMPORT_RE = re.compile(r"""@import\b(?:\s*(?:"(?:\\.|[^"])*"|'(?:\\.|[^'])*'|[^;\n\r]))*(?:;|$)""", re.IGNORECASE | re.MULTILINE)
_CSS_URL_RE = re.compile(r"url\s*\(([^)]*)\)", re.IGNORECASE)
_CSS_DANGEROUS_FUNC_START_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_-])(?:-webkit-)?image-set|\bexpression)\s*\(",
    re.IGNORECASE,
)
_CSS_DANGEROUS_PROP_RE = re.compile(r"\b(?:-moz-binding|behavior)\s*:[^;{}]*", re.IGNORECASE)
_LOCAL_FRAGMENT_RE = re.compile(
    r"""^\s*(?:"#[A-Za-z_][A-Za-z0-9_.:-]*"|'#[A-Za-z_][A-Za-z0-9_.:-]*'|#[A-Za-z_][A-Za-z0-9_.:-]*)\s*$"""
)
_JS_SCHEME_RE = re.compile(r"^(?:javascript:|vbscript:|data:text/html)", re.IGNORECASE)
_EXT_HREF_RE = re.compile(r"^(?:https?:|//|ftp:|file:|data:)", re.IGNORECASE)


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def _decode_css_escapes(css: str) -> str:
    """Decode CSS backslash hex/char escapes and strip comments before policy matching."""
    out = _CSS_COMMENT_RE.sub("", css)

    def _hex_repl(m: re.Match[str]) -> str:
        try:
            cp = int(m.group(1), 16)
            if 0 < cp <= 0x10FFFF:
                return chr(cp)
        except ValueError:
            pass
        return ""

    # Iterate twice in case of nested/obfuscated escapes
    for _ in range(2):
        out = _CSS_HEX_ESC_RE.sub(_hex_repl, out)
        out = _CSS_CHAR_ESC_RE.sub(r"\1", out)
    return out


def _strip_balanced_css_funcs(css: str) -> tuple[str, bool]:
    """Strip balanced `image-set(...)`, `-webkit-image-set(...)`, and `expression(...)` calls
    including nested parentheses such as `image-set(url(#g) 1x, "https://evil" 2x)`."""
    changed = False
    out: list[str] = []
    pos = 0
    while True:
        m = _CSS_DANGEROUS_FUNC_START_RE.search(css, pos)
        if not m:
            out.append(css[pos:])
            break
        changed = True
        out.append(css[pos:m.start()])
        out.append("none")
        i = m.end()
        depth = 1
        in_quote = ""
        while i < len(css) and depth > 0:
            ch = css[i]
            if in_quote:
                if ch == "\\" and i + 1 < len(css):
                    i += 2
                    continue
                if ch == in_quote:
                    in_quote = ""
            else:
                if ch in ("'", '"'):
                    in_quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            i += 1
        pos = i
    return "".join(out), changed


def _sanitize_css_text(css: str) -> tuple[str, bool]:
    """Sanitize CSS inside <style> or style='' attributes.
    Strips @import, image-set(), expression(), and any url(...) that is NOT a strict local `#id` fragment.
    """
    decoded = _decode_css_escapes(css or "")
    changed = decoded != (css or "")

    cleaned, fn_changed = _strip_balanced_css_funcs(decoded)
    if fn_changed:
        changed = True

    if _CSS_DANGEROUS_PROP_RE.search(cleaned):
        cleaned = _CSS_DANGEROUS_PROP_RE.sub("none", cleaned)
        changed = True

    if _CSS_IMPORT_RE.search(cleaned):
        cleaned = _CSS_IMPORT_RE.sub("", cleaned)
        changed = True

    def _url_repl(m: re.Match[str]) -> str:
        nonlocal changed
        inner = m.group(1)
        if _LOCAL_FRAGMENT_RE.match(inner):
            return m.group(0)
        changed = True
        return "none"

    cleaned = _CSS_URL_RE.sub(_url_repl, cleaned)
    return cleaned, changed


def _mark_changed() -> str:
    return ""


def extract_svg_fragment(raw_text: str) -> str:
    """Extract the first balanced `<svg>...</svg>` block (supports nested `<svg>` elements!)."""
    text = raw_text or ""
    depth = 0
    start_idx = -1
    for m in _SVG_TOKEN_RE.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        if low.startswith("</svg"):
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx != -1:
                    return text[start_idx:m.end()]
        else:
            if depth == 0:
                start_idx = m.start()
            if not tok.rstrip().endswith("/>"):
                depth += 1
            elif depth == 0:
                return text[start_idx:m.end()]
    return ""


def sanitize_svg(raw_svg: str) -> tuple[str, dict[str, int | bool]]:
    """Parse and strictly sanitize an SVG string. Returns (clean_svg, audit_stats)."""
    stats: dict[str, int | bool] = {
        "valid_xml": False,
        "stripped_elements": 0,
        "stripped_attributes": 0,
        "stripped_doctype": 0,
        "element_count": 0,
        "primitive_count": 0,
    }
    if not raw_svg or not raw_svg.strip():
        return "", stats

    cleaned = raw_svg
    if _DOCTYPE_RE.search(cleaned):
        stats["stripped_doctype"] = len(_DOCTYPE_RE.findall(cleaned))
        cleaned = _DOCTYPE_RE.sub("", cleaned)
    cleaned = extract_svg_fragment(cleaned) or cleaned

    # Remove XML processing instructions
    cleaned = re.sub(r"<\?xml[^?]*\?>", "", cleaned, flags=re.IGNORECASE).strip()

    try:
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        root = ET.fromstring(cleaned)
    except ET.ParseError:
        return "", stats

    if _local_tag(root.tag) != "svg":
        return "", stats

    stats["valid_xml"] = True
    primitives = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line", "text"}

    def _walk(node: ET.Element) -> None:
        ltag_self = _local_tag(node.tag)

        # Collapse and strictly sanitize <style> elements (including any child/tail text!)
        if ltag_self == "style":
            full_css = "".join(node.itertext())
            for ch in list(node):
                node.remove(ch)
                stats["stripped_elements"] = int(stats["stripped_elements"]) + 1
            safe_css, changed = _sanitize_css_text(full_css)
            node.text = safe_css
            if changed:
                stats["stripped_attributes"] = int(stats["stripped_attributes"]) + 1
        else:
            # Remove forbidden children first
            for child in list(node):
                ltag = _local_tag(child.tag)
                if ltag in _FORBIDDEN_SVG_TAGS:
                    node.remove(child)
                    stats["stripped_elements"] = int(stats["stripped_elements"]) + 1
                    continue
                _walk(child)

        # Sanitize attributes on surviving node
        for attr in list(node.attrib.keys()):
            lattr = _local_tag(attr)
            val = node.attrib[attr]
            compact_val = re.sub(r"[\x00-\x20]+", "", val)
            drop = False
            if lattr.startswith("on") or lattr == "base":
                drop = True
            elif _JS_SCHEME_RE.search(compact_val):
                drop = True
            elif lattr in ("href", "src", "action", "formaction"):
                # Allow strictly local internal fragment refs (#id)
                if _EXT_HREF_RE.search(compact_val) or not compact_val.startswith("#"):
                    drop = True
            elif lattr == "style":
                safe_css, changed = _sanitize_css_text(val)
                if changed:
                    stats["stripped_attributes"] = int(stats["stripped_attributes"]) + 1
                    if safe_css.strip():
                        node.attrib[attr] = safe_css
                    else:
                        del node.attrib[attr]
                continue
            elif "url(" in _decode_css_escapes(val).lower():
                safe_val, changed = _sanitize_css_text(val)
                if changed:
                    drop = True
            if drop:
                del node.attrib[attr]
                stats["stripped_attributes"] = int(stats["stripped_attributes"]) + 1

        stats["element_count"] = int(stats["element_count"]) + 1
        if ltag_self in primitives:
            stats["primitive_count"] = int(stats["primitive_count"]) + 1

    _walk(root)

    # IMPORTANT: Only add `xmlns` attribute if ElementTree did NOT already parse a Clark-notation namespace
    # (`{http://www.w3.org/2000/svg}svg`), otherwise ET.tostring emits a duplicate `xmlns` attribute!
    if not root.tag.startswith("{") and "xmlns" not in root.attrib:
        root.set("xmlns", "http://www.w3.org/2000/svg")
    if "viewBox" not in root.attrib and "viewbox" not in {k.lower() for k in root.attrib}:
        w = root.attrib.get("width", "600").replace("px", "")
        h = root.attrib.get("height", "400").replace("px", "")
        root.set("viewBox", f"0 0 {w} {h}")

    out_svg = ET.tostring(root, encoding="unicode")
    # Final defense-in-depth assert that output is strictly valid XML with zero duplicate attributes
    try:
        ET.fromstring(out_svg)
    except ET.ParseError:
        stats["valid_xml"] = False
        return "", stats

    return out_svg, stats


def svg_to_data_uri(clean_svg: str) -> str:
    if not clean_svg:
        return ""
    b64 = base64.b64encode(clean_svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


_HTML_FENCE_RE = re.compile(r"^\s*```(?:html)?\s*\n(.*?)\n```\s*$", re.IGNORECASE | re.DOTALL)
_EXT_SRC_DQ_RE = re.compile(r'(\b(?:src|href)\s*=\s*)"\s*(?:https?:|//)[^"]*"', re.IGNORECASE)
_EXT_SRC_SQ_RE = re.compile(r"(\b(?:src|href)\s*=\s*)'\s*(?:https?:|//)[^']*'", re.IGNORECASE)
_EXT_SRC_UNQUOTED_RE = re.compile(r"""(\b(?:src|href)\s*=\s*)(?:https?:|//)[^\s>]+""", re.IGNORECASE)
_HTML_COMMENT_OR_STYLE_RE = re.compile(r"<!--.*?-->|<style\b[^>]*>.*?</style>", re.IGNORECASE | re.DOTALL)
_HEAD_TAG_RE = re.compile(r"<head\b[^>]*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<html\b[^>]*>", re.IGNORECASE)
_SCRIPT_TAG_RE = re.compile(r"<script\b", re.IGNORECASE)


def extract_and_wrap_sandbox_html(raw_text: str) -> str:
    """Extract self-contained HTML/CSS/JS test output and wrap with supported <meta> CSP
    and stripped external script/stylesheet URLs (full sandbox enforced via HTTP CSP header!).
    """
    text = (raw_text or "").strip()
    m = _HTML_FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    # Strip any external <script src="http...">, <link href='http...'>, or unquoted src=https://...
    text = _EXT_SRC_DQ_RE.sub(r'\1"about:blank"', text)
    text = _EXT_SRC_SQ_RE.sub(r"\1'about:blank'", text)
    text = _EXT_SRC_UNQUOTED_RE.sub(r'\1"about:blank"', text)
    # Remove any model-injected <meta http-equiv="Content-Security-Policy"> so ours is authoritative
    text = re.sub(r"<meta[^>]+Content-Security-Policy[^>]*>", "", text, flags=re.IGNORECASE)

    meta_tag = f'<meta http-equiv="Content-Security-Policy" content="{SANDBOX_META_CSP}">'
    # Find real <head> / <html> outside HTML comments & <style> blocks and before any <script>
    masked = _HTML_COMMENT_OR_STYLE_RE.sub(lambda mm: " " * len(mm.group(0)), text)
    script_m = _SCRIPT_TAG_RE.search(masked)
    head_m = _HEAD_TAG_RE.search(masked)
    html_m = _HTML_TAG_RE.search(masked)

    if head_m and (script_m is None or head_m.start() < script_m.start()):
        idx = head_m.end()
        text = text[:idx] + "\n" + meta_tag + text[idx:]
    elif html_m and (script_m is None or html_m.start() < script_m.start()):
        idx = html_m.end()
        text = text[:idx] + f"\n<head>{meta_tag}</head>" + text[idx:]
    else:
        text = f'<!DOCTYPE html><html><head><meta charset="utf-8">{meta_tag}</head><body>{text}</body></html>'
    return text
