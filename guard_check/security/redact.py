"""RAM-only secret redaction so user API keys can never leak into logs, reports, DB, or responses."""
from __future__ import annotations

import re

_GENERIC_KEY_RE = re.compile(
    r"(?:sk-[a-zA-Z0-9_-]{12,}|gd_[a-zA-Z0-9_-]{12,}|xai-[a-zA-Z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|Bearer\s+[A-Za-z0-9._-]{16,})"
)


def redact_secrets(text: str | None, api_key: str | None = None) -> str:
    if not text:
        return ""
    out = text
    if api_key and len(api_key) >= 6:
        out = out.replace(api_key, "[REDACTED]")
        if len(api_key) >= 12:
            out = out.replace(api_key[:10], "[REDACTED]")
            out = out.replace(api_key[-8:], "[REDACTED]")
    out = _GENERIC_KEY_RE.sub("[REDACTED]", out)
    return out


def sanitize_headers_for_report(headers: dict[str, str], api_key: str | None = None) -> dict[str, str]:
    clean: dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower()
        if any(s in kl for s in ("auth", "key", "secret", "cookie", "token", "session", "credential")):
            continue
        clean[kl] = redact_secrets(str(v)[:200], api_key)
    return clean
