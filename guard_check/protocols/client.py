"""Universal 4-protocol async client:
- Anthropic Messages (`/v1/messages`, `/messages`, `/v1/messages/count_tokens`, `x-api-key` / `Bearer`)
- OpenAI Chat Completions (`/v1/chat/completions`, `/chat/completions`)
- OpenAI Responses (`/v1/responses`, `/responses`)
- Google Gemini Native (`/v1beta/models/{model}:generateContent`, `:streamGenerateContent`)

All outbound traffic flows strictly through `SSRFPinnedNetworkBackend` (`follow_redirects=False`),
and all error messages / headers are scrubbed through `redact_secrets`.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from guard_check.models.catalog import ModelProfile, canonicalize_model_name, get_model_profile, infer_family
from guard_check.security.redact import redact_secrets, sanitize_headers_for_report
from guard_check.security.ssrf import SSRFBlockedError, build_safe_async_client, validate_target_url


_TRAILING_ENDPOINT_RE = re.compile(
    r"/(?:chat/completions|completions|responses|messages(?:/count_tokens)?|models)$",
    re.IGNORECASE,
)
_VERSION_TAIL_RE = re.compile(r"/v\d+(?:beta\d*|alpha\d*)?$", re.IGNORECASE)

# Hard safety caps against malicious/runaway endpoints (important under 1 GiB RAM limit)
MAX_RESPONSE_BYTES = 4 * 1024 * 1024       # 4 MiB max per non-stream or SSE response
MAX_SSE_LINE_CHARS = 512 * 1024            # 512 KiB max per single SSE line


class ResponseTooLargeError(ValueError):
    """Raised when an upstream response exceeds MAX_RESPONSE_BYTES."""


def normalize_base_url(raw_url: str) -> str:
    s = (raw_url or "").strip().rstrip("/")
    if not s:
        return ""
    if "://" not in s:
        s = "https://" + s
    s = _TRAILING_ENDPOINT_RE.sub("", s).rstrip("/")
    return s


def _join_versioned(base: str, suffix: str, default_ver: str = "/v1") -> str:
    b = base.rstrip("/")
    if _VERSION_TAIL_RE.search(b):
        return f"{b}{suffix}"
    return f"{b}{default_ver}{suffix}"


@dataclass
class UnifiedResponse:
    status_code: int
    protocol: str
    latency_ms: float
    ttft_ms: float | None = None
    text: str = ""
    thinking_blocks: list[dict[str, Any]] = field(default_factory=list)
    full_content_blocks: list[dict[str, Any]] = field(default_factory=list)
    reasoning_content: str = ""
    encrypted_items: list[dict[str, Any]] = field(default_factory=list)
    responses_output: list[dict[str, Any]] = field(default_factory=list)
    thought_signatures: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    model_echo: str | None = None
    response_id: str | None = None
    system_fingerprint: str | None = None
    service_tier: str | None = None
    stop_reason: str | None = None
    logprobs: Any = None
    headers: dict[str, str] = field(default_factory=dict)
    sse_event_types: list[str] = field(default_factory=list)
    chunk_timestamps_ms: list[float] = field(default_factory=list)
    reasoning_chunk_timestamps_ms: list[float] = field(default_factory=list)
    all_chunk_timestamps_ms: list[float] = field(default_factory=list)
    raw_keys: list[str] = field(default_factory=list)
    error_message: str | None = None
    raw_body_snippet: str = ""


class UniversalAPIClient:
    """Stateless per-run async client holding user API key strictly in RAM."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        deny_cidrs: tuple = (),
        allow_insecure_local_test: bool = False,
        timeout_read: float = 240.0,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        validate_target_url(self.base_url, deny_cidrs=deny_cidrs, allow_insecure_local_test=allow_insecure_local_test)
        self.parsed = urlparse(self.base_url)
        self.host = (self.parsed.hostname or "").lower()
        self._api_key = api_key
        self._client = build_safe_async_client(
            deny_cidrs=deny_cidrs,
            allow_insecure_local_test=allow_insecure_local_test,
            timeout_read=timeout_read,
        )
        self._anthropic_use_bearer = False
        self.protocol_fallback_info: dict[str, Any] | None = None

    async def __aenter__(self) -> "UniversalAPIClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    def _anthropic_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        if self._anthropic_use_bearer:
            h["Authorization"] = f"Bearer {self._api_key}"
        else:
            h["x-api-key"] = self._api_key
        if extra:
            h.update(extra)
        return h

    def _bearer_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self._api_key}",
            "content-type": "application/json",
        }
        if extra:
            h.update(extra)
        return h

    def _gemini_headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._api_key,
            "content-type": "application/json",
        }

    def _fmt_exc(self, exc: Exception) -> str:
        raw = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        return redact_secrets(raw, self._api_key)

    def _extract_error(self, status: int, body: Any, raw_text: str) -> str:
        msg = ""
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or err.get("type") or err)
            elif isinstance(err, str):
                msg = err
            elif body.get("message"):
                msg = str(body["message"])
            elif body.get("detail"):
                msg = str(body["detail"])
        if not msg:
            msg = raw_text[:300] or f"HTTP {status}"
        return redact_secrets(msg, self._api_key)

    async def _bounded_request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json_body: dict[str, Any] | None = None,
        max_bytes: int = MAX_RESPONSE_BYTES,
    ) -> tuple[int, dict[str, str], bytes]:
        """Execute a non-streaming HTTP request while strictly bounding memory to `max_bytes`."""
        async with self._client.stream(method, url, headers=headers, json=json_body) as resp:
            hdrs = dict(resp.headers)
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise ResponseTooLargeError(f"Upstream response exceeded {max_bytes // (1024 * 1024)} MiB safety limit")
                chunks.append(chunk)
            return resp.status_code, hdrs, b"".join(chunks)

    @staticmethod
    async def _read_bounded_bytes(resp: httpx.Response, max_bytes: int = 256 * 1024) -> bytes:
        """Read an error/non-200 body from a streamed response with a strict memory cap."""
        chunks: list[bytes] = []
        total = 0
        async for chunk in resp.aiter_bytes():
            if total + len(chunk) > max_bytes:
                rem = max(0, max_bytes - total)
                if rem:
                    chunks.append(chunk[:rem])
                break
            chunks.append(chunk)
            total += len(chunk)
        return b"".join(chunks)

    @staticmethod
    def _safe_json_loads(raw_bytes: bytes, content_type: str = "") -> tuple[Any, str]:
        text = raw_bytes.decode("utf-8", errors="replace")
        if "json" in content_type.lower() or text.lstrip().startswith(("{", "[")):
            try:
                return json.loads(text), text
            except (ValueError, TypeError):
                return {}, text
        return {}, text

    async def discover_models(self, protocol: str = "auto") -> dict[str, Any]:
        """Try discovering models via /v1/models (Bearer / x-api-key) or Gemini /v1beta/models."""
        candidates: list[tuple[str, dict[str, str], str]] = []
        if protocol == "gemini_native" or "googleapis.com" in self.host:
            candidates.append((_join_versioned(self.base_url, "/models", "/v1beta"), self._gemini_headers(), "gemini_native"))
        if protocol == "anthropic_messages" or "anthropic.com" in self.host:
            candidates.append((_join_versioned(self.base_url, "/models?limit=100", "/v1"), self._anthropic_headers(), "anthropic_messages"))
        candidates.append((_join_versioned(self.base_url, "/models", "/v1"), self._bearer_headers(), "openai_chat"))
        candidates.append((_join_versioned(self.base_url, "/models?limit=100", "/v1"), self._anthropic_headers(), "anthropic_messages"))
        candidates.append((_join_versioned(self.base_url, "/models", "/v1beta"), self._gemini_headers(), "gemini_native"))

        seen_urls: set[tuple[str, str]] = set()
        last_err = "Could not query /models"
        for url, hdrs, proto in candidates:
            key = (url, proto)
            if key in seen_urls:
                continue
            seen_urls.add(key)
            try:
                status, rhdrs, raw_b = await self._bounded_request("GET", url, headers=hdrs, max_bytes=2 * 1024 * 1024)
                if status != 200:
                    last_err = f"HTTP {status}"
                    continue
                data, _ = self._safe_json_loads(raw_b, rhdrs.get("content-type", ""))
                raw_ids: list[str] = []
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    for item in data["data"]:
                        if isinstance(item, dict) and item.get("id"):
                            raw_ids.append(str(item["id"]))
                elif isinstance(data, dict) and isinstance(data.get("models"), list):
                    for item in data["models"]:
                        if isinstance(item, dict) and item.get("name"):
                            raw_ids.append(str(item["name"]).removeprefix("models/"))
                if raw_ids:
                    models = [
                        {
                            "id": mid,
                            "canonical": canonicalize_model_name(mid),
                            "family": infer_family(mid),
                        }
                        for mid in sorted(set(raw_ids))
                    ]
                    return {"ok": True, "protocol_hint": proto, "count": len(models), "models": models}
            except SSRFBlockedError:
                raise
            except Exception as exc:
                last_err = self._fmt_exc(exc)
        return {"ok": False, "error": last_err, "models": []}

    async def detect_protocol(self, model: str, requested: str = "auto") -> tuple[str, UnifiedResponse]:
        """Auto-detect a working protocol for `(base_url, model)` with minimal cost."""
        self.protocol_fallback_info = None
        prof = get_model_profile(model)
        probe_mt = max(32, prof.min_output_headroom // 4)
        if requested != "auto":
            resp = await self.send_simple_with_retry(requested, model, "Reply with OK.", max_tokens=probe_mt)
            return requested, resp
        order: list[str] = []
        if "anthropic.com" in self.host:
            order = ["anthropic_messages", "openai_chat"]
        elif "googleapis.com" in self.host:
            order = ["gemini_native", "openai_chat"]
        elif "openai.com" in self.host:
            order = ["openai_responses", "openai_chat"]
        elif prof.family == "claude":
            order = ["anthropic_messages", "openai_chat", "openai_responses"]
        elif prof.family == "openai":
            order = ["openai_responses", "openai_chat"]
        elif prof.family == "gemini":
            order = ["openai_chat", "gemini_native", "openai_responses"]
        else:
            order = ["openai_chat", "openai_responses", "anthropic_messages"]

        last_resp = UnifiedResponse(status_code=0, protocol=order[0], latency_ms=0.0, error_message="No protocol succeeded")
        attempts: list[tuple[str, UnifiedResponse]] = []
        first_proto = order[0]
        first_status: int | None = None
        first_err: str | None = None
        for idx_p, proto in enumerate(order):
            resp = await self.send_simple_with_retry(proto, model, "Reply with OK.", max_tokens=probe_mt)
            last_resp = resp
            if resp.status_code == 200:
                if idx_p > 0 and not (prof.family == "gemini" and proto == "gemini_native"):
                    self.protocol_fallback_info = {
                        "native_protocol": first_proto,
                        "native_status": first_status,
                        "native_error": first_err,
                        "used_protocol": proto,
                    }
                return proto, resp
            # On 401/403 with Anthropic x-api-key, retry once with Bearer
            if proto == "anthropic_messages" and resp.status_code in (401, 403) and not self._anthropic_use_bearer:
                self._anthropic_use_bearer = True
                resp2 = await self.send_simple_with_retry(proto, model, "Reply with OK.", max_tokens=64)
                if resp2.status_code == 200:
                    if idx_p > 0:
                        self.protocol_fallback_info = {
                            "native_protocol": first_proto,
                            "native_status": first_status,
                            "native_error": first_err,
                            "used_protocol": proto,
                        }
                    return proto, resp2
                if resp2.status_code == 402:
                    return proto, resp2
                self._anthropic_use_bearer = False
            attempts.append((proto, resp))
            if idx_p == 0:
                first_status = resp.status_code
                first_err = (resp.error_message or "")[:200] or None
            # Insufficient balance (402) applies to the whole account — do not waste requests on fallback protocols
            if resp.status_code == 402:
                return proto, resp
            # If auth failed across a valid endpoint, keep trying alternate protocols (some relays only serve Bearer on /v1/chat/completions)
        if attempts:
            first_p, first_r = attempts[0]
            if first_r.status_code not in (0, 404, 405):
                return first_p, first_r
            for p_cand, r_cand in attempts[1:]:
                if r_cand.status_code not in (0, 404, 405):
                    return p_cand, r_cand
            return first_p, first_r
        return last_resp.protocol, last_resp

    async def send_simple(
        self,
        protocol: str,
        model: str,
        user_text: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> UnifiedResponse:
        prof = get_model_profile(model)
        mt = max_tokens if max_tokens is not None else max(256, prof.min_output_headroom)
        if protocol == "anthropic_messages":
            payload: dict[str, Any] = {
                "model": model,
                "max_tokens": mt,
                "messages": [{"role": "user", "content": user_text}],
            }
            if system:
                payload["system"] = system
            if extra:
                payload.update(extra)
            return await self.call_anthropic(payload, stream=stream)
        elif protocol == "openai_responses":
            inp: list[dict[str, Any]] = []
            if system:
                inp.append({"role": "system", "content": system})
            inp.append({"role": "user", "content": user_text})
            payload = {
                "model": model,
                "store": False,
                "max_output_tokens": mt,
                "input": inp,
            }
            if extra:
                payload.update(extra)
            return await self.call_openai_responses(payload, stream=stream)
        elif protocol == "gemini_native":
            payload = {
                "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                "generationConfig": {"maxOutputTokens": mt},
            }
            if system:
                payload["systemInstruction"] = {"parts": [{"text": system}]}
            if extra:
                payload.update(extra)
            return await self.call_gemini_native(model, payload, stream=stream)
        else:
            msgs: list[dict[str, Any]] = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": user_text})
            payload = {"model": model, "messages": msgs}
            payload[prof.max_tokens_field] = mt
            if extra:
                payload.update(extra)
            return await self.call_openai_chat(payload, stream=stream)

    async def send_simple_with_retry(
        self,
        protocol: str,
        model: str,
        user_text: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        extra: dict[str, Any] | None = None,
        max_retries: int = 2,
    ) -> UnifiedResponse:
        """Bounded retry wrapper for transient HTTP 429 / 503 bursts (honors Retry-After)."""
        resp = await self.send_simple(
            protocol, model, user_text,
            system=system, max_tokens=max_tokens, stream=stream, extra=extra,
        )
        for attempt in range(max_retries):
            if resp.status_code not in (429, 503):
                return resp
            delay = 1.2 * (attempt + 1)
            ra = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
            if ra:
                try:
                    delay = float(ra)
                except ValueError:
                    pass
            await asyncio.sleep(max(0.4, min(8.0, delay)))
            resp = await self.send_simple(
                protocol, model, user_text,
                system=system, max_tokens=max_tokens, stream=stream, extra=extra,
            )
        return resp

    async def count_tokens_anthropic(self, payload: dict[str, Any]) -> tuple[int, int | None, str | None]:
        url = _join_versioned(self.base_url, "/messages/count_tokens", "/v1")
        try:
            status, rhdrs, raw_b = await self._bounded_request("POST", url, headers=self._anthropic_headers(), json_body=payload, max_bytes=256 * 1024)
            b, raw_text = self._safe_json_loads(raw_b, rhdrs.get("content-type", ""))
            if status == 200 and isinstance(b, dict) and "input_tokens" in b:
                return 200, int(b["input_tokens"]), None
            return status, None, self._extract_error(status, b, raw_text)
        except SSRFBlockedError:
            raise
        except Exception as exc:
            return 0, None, self._fmt_exc(exc)

    async def call_anthropic(
        self,
        payload: dict[str, Any],
        *,
        stream: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> UnifiedResponse:
        url = _join_versioned(self.base_url, "/messages", "/v1")
        hdrs = self._anthropic_headers(extra_headers)
        body_payload = dict(payload)
        t0 = time.perf_counter()
        if not stream:
            body_payload.pop("stream", None)
            try:
                status, rhdrs, raw_b = await self._bounded_request("POST", url, headers=hdrs, json_body=body_payload)
            except SSRFBlockedError:
                raise
            except Exception as exc:
                return UnifiedResponse(0, "anthropic_messages", round((time.perf_counter() - t0) * 1000, 1), error_message=self._fmt_exc(exc))
            dt = round((time.perf_counter() - t0) * 1000, 1)
            b, raw_text = self._safe_json_loads(raw_b, rhdrs.get("content-type", ""))
            if status != 200 or not isinstance(b, dict) or not b:
                return UnifiedResponse(
                    status, "anthropic_messages", dt,
                    headers=sanitize_headers_for_report(rhdrs, self._api_key),
                    error_message=self._extract_error(status, b, raw_text),
                    raw_body_snippet=redact_secrets(raw_text[:300], self._api_key),
                )
            if b.get("type") == "error" or not isinstance(b.get("content"), list):
                err_msg = (
                    self._extract_error(status, b, raw_text)
                    if b.get("type") == "error" or b.get("error")
                    else "Unexpected HTTP 200 JSON payload (not an Anthropic Messages response)"
                )
                return UnifiedResponse(
                    0, "anthropic_messages", dt,
                    headers=sanitize_headers_for_report(rhdrs, self._api_key),
                    error_message=err_msg,
                    raw_body_snippet=redact_secrets(raw_text[:300], self._api_key),
                )
            blocks = b.get("content") if isinstance(b.get("content"), list) else []
            text = "".join(blk.get("text", "") for blk in blocks if isinstance(blk, dict) and blk.get("type") == "text")
            thinking = [blk for blk in blocks if isinstance(blk, dict) and blk.get("type") in ("thinking", "redacted_thinking")]
            tools = [blk for blk in blocks if isinstance(blk, dict) and blk.get("type") == "tool_use"]
            return UnifiedResponse(
                status_code=200,
                protocol="anthropic_messages",
                latency_ms=dt,
                text=text,
                thinking_blocks=thinking,
                full_content_blocks=blocks,
                tool_calls=tools,
                usage=b.get("usage") if isinstance(b.get("usage"), dict) else {},
                model_echo=b.get("model"),
                response_id=b.get("id"),
                service_tier=(b.get("usage") or {}).get("service_tier") if isinstance(b.get("usage"), dict) else None,
                stop_reason=b.get("stop_reason"),
                headers=sanitize_headers_for_report(rhdrs, self._api_key),
                raw_keys=sorted(b.keys()),
            )

        body_payload["stream"] = True
        ttft: float | None = None
        chunks_ms: list[float] = []
        think_chunks_ms: list[float] = []
        all_chunks_ms: list[float] = []
        ev_types: list[str] = []
        text_parts: list[str] = []
        think_parts: list[str] = []
        usage: dict[str, Any] = {}
        model_echo = None
        resp_id = None
        stop_reason = None
        try:
            async with self._client.stream("POST", url, headers=hdrs, json=body_payload) as resp:
                hdr_clean = sanitize_headers_for_report(dict(resp.headers), self._api_key)
                if resp.status_code != 200:
                    raw = (await self._read_bounded_bytes(resp)).decode("utf-8", errors="replace")
                    try:
                        b = json.loads(raw)
                    except Exception:
                        b = {}
                    return UnifiedResponse(
                        resp.status_code, "anthropic_messages", round((time.perf_counter() - t0) * 1000, 1),
                        headers=hdr_clean, error_message=self._extract_error(resp.status_code, b, raw),
                    )
                sse_bytes = 0
                valid_sse_frames = 0
                async for line in resp.aiter_lines():
                    sse_bytes += len(line)
                    if len(line) > MAX_SSE_LINE_CHARS or sse_bytes > MAX_RESPONSE_BYTES:
                        raise ResponseTooLargeError("SSE stream exceeded safety size limit")
                    if line.startswith("event:"):
                        ev_types.append(line.split(":", 1)[1].strip())
                    elif line.startswith("data:"):
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            ev = json.loads(raw)
                        except Exception:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        et = ev.get("type")
                        if et in ("message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"):
                            valid_sse_frames += 1
                        if et == "message_start" and isinstance(ev.get("message"), dict):
                            msg = ev["message"]
                            model_echo = msg.get("model")
                            resp_id = msg.get("id")
                            if isinstance(msg.get("usage"), dict):
                                usage.update(msg["usage"])
                        elif et == "content_block_delta":
                            delta = ev.get("delta") or {}
                            if delta.get("type") == "text_delta" and delta.get("text"):
                                now_ms = round((time.perf_counter() - t0) * 1000, 2)
                                if ttft is None:
                                    ttft = now_ms
                                chunks_ms.append(now_ms)
                                all_chunks_ms.append(now_ms)
                                text_parts.append(delta["text"])
                            elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                                now_ms = round((time.perf_counter() - t0) * 1000, 2)
                                think_chunks_ms.append(now_ms)
                                all_chunks_ms.append(now_ms)
                                think_parts.append(str(delta["thinking"]))
                        elif et == "message_delta":
                            if isinstance(ev.get("delta"), dict) and ev["delta"].get("stop_reason"):
                                stop_reason = ev["delta"]["stop_reason"]
                            if isinstance(ev.get("usage"), dict):
                                usage.update(ev["usage"])
            if valid_sse_frames == 0:
                return UnifiedResponse(
                    0, "anthropic_messages", round((time.perf_counter() - t0) * 1000, 1),
                    headers=hdr_clean,
                    error_message="Endpoint returned HTTP 200 without valid Anthropic SSE events",
                )
            effective_chunks = chunks_ms or think_chunks_ms
            effective_ttft = all_chunks_ms[0] if all_chunks_ms else ttft
            return UnifiedResponse(
                status_code=200,
                protocol="anthropic_messages",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                ttft_ms=effective_ttft,
                text="".join(text_parts),
                reasoning_content="".join(think_parts),
                usage=usage,
                model_echo=model_echo,
                response_id=resp_id,
                stop_reason=stop_reason,
                headers=hdr_clean,
                sse_event_types=sorted(set(ev_types)),
                chunk_timestamps_ms=effective_chunks,
                reasoning_chunk_timestamps_ms=think_chunks_ms,
                all_chunk_timestamps_ms=all_chunks_ms,
            )
        except SSRFBlockedError:
            raise
        except Exception as exc:
            return UnifiedResponse(0, "anthropic_messages", round((time.perf_counter() - t0) * 1000, 1), error_message=self._fmt_exc(exc))

    async def call_openai_chat(
        self,
        payload: dict[str, Any],
        *,
        stream: bool = False,
        _allow_stream_options: bool = True,
    ) -> UnifiedResponse:
        url = _join_versioned(self.base_url, "/chat/completions", "/v1")
        hdrs = self._bearer_headers()
        body_payload = dict(payload)
        t0 = time.perf_counter()
        if not stream:
            body_payload.pop("stream", None)
            try:
                status, rhdrs, raw_b = await self._bounded_request("POST", url, headers=hdrs, json_body=body_payload)
            except SSRFBlockedError:
                raise
            except Exception as exc:
                return UnifiedResponse(0, "openai_chat", round((time.perf_counter() - t0) * 1000, 1), error_message=self._fmt_exc(exc))
            dt = round((time.perf_counter() - t0) * 1000, 1)
            b, raw_text = self._safe_json_loads(raw_b, rhdrs.get("content-type", ""))
            if status != 200 or not isinstance(b, dict) or not b:
                return UnifiedResponse(
                    status, "openai_chat", dt,
                    headers=sanitize_headers_for_report(rhdrs, self._api_key),
                    error_message=self._extract_error(status, b, raw_text),
                    raw_body_snippet=redact_secrets(raw_text[:300], self._api_key),
                )
            choices = b.get("choices")
            if (
                b.get("error") is not None
                or not isinstance(choices, list)
                or len(choices) == 0
                or not isinstance(choices[0], dict)
                or not isinstance(choices[0].get("message"), dict)
            ):
                err_msg = (
                    self._extract_error(status, b, raw_text)
                    if b.get("error") is not None
                    else "Unexpected HTTP 200 JSON payload (not an OpenAI Chat Completions response)"
                )
                return UnifiedResponse(
                    0, "openai_chat", dt,
                    headers=sanitize_headers_for_report(rhdrs, self._api_key),
                    error_message=err_msg,
                    raw_body_snippet=redact_secrets(raw_text[:300], self._api_key),
                )
            ch0 = choices[0]
            msg = ch0["message"]
            return UnifiedResponse(
                status_code=200,
                protocol="openai_chat",
                latency_ms=dt,
                text=str(msg.get("content") or ""),
                reasoning_content=str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
                tool_calls=msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else [],
                usage=b.get("usage") if isinstance(b.get("usage"), dict) else {},
                model_echo=b.get("model"),
                response_id=b.get("id"),
                system_fingerprint=b.get("system_fingerprint"),
                service_tier=b.get("service_tier"),
                stop_reason=ch0.get("finish_reason"),
                logprobs=ch0.get("logprobs"),
                headers=sanitize_headers_for_report(rhdrs, self._api_key),
                raw_keys=sorted(set(list(b.keys()) + list(msg.keys()))),
            )

        body_payload["stream"] = True
        if _allow_stream_options:
            body_payload.setdefault("stream_options", {"include_usage": True})
        else:
            body_payload.pop("stream_options", None)
        ttft: float | None = None
        chunks_ms: list[float] = []
        reason_chunks_ms: list[float] = []
        all_chunks_ms: list[float] = []
        text_parts: list[str] = []
        reason_parts: list[str] = []
        usage: dict[str, Any] = {}
        model_echo = None
        resp_id = None
        fp = None
        stop_reason = None
        retry_without_stream_options = False
        try:
            async with self._client.stream("POST", url, headers=hdrs, json=body_payload) as resp:
                hdr_clean = sanitize_headers_for_report(dict(resp.headers), self._api_key)
                if resp.status_code != 200:
                    raw = (await self._read_bounded_bytes(resp)).decode("utf-8", errors="replace")
                    try:
                        b = json.loads(raw)
                    except Exception:
                        b = {}
                    # Retry ONCE without stream_options after exiting the stream context cleanly
                    if resp.status_code == 400 and _allow_stream_options and "stream_options" in body_payload:
                        retry_without_stream_options = True
                    else:
                        return UnifiedResponse(
                            resp.status_code, "openai_chat", round((time.perf_counter() - t0) * 1000, 1),
                            headers=hdr_clean, error_message=self._extract_error(resp.status_code, b, raw),
                        )
                if not retry_without_stream_options:
                    sse_bytes = 0
                    valid_sse_frames = 0
                    async for line in resp.aiter_lines():
                        sse_bytes += len(line)
                        if len(line) > MAX_SSE_LINE_CHARS or sse_bytes > MAX_RESPONSE_BYTES:
                            raise ResponseTooLargeError("SSE stream exceeded safety size limit")
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            ev = json.loads(raw)
                        except Exception:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        if isinstance(ev.get("choices"), list) or isinstance(ev.get("usage"), dict):
                            valid_sse_frames += 1
                        if ev.get("id") and not resp_id:
                            resp_id = ev["id"]
                        if ev.get("model") and not model_echo:
                            model_echo = ev["model"]
                        if ev.get("system_fingerprint") and not fp:
                            fp = ev["system_fingerprint"]
                        if isinstance(ev.get("usage"), dict) and ev["usage"]:
                            usage = ev["usage"]
                        ch = ev.get("choices") or []
                        if ch and isinstance(ch[0], dict):
                            if ch[0].get("finish_reason"):
                                stop_reason = ch[0]["finish_reason"]
                            delta = ch[0].get("delta") or {}
                            c = delta.get("content")
                            if c:
                                now_ms = round((time.perf_counter() - t0) * 1000, 2)
                                if ttft is None:
                                    ttft = now_ms
                                chunks_ms.append(now_ms)
                                all_chunks_ms.append(now_ms)
                                text_parts.append(str(c))
                            rc = delta.get("reasoning_content") or delta.get("reasoning")
                            if rc:
                                now_ms = round((time.perf_counter() - t0) * 1000, 2)
                                reason_chunks_ms.append(now_ms)
                                if not c:
                                    all_chunks_ms.append(now_ms)
                                reason_parts.append(str(rc))
            if retry_without_stream_options:
                bp2 = dict(body_payload)
                bp2.pop("stream_options", None)
                return await self.call_openai_chat(bp2, stream=True, _allow_stream_options=False)
            if valid_sse_frames == 0:
                return UnifiedResponse(
                    0, "openai_chat", round((time.perf_counter() - t0) * 1000, 1),
                    headers=hdr_clean,
                    error_message="Endpoint returned HTTP 200 without valid OpenAI Chat SSE events",
                )
            eff_chunks = chunks_ms or reason_chunks_ms
            eff_ttft = all_chunks_ms[0] if all_chunks_ms else ttft
            return UnifiedResponse(
                status_code=200,
                protocol="openai_chat",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                ttft_ms=eff_ttft,
                text="".join(text_parts),
                reasoning_content="".join(reason_parts),
                usage=usage,
                model_echo=model_echo,
                response_id=resp_id,
                system_fingerprint=fp,
                stop_reason=stop_reason,
                headers=hdr_clean,
                chunk_timestamps_ms=eff_chunks,
                reasoning_chunk_timestamps_ms=reason_chunks_ms,
                all_chunk_timestamps_ms=all_chunks_ms,
            )
        except SSRFBlockedError:
            raise
        except Exception as exc:
            return UnifiedResponse(0, "openai_chat", round((time.perf_counter() - t0) * 1000, 1), error_message=self._fmt_exc(exc))

    async def call_openai_responses(self, payload: dict[str, Any], *, stream: bool = False) -> UnifiedResponse:
        url = _join_versioned(self.base_url, "/responses", "/v1")
        hdrs = self._bearer_headers()
        body_payload = dict(payload)
        t0 = time.perf_counter()
        if not stream:
            body_payload.pop("stream", None)
            try:
                status, rhdrs, raw_b = await self._bounded_request("POST", url, headers=hdrs, json_body=body_payload)
            except SSRFBlockedError:
                raise
            except Exception as exc:
                return UnifiedResponse(0, "openai_responses", round((time.perf_counter() - t0) * 1000, 1), error_message=self._fmt_exc(exc))
            dt = round((time.perf_counter() - t0) * 1000, 1)
            b, raw_text = self._safe_json_loads(raw_b, rhdrs.get("content-type", ""))
            if status != 200 or not isinstance(b, dict) or not b:
                return UnifiedResponse(
                    status, "openai_responses", dt,
                    headers=sanitize_headers_for_report(rhdrs, self._api_key),
                    error_message=self._extract_error(status, b, raw_text),
                    raw_body_snippet=redact_secrets(raw_text[:300], self._api_key),
                )
            if b.get("error") is not None or b.get("status") == "failed" or not isinstance(b.get("output"), list):
                err_msg = (
                    self._extract_error(status, b, raw_text)
                    if b.get("error") is not None or b.get("status") == "failed"
                    else "Unexpected HTTP 200 JSON payload (not an OpenAI Responses payload)"
                )
                return UnifiedResponse(
                    0, "openai_responses", dt,
                    headers=sanitize_headers_for_report(rhdrs, self._api_key),
                    error_message=err_msg,
                    raw_body_snippet=redact_secrets(raw_text[:300], self._api_key),
                )
            output = b["output"]
            texts: list[str] = []
            enc_items: list[dict[str, Any]] = []
            tools: list[dict[str, Any]] = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "reasoning" and item.get("encrypted_content"):
                    enc_items.append(item)
                elif item.get("type") == "function_call":
                    tools.append(item)
                elif item.get("type") == "message":
                    for c in item.get("content") or []:
                        if isinstance(c, dict) and c.get("type") in ("output_text", "text") and c.get("text"):
                            texts.append(str(c["text"]))
            return UnifiedResponse(
                status_code=200,
                protocol="openai_responses",
                latency_ms=dt,
                text="".join(texts),
                encrypted_items=enc_items,
                responses_output=output,
                tool_calls=tools,
                usage=b.get("usage") if isinstance(b.get("usage"), dict) else {},
                model_echo=b.get("model"),
                response_id=b.get("id"),
                service_tier=b.get("service_tier"),
                stop_reason=b.get("status"),
                headers=sanitize_headers_for_report(rhdrs, self._api_key),
                raw_keys=sorted(b.keys()),
            )

        body_payload["stream"] = True
        ttft: float | None = None
        chunks_ms: list[float] = []
        reason_chunks_ms: list[float] = []
        all_chunks_ms: list[float] = []
        ev_types: list[str] = []
        texts: list[str] = []
        reason_parts: list[str] = []
        usage: dict[str, Any] = {}
        model_echo = None
        resp_id = None
        stop_reason = None
        try:
            async with self._client.stream("POST", url, headers=hdrs, json=body_payload) as resp:
                hdr_clean = sanitize_headers_for_report(dict(resp.headers), self._api_key)
                if resp.status_code != 200:
                    raw = (await self._read_bounded_bytes(resp)).decode("utf-8", errors="replace")
                    try:
                        b = json.loads(raw)
                    except Exception:
                        b = {}
                    return UnifiedResponse(
                        resp.status_code, "openai_responses", round((time.perf_counter() - t0) * 1000, 1),
                        headers=hdr_clean, error_message=self._extract_error(resp.status_code, b, raw),
                    )
                sse_bytes = 0
                valid_sse_frames = 0
                async for line in resp.aiter_lines():
                    sse_bytes += len(line)
                    if len(line) > MAX_SSE_LINE_CHARS or sse_bytes > MAX_RESPONSE_BYTES:
                        raise ResponseTooLargeError("SSE stream exceeded safety size limit")
                    if line.startswith("event:"):
                        ev_types.append(line.split(":", 1)[1].strip())
                    elif line.startswith("data:"):
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            ev = json.loads(raw)
                        except Exception:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        et = ev.get("type")
                        if et == "response.failed":
                            rr_fail = ev.get("response") if isinstance(ev.get("response"), dict) else {}
                            err_msg = self._extract_error(0, rr_fail if rr_fail else ev, raw)
                            return UnifiedResponse(
                                0, "openai_responses", round((time.perf_counter() - t0) * 1000, 1),
                                headers=hdr_clean,
                                error_message=err_msg,
                            )
                        if isinstance(et, str) and et.startswith("response."):
                            valid_sse_frames += 1
                        if et == "response.output_text.delta" and ev.get("delta"):
                            now_ms = round((time.perf_counter() - t0) * 1000, 2)
                            if ttft is None:
                                ttft = now_ms
                            chunks_ms.append(now_ms)
                            all_chunks_ms.append(now_ms)
                            texts.append(str(ev["delta"]))
                        elif et in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta") and ev.get("delta"):
                            now_ms = round((time.perf_counter() - t0) * 1000, 2)
                            reason_chunks_ms.append(now_ms)
                            all_chunks_ms.append(now_ms)
                            reason_parts.append(str(ev["delta"]))
                        elif et in ("response.completed", "response.incomplete", "response.created") and isinstance(ev.get("response"), dict):
                            rr = ev["response"]
                            model_echo = rr.get("model") or model_echo
                            resp_id = rr.get("id") or resp_id
                            if rr.get("status"):
                                stop_reason = rr["status"]
                            if isinstance(rr.get("usage"), dict):
                                usage = rr["usage"]
            if valid_sse_frames == 0:
                return UnifiedResponse(
                    0, "openai_responses", round((time.perf_counter() - t0) * 1000, 1),
                    headers=hdr_clean,
                    error_message="Endpoint returned HTTP 200 without valid OpenAI Responses SSE events",
                )
            eff_chunks = chunks_ms or reason_chunks_ms
            eff_ttft = all_chunks_ms[0] if all_chunks_ms else ttft
            return UnifiedResponse(
                status_code=200,
                protocol="openai_responses",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                ttft_ms=eff_ttft,
                text="".join(texts),
                reasoning_content="".join(reason_parts),
                usage=usage,
                model_echo=model_echo,
                response_id=resp_id,
                stop_reason=stop_reason,
                headers=hdr_clean,
                sse_event_types=sorted(set(ev_types)),
                chunk_timestamps_ms=eff_chunks,
                reasoning_chunk_timestamps_ms=reason_chunks_ms,
                all_chunk_timestamps_ms=all_chunks_ms,
            )
        except SSRFBlockedError:
            raise
        except Exception as exc:
            return UnifiedResponse(0, "openai_responses", round((time.perf_counter() - t0) * 1000, 1), error_message=self._fmt_exc(exc))

    async def call_gemini_native(self, model: str, payload: dict[str, Any], *, stream: bool = False) -> UnifiedResponse:
        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        clean_m = model.removeprefix("models/")
        quoted_m = quote(clean_m, safe="-._~")
        url = _join_versioned(self.base_url, f"/models/{quoted_m}:{action}", "/v1beta")
        hdrs = self._gemini_headers()
        t0 = time.perf_counter()
        if not stream:
            try:
                status, rhdrs, raw_b = await self._bounded_request("POST", url, headers=hdrs, json_body=payload)
            except SSRFBlockedError:
                raise
            except Exception as exc:
                return UnifiedResponse(0, "gemini_native", round((time.perf_counter() - t0) * 1000, 1), error_message=self._fmt_exc(exc))
            dt = round((time.perf_counter() - t0) * 1000, 1)
            b, raw_text = self._safe_json_loads(raw_b, rhdrs.get("content-type", ""))
            if status != 200 or not isinstance(b, dict) or not b:
                return UnifiedResponse(
                    status, "gemini_native", dt,
                    headers=sanitize_headers_for_report(rhdrs, self._api_key),
                    error_message=self._extract_error(status, b, raw_text),
                )
            cands = b.get("candidates")
            if b.get("error") is not None or not isinstance(cands, list) or len(cands) == 0 or not isinstance(cands[0], dict):
                pf = b.get("promptFeedback") if isinstance(b.get("promptFeedback"), dict) else None
                if b.get("error") is not None:
                    err_msg = self._extract_error(status, b, raw_text)
                elif pf and pf.get("blockReason"):
                    err_msg = f"Gemini prompt blocked (safety/promptFeedback: {pf.get('blockReason')})"
                else:
                    err_msg = "Unexpected HTTP 200 JSON payload (not a Gemini generateContent response)"
                return UnifiedResponse(
                    0, "gemini_native", dt,
                    headers=sanitize_headers_for_report(rhdrs, self._api_key),
                    error_message=err_msg,
                    raw_body_snippet=redact_secrets(raw_text[:300], self._api_key),
                )
            parts = ((cands[0].get("content") or {}).get("parts") or []) if isinstance(cands[0].get("content"), dict) else []
            texts: list[str] = []
            sigs: list[str] = []
            tools: list[dict[str, Any]] = []
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if p.get("thoughtSignature"):
                    sigs.append(str(p["thoughtSignature"]))
                if p.get("functionCall"):
                    tools.append(p["functionCall"])
                if p.get("text") and not p.get("thought"):
                    texts.append(str(p["text"]))
            um = b.get("usageMetadata") or {}
            usage = {
                "prompt_tokens": um.get("promptTokenCount", 0),
                "completion_tokens": um.get("candidatesTokenCount", 0),
                "cached_tokens": um.get("cachedContentTokenCount", 0),
                "thoughts_tokens": um.get("thoughtsTokenCount", 0),
            }
            return UnifiedResponse(
                status_code=200,
                protocol="gemini_native",
                latency_ms=dt,
                text="".join(texts),
                full_content_blocks=parts,
                thought_signatures=sigs,
                tool_calls=tools,
                usage=usage,
                model_echo=b.get("modelVersion"),
                response_id=b.get("responseId"),
                stop_reason=cands[0].get("finishReason"),
                headers=sanitize_headers_for_report(rhdrs, self._api_key),
                raw_keys=sorted(b.keys()),
            )

        ttft: float | None = None
        chunks_ms: list[float] = []
        reason_chunks_ms: list[float] = []
        all_chunks_ms: list[float] = []
        texts: list[str] = []
        reason_parts: list[str] = []
        usage: dict[str, Any] = {}
        model_echo = None
        stop_reason = None
        try:
            async with self._client.stream("POST", url, headers=hdrs, json=payload) as resp:
                hdr_clean = sanitize_headers_for_report(dict(resp.headers), self._api_key)
                if resp.status_code != 200:
                    raw = (await self._read_bounded_bytes(resp)).decode("utf-8", errors="replace")
                    return UnifiedResponse(resp.status_code, "gemini_native", round((time.perf_counter() - t0) * 1000, 1), headers=hdr_clean, error_message=redact_secrets(raw[:300], self._api_key))
                sse_bytes = 0
                valid_sse_frames = 0
                async for line in resp.aiter_lines():
                    sse_bytes += len(line)
                    if len(line) > MAX_SSE_LINE_CHARS or sse_bytes > MAX_RESPONSE_BYTES:
                        raise ResponseTooLargeError("SSE stream exceeded safety size limit")
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    try:
                        ev = json.loads(raw)
                    except Exception:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    if isinstance(ev.get("candidates"), list) or isinstance(ev.get("usageMetadata"), dict):
                        valid_sse_frames += 1
                    model_echo = ev.get("modelVersion") or model_echo
                    if isinstance(ev.get("usageMetadata"), dict):
                        um = ev["usageMetadata"]
                        if um.get("promptTokenCount") is not None:
                            usage["prompt_tokens"] = int(um["promptTokenCount"])
                        if um.get("candidatesTokenCount") is not None:
                            usage["completion_tokens"] = int(um["candidatesTokenCount"])
                        if um.get("cachedContentTokenCount") is not None:
                            usage["cached_tokens"] = int(um["cachedContentTokenCount"])
                        if um.get("thoughtsTokenCount") is not None:
                            usage["thoughts_tokens"] = int(um["thoughtsTokenCount"])
                    cands = ev.get("candidates") or []
                    if cands and isinstance(cands[0], dict):
                        if cands[0].get("finishReason"):
                            stop_reason = cands[0]["finishReason"]
                        for p in (cands[0].get("content") or {}).get("parts") or []:
                            if isinstance(p, dict) and p.get("text"):
                                now_ms = round((time.perf_counter() - t0) * 1000, 2)
                                if p.get("thought"):
                                    reason_chunks_ms.append(now_ms)
                                    all_chunks_ms.append(now_ms)
                                    reason_parts.append(str(p["text"]))
                                else:
                                    if ttft is None:
                                        ttft = now_ms
                                    chunks_ms.append(now_ms)
                                    all_chunks_ms.append(now_ms)
                                    texts.append(str(p["text"]))
            if valid_sse_frames == 0:
                return UnifiedResponse(
                    0, "gemini_native", round((time.perf_counter() - t0) * 1000, 1),
                    headers=hdr_clean,
                    error_message="Endpoint returned HTTP 200 without valid Gemini SSE events",
                )
            eff_chunks = chunks_ms or reason_chunks_ms
            eff_ttft = all_chunks_ms[0] if all_chunks_ms else ttft
            return UnifiedResponse(
                status_code=200,
                protocol="gemini_native",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                ttft_ms=eff_ttft,
                text="".join(texts),
                reasoning_content="".join(reason_parts),
                usage=usage,
                model_echo=model_echo,
                stop_reason=stop_reason,
                headers=hdr_clean,
                chunk_timestamps_ms=eff_chunks,
                reasoning_chunk_timestamps_ms=reason_chunks_ms,
                all_chunk_timestamps_ms=all_chunks_ms,
            )
        except SSRFBlockedError:
            raise
        except Exception as exc:
            return UnifiedResponse(0, "gemini_native", round((time.perf_counter() - t0) * 1000, 1), error_message=self._fmt_exc(exc))
