"""Guard Check FastAPI server:
- Live SSE 6-layer verification (`/api/v1/checks`) with bounded concurrency semaphore
- Model discovery & pre-flight cost estimation (`/api/v1/models/discover`, GET+POST `/api/v1/estimate`)
- Permanent reports `/api/v1/reports/{hex>=12}` and side-by-side comparison `/api/v1/compare`
- Hardened `/api/v1/sandbox/{id}/{test}` with HTTP CSP `sandbox allow-scripts; ...` + `Sec-Fetch-Dest: document -> 403`
- Owner internal telemetry (`/api/v1/internal/stats`, `/api/v1/internal/pause`) guarded by `hmac.compare_digest`
- Zero API key persistence anywhere (RAM-only per request).
"""
from __future__ import annotations

import asyncio
import hmac
import html as _html
import json
import logging
import re
import time
from collections import OrderedDict, deque
from typing import Any

import anyio
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.routing import Match

from guard_check import __version__
from guard_check.config import ServerConfig
from guard_check.engine.runner import run_check_stream, run_check_sync
from guard_check.models.catalog import PROFILES_BY_ID, estimate_check_cost, load_baselines
from guard_check.models.schemas import (
    CheckMode,
    CheckRequest,
    CompareReportResponse,
    DiscoverModelsRequest,
    EstimateRequest,
    PauseRequest,
    VisualRequest,
    VisualTestKind,
    validate_model_name,
)
from guard_check.protocols.client import UniversalAPIClient
from guard_check.security.sanitizer import SANDBOX_HTTP_CSP
from guard_check.security.ssrf import SSRFBlockedError
from guard_check.storage.db import ReportStore, validate_report_id

_logger = logging.getLogger(__name__)


class _ClosingStreamingResponse(StreamingResponse):
    """StreamingResponse that guarantees `body_iterator.aclose()` under a shielded scope on disconnect."""

    async def stream_response(self, send: Any) -> None:
        try:
            await super().stream_response(send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if callable(aclose):
                with anyio.move_on_after(5.0, shield=True):
                    await aclose()


class SlidingRateLimiter:
    """Memory-bounded per-key sliding-window rate limiter (evicts stale/excess keys)."""

    def __init__(self, max_per_min: int, max_keys: int = 4096) -> None:
        self.max_per_min = max(1, max_per_min)
        self.max_keys = max(64, max_keys)
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._ops = 0

    def _prune(self, now: float) -> None:
        stale = [k for k, dq in self._hits.items() if not dq or now - dq[-1] > 60.0]
        for k in stale:
            self._hits.pop(k, None)
        while len(self._hits) >= self.max_keys:
            self._hits.popitem(last=False)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        self._ops += 1
        if self._ops % 128 == 0 or len(self._hits) >= self.max_keys:
            self._prune(now)

        dq = self._hits.get(key)
        if dq is None:
            dq = deque()
            self._hits[key] = dq
        else:
            self._hits.move_to_end(key)

        while dq and now - dq[0] > 60.0:
            dq.popleft()
        if len(dq) >= self.max_per_min:
            return False
        dq.append(now)
        return True


def create_app(config: ServerConfig | None = None) -> FastAPI:
    cfg = config or ServerConfig()
    store = ReportStore(cfg.db_path, ttl_days=cfg.report_ttl_days, max_disk_bytes=cfg.max_disk_bytes)
    limiter = SlidingRateLimiter(cfg.rate_limit_per_min)
    check_semaphore = asyncio.Semaphore(max(1, cfg.max_concurrent_checks))

    app = FastAPI(
        title="Guard Check API",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.config = cfg
    app.state.store = store

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        sanitized: list[dict[str, Any]] = []
        for err in exc.errors():
            item = dict(err)
            item.pop("input", None)
            loc = item.get("loc") or ()
            if any(str(part) == "api_key" for part in loc):
                item.pop("ctx", None)
            elif isinstance(item.get("ctx"), dict):
                item["ctx"] = {k: str(v) for k, v in item["ctx"].items()}
            sanitized.append(item)
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(sanitized)})

    def _client_ip(request: Request) -> str:
        peer = request.client.host if request.client else "unknown"
        # Trust proxy headers ONLY when the direct TCP peer is the local nginx reverse proxy
        if peer in ("127.0.0.1", "::1"):
            xri = (request.headers.get("x-real-ip") or "").strip()
            if xri:
                return xri
            xff = request.headers.get("x-forwarded-for", "")
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                # Take the rightmost IP appended by our reverse proxy (cannot be spoofed by client prefix!)
                return parts[-1]
        return peer

    def _require_internal_secret(request: Request) -> None:
        if not cfg.internal_secret:
            raise HTTPException(status_code=403, detail="Internal telemetry is disabled.")
        got = request.headers.get("x-internal-secret", "")
        if not got or not hmac.compare_digest(got, cfg.internal_secret):
            raise HTTPException(status_code=403, detail="Forbidden")

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "paused": store.is_paused()}

    @app.get("/api/v1/catalog")
    async def catalog() -> JSONResponse:
        calibrated_models = set((load_baselines().get("models") or {}).keys())
        models = [
            {
                "id": p.canonical_id,
                "family": p.family,
                "display_name": p.display_name,
                "tokenizer_family": p.tokenizer_family,
                "default_protocol": p.default_protocol,
                "calibrated": p.canonical_id in calibrated_models,
                "supports_temperature": p.supports_temperature,
                "supports_logprobs": p.supports_logprobs,
                "supports_vision": p.supports_vision,
                "thinking_mode": p.thinking_mode,
                "price_in_per_1m": p.price_in_per_1m,
                "price_out_per_1m": p.price_out_per_1m,
            }
            for p in PROFILES_BY_ID.values()
        ]
        return JSONResponse(
            {"count": len(models), "models": models},
            headers={"X-Robots-Tag": "noindex, nofollow"},
        )

    @app.post("/api/v1/estimate")
    async def estimate_post(req: EstimateRequest) -> dict[str, Any]:
        return estimate_check_cost(
            req.model,
            mode=req.mode,
            include_long_context=req.include_long_context,
            visual_test=req.visual_test,
            visual_tests=req.visual_tests,
        )

    @app.get("/api/v1/estimate")
    async def estimate_get(
        model: str = Query(..., min_length=1, max_length=160),
        mode: CheckMode = Query("full"),
        include_long_context: bool = Query(False),
        visual_test: VisualTestKind | None = Query("pelican"),
        visual_tests: str | None = Query(None),
    ) -> dict[str, Any]:
        try:
            clean_model = validate_model_name(model)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        vt_list: list[str] | None = None
        if visual_tests is not None:
            valid = {"pelican", "hexagon_ball", "analog_clock", "weather_card"}
            vt_list = [x.strip() for x in visual_tests.split(",") if x.strip() in valid]
        return estimate_check_cost(
            clean_model,
            mode=mode,
            include_long_context=include_long_context,
            visual_test=visual_test,
            visual_tests=vt_list,
        )

    @app.post("/api/v1/models/discover")
    async def discover(req: DiscoverModelsRequest, request: Request) -> dict[str, Any]:
        if not limiter.allow(f"disc:{_client_ip(request)}"):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        try:
            async with UniversalAPIClient(
                req.base_url,
                req.api_key,
                deny_cidrs=cfg.deny_cidrs,
                allow_insecure_local_test=cfg.allow_insecure_local_test,
                timeout_read=20.0,
            ) as cli:
                return await cli.discover_models(req.protocol)
        except SSRFBlockedError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/checks")
    async def run_check_sse(req: CheckRequest, request: Request) -> StreamingResponse:
        if store.is_paused():
            raise HTTPException(status_code=503, detail="Service is temporarily paused by administrator.")
        if not limiter.allow(f"chk:{_client_ip(request)}"):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        async def _event_gen():
            async with check_semaphore:
                q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

                async def _producer() -> None:
                    try:
                        async for ev in run_check_stream(req, cfg, store):
                            await q.put(ev)
                    except Exception as exc:
                        _logger.exception("Unhandled error in run_check_stream")
                        err_name = type(exc).__name__
                        await q.put({
                            "event": "error",
                            "data": {
                                "code": "internal_error",
                                "message_ru": f"Внутренняя ошибка при выполнении проверки ({err_name}). Повторите попытку.",
                                "message_en": f"Internal error while running verification ({err_name}). Please try again.",
                            },
                        })
                    finally:
                        q.put_nowait(None)

                prod_task = asyncio.create_task(_producer())
                try:
                    while True:
                        try:
                            ev = await asyncio.wait_for(q.get(), timeout=15.0)
                        except asyncio.TimeoutError:
                            yield ": keepalive\n\n"
                            continue
                        if ev is None:
                            break
                        yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"
                finally:
                    if not prod_task.done():
                        prod_task.cancel()
                    with anyio.move_on_after(5.0, shield=True):
                        try:
                            await prod_task
                        except asyncio.CancelledError:
                            pass

        return _ClosingStreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store",
                "X-Accel-Buffering": "no",
                "X-Robots-Tag": "noindex, nofollow",
            },
        )

    @app.post("/api/v1/visual")
    async def run_visual_once(req: VisualRequest, request: Request) -> JSONResponse:
        if store.is_paused():
            raise HTTPException(status_code=503, detail="Service is temporarily paused by administrator.")
        if not limiter.allow(f"vis:{_client_ip(request)}"):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        creq = CheckRequest(
            base_url=req.base_url,
            api_key=req.api_key,
            model=req.model,
            protocol=req.protocol,
            mode="visual",
            visual_test=req.test_kind,
            visual_tests=[req.test_kind],
            reveal_host=req.reveal_host,
            lang=req.lang,
            save_report=True,
        )
        try:
            async with check_semaphore:
                report = await run_check_sync(creq, cfg, store)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(report.model_dump(), headers={"X-Robots-Tag": "noindex, nofollow"})

    @app.get("/api/v1/reports/{report_id}")
    async def get_report(report_id: str) -> JSONResponse:
        if not validate_report_id(report_id):
            raise HTTPException(status_code=404, detail="Invalid report ID")
        rep = store.get_report(report_id)
        if rep is None:
            raise HTTPException(status_code=404, detail="Report not found")
        return JSONResponse(rep.model_dump(), headers={"X-Robots-Tag": "noindex, nofollow"})

    @app.get("/api/v1/reports/{report_id}/svg/{test_kind}")
    async def download_svg(report_id: str, test_kind: str) -> Response:
        if not validate_report_id(report_id):
            raise HTTPException(status_code=404, detail="Invalid report ID")
        rep = store.get_report(report_id)
        if rep is None:
            raise HTTPException(status_code=404, detail="Report not found")
        art = next((a for a in rep.visual_artifacts if a.test_kind == test_kind and a.raw_svg_sanitized), None)
        if art is None or not art.raw_svg_sanitized:
            raise HTTPException(status_code=404, detail="SVG artifact not found")
        return Response(
            content=art.raw_svg_sanitized.encode("utf-8"),
            media_type="image/svg+xml",
            headers={
                "Content-Disposition": f'attachment; filename="guard-check-{report_id}-{test_kind}.svg"',
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'",
                "X-Robots-Tag": "noindex, nofollow",
            },
        )

    @app.get("/api/v1/sandbox/{report_id}/{test_kind}")
    async def serve_sandbox(report_id: str, test_kind: str, request: Request) -> HTMLResponse:
        """Isolated interactive HTML5 sandbox for model-generated Canvas / Weather Card outputs.
        - Blocks direct top-level browser opens (`Sec-Fetch-Dest: document` -> 403).
        - Forces opaque `origin === 'null'` via HTTP CSP `sandbox allow-scripts; ...` in Chrome/Firefox/Safari!
        """
        fetch_dest = (request.headers.get("sec-fetch-dest") or "").strip().lower()
        if fetch_dest == "document":
            raise HTTPException(status_code=403, detail="Direct top-level access to sandbox artifacts is forbidden.")
        if not validate_report_id(report_id):
            raise HTTPException(status_code=404, detail="Invalid report ID")
        html = store.get_sandbox_html(report_id, test_kind)
        if html is None:
            raise HTTPException(status_code=404, detail="Sandbox artifact not found")
        return HTMLResponse(
            content=html,
            headers={
                "Content-Security-Policy": SANDBOX_HTTP_CSP,
                "X-Frame-Options": "SAMEORIGIN",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
                "X-Robots-Tag": "noindex, nofollow",
            },
        )

    @app.get("/api/v1/compare")
    async def compare_reports(a: str = Query(...), b: str = Query(...)) -> JSONResponse:
        if not validate_report_id(a) or not validate_report_id(b):
            raise HTTPException(status_code=404, detail="Invalid report ID")
        ra = store.get_report(a)
        rb = store.get_report(b)
        if ra is None or rb is None:
            raise HTTPException(status_code=404, detail="One or both reports not found")
        la = {x.layer: x for x in ra.layers}
        lb = {x.layer: x for x in rb.layers}
        layer_deltas = []
        for lnum in sorted(set(la.keys()) | set(lb.keys())):
            xa, xb = la.get(lnum), lb.get(lnum)
            sa = xa.score if xa else None
            sb = xb.score if xb else None
            delta = round(sb - sa, 1) if (sa is not None and sb is not None) else None
            layer_deltas.append({
                "layer": lnum,
                "title_ru": (xa.title_ru if xa else xb.title_ru if xb else f"Слой {lnum}"),
                "title_en": (xa.title_en if xa else xb.title_en if xb else f"Layer {lnum}"),
                "status_a": xa.status if xa else "skip",
                "status_b": xb.status if xb else "skip",
                "score_a": sa,
                "score_b": sb,
                "delta": delta,
            })
        metric_deltas = {
            "overall_a": ra.overall_score,
            "overall_b": rb.overall_score,
            "ttft_a_ms": ra.stream_metrics.ttft_ms,
            "ttft_b_ms": rb.stream_metrics.ttft_ms,
            "tps_a": ra.stream_metrics.tokens_per_sec,
            "tps_b": rb.stream_metrics.tokens_per_sec,
        }
        resp = CompareReportResponse(report_a=ra, report_b=rb, layer_deltas=layer_deltas, metric_deltas=metric_deltas)
        return JSONResponse(resp.model_dump(), headers={"X-Robots-Tag": "noindex, nofollow"})

    @app.get("/api/v1/internal/stats")
    async def internal_stats(
        request: Request,
        period: str = Query("7d"),
        tz_offset: int = Query(0),
    ) -> dict[str, Any]:
        _require_internal_secret(request)
        try:
            return await asyncio.to_thread(
                store.get_admin_stats,
                period=period,
                daily_budget_usd=cfg.verifier_daily_budget_usd,
                hourly_limit=cfg.verifier_hourly_limit,
                verifier_configured=bool(cfg.anthropic_verifier_key),
                tz_offset_sec=tz_offset,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/api/v1/internal/pause")
    async def internal_pause(payload: PauseRequest, request: Request) -> dict[str, Any]:
        _require_internal_secret(request)
        paused_state = await asyncio.to_thread(store.set_paused, payload.paused)
        return {"ok": True, "paused": paused_state}

    if cfg.static_dir and cfg.static_dir.exists():
        index_html_path = cfg.static_dir / "index.html"
        _index_cache: dict[str, Any] = {"sig": None, "text": ""}

        def _read_index_html() -> str:
            st = index_html_path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            if _index_cache["sig"] != sig:
                _index_cache["text"] = index_html_path.read_text(encoding="utf-8")
                _index_cache["sig"] = sig
            return str(_index_cache["text"])

        _REPORT_STRIP_PATTERNS = (
            re.compile(r"<title\b[^>]*>.*?</title>\s*", re.IGNORECASE | re.DOTALL),
            re.compile(r"""<meta\b[^>]*\bname=["']description["'][^>]*>\s*""", re.IGNORECASE),
            re.compile(r"""<meta\b[^>]*\bname=["']robots["'][^>]*>\s*""", re.IGNORECASE),
            re.compile(r"""<link\b[^>]*\brel=["'](?:canonical|alternate)["'][^>]*>\s*""", re.IGNORECASE),
            re.compile(r"""<meta\b[^>]*\bproperty=["']og:[^"']+["'][^>]*>\s*""", re.IGNORECASE),
            re.compile(r"""<meta\b[^>]*\bname=["']twitter:[^"']+["'][^>]*>\s*""", re.IGNORECASE),
            re.compile(r"""<script\b[^>]*\btype=["']application/ld\+json["'][^>]*>.*?</script>\s*""", re.IGNORECASE | re.DOTALL),
        )

        @app.api_route("/r/{report_id}", methods=["GET", "HEAD"], response_class=HTMLResponse)
        @app.api_route("/r/{report_id}/", methods=["GET", "HEAD"], response_class=HTMLResponse)
        async def serve_report_page(report_id: str, request: Request) -> Response:
            if not index_html_path.exists():
                raise HTTPException(status_code=404, detail="Report not found")
            html = _read_index_html()
            for pat in _REPORT_STRIP_PATTERNS:
                html = pat.sub("", html)
            rep = store.get_report(report_id) if validate_report_id(report_id) else None
            q_lang = (request.query_params.get("lang") or "").strip().lower()
            if q_lang in ("ru", "en"):
                lang = q_lang
            elif rep is not None and rep.lang in ("ru", "en"):
                lang = rep.lang
            else:
                lang = "ru"
            html = re.sub(r"""<html\b([^>]*?)\blang=["'][^"']*["']""", f'<html\\1lang="{lang}"', html, count=1, flags=re.IGNORECASE)

            noindex_meta = '<meta name="robots" content="noindex, nofollow" />'
            safe_brand = _html.escape(cfg.brand_name)
            if rep is not None:
                headline = rep.headline_en if lang == "en" else rep.headline_ru
                reason = (rep.verdict_reason_en if lang == "en" else rep.verdict_reason_ru)[:180]
                safe_title = _html.escape(f"{rep.canonical_model} — {headline} | {cfg.brand_name}")
                safe_desc = _html.escape(reason)
                report_url = _html.escape(f"{cfg.public_origin}/r/{report_id}")
                meta_block = (
                    f"<title>{safe_title}</title>\n"
                    f'    <meta name="description" content="{safe_desc}" />\n'
                    f"    {noindex_meta}\n"
                    f'    <meta property="og:type" content="website" />\n'
                    f'    <meta property="og:site_name" content="{safe_brand}" />\n'
                    f'    <meta property="og:url" content="{report_url}" />\n'
                    f'    <meta property="og:title" content="{safe_title}" />\n'
                    f'    <meta property="og:description" content="{safe_desc}" />\n'
                    f'    <meta name="twitter:card" content="summary" />\n'
                    f'    <meta name="twitter:title" content="{safe_title}" />\n'
                    f'    <meta name="twitter:description" content="{safe_desc}" />'
                )
            else:
                fallback_title = _html.escape(f"{'Report' if lang == 'en' else 'Отчёт'} · {cfg.brand_name}")
                meta_block = f"<title>{fallback_title}</title>\n    {noindex_meta}"
            html = html.replace("</head>", f"    {meta_block}\n  </head>", 1)
            status_code = 200 if rep is not None else 404
            headers = {
                "X-Robots-Tag": "noindex, nofollow",
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": (
                    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data:; font-src 'self'; frame-src 'self'; "
                    "frame-ancestors 'none'; connect-src 'self' https:"
                ),
            }
            if request.method == "HEAD":
                headers["Content-Length"] = str(len(html.encode("utf-8")))
                return Response(
                    content=b"",
                    status_code=status_code,
                    media_type="text/html; charset=utf-8",
                    headers=headers,
                )
            return HTMLResponse(
                content=html,
                status_code=status_code,
                headers=headers,
            )

        _STATIC_DIR_SLUGS = (
            "en", "compare", "methodology", "faq", "visual-tests",
            "en/compare", "en/methodology", "en/faq", "en/visual-tests",
            "models/claude", "models/codex", "models/gemini", "models/muse", "models/kimi", "models/glm", "models/grok",
            "en/models/claude", "en/models/codex", "en/models/gemini", "en/models/muse", "en/models/kimi", "en/models/glm", "en/models/grok",
        )

        async def _redirect_dir_301(request: Request) -> RedirectResponse:
            qs = request.url.query
            loc = f"{request.url.path}/" + (f"?{qs}" if qs else "")
            return RedirectResponse(url=loc, status_code=301)

        for _slug in _STATIC_DIR_SLUGS:
            if (cfg.static_dir / _slug / "index.html").exists():
                app.add_api_route(f"/{_slug}", _redirect_dir_301, methods=["GET", "HEAD"], include_in_schema=False)

        class _WebStaticFiles(StaticFiles):
            async def get_response(self, path: str, scope: Any) -> Response:
                if path == "api" or path.startswith("api/"):
                    allowed: set[str] = set()
                    full_scope = {**scope, "path": f"/{path}"}
                    for route in app.routes:
                        if getattr(route, "name", None) == "static":
                            continue
                        match, _ = route.matches(full_scope)
                        if match == Match.PARTIAL and getattr(route, "methods", None):
                            allowed.update(route.methods)
                    if allowed:
                        return JSONResponse(
                            {"detail": "Method Not Allowed"},
                            status_code=405,
                            headers={
                                "Allow": ", ".join(sorted(allowed)),
                                "X-Robots-Tag": "noindex, nofollow",
                            },
                        )
                    return JSONResponse(
                        {"detail": "Not Found"},
                        status_code=404,
                        headers={"X-Robots-Tag": "noindex, nofollow"},
                    )
                return await super().get_response(path, scope)

        app.mount("/", _WebStaticFiles(directory=str(cfg.static_dir), html=True), name="static")

    return app


app = create_app()
