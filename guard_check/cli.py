"""Guard Check CLI — local zero-key-upload verification, visual showcase, baseline calibration, and server runner."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from guard_check.config import ServerConfig
from guard_check.engine.runner import run_check_sync
from guard_check.models.schemas import CheckRequest
from guard_check.storage.db import ReportStore


VALID_VISUAL_TESTS = ("pelican", "hexagon_ball", "analog_clock", "weather_card")


def _parse_visual_arg(raw: str) -> list[str]:
    s = (raw or "").strip().lower()
    if not s or s == "none":
        return []
    out: list[str] = []
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok not in VALID_VISUAL_TESTS:
            raise argparse.ArgumentTypeError(f"Unknown visual test '{tok}'. Valid: {', '.join(VALID_VISUAL_TESTS)} or none.")
        if tok not in out:
            out.append(tok)
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="guard-check",
        description="Universal 6-layer cryptographic, tokenizer, behavioral, and visual verifier for AI APIs.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Verify an AI API endpoint locally (API key never leaves your machine).")
    run_p.add_argument("--base-url", required=True, help="API base URL (e.g. https://api.anthropic.com)")
    run_p.add_argument("--model", required=True, help="Model ID to verify")
    run_p.add_argument("--api-key", default="", help="API key (or set GUARD_CHECK_API_KEY env var)")
    run_p.add_argument("--protocol", default="auto", choices=["auto", "anthropic_messages", "openai_chat", "openai_responses", "gemini_native"])
    run_p.add_argument("--mode", default="full", choices=["quick", "full", "visual"])
    run_p.add_argument("--visual", default="pelican", type=_parse_visual_arg, help="Comma-separated visual tests (pelican,hexagon_ball,analog_clock,weather_card) or none")
    run_p.add_argument("--long-context", action="store_true", help="Include 3-needle 32k long-context check")
    run_p.add_argument("--reveal-host", action="store_true", help="Show target host in saved report")
    run_p.add_argument("--lang", default="en", choices=["ru", "en"])
    run_p.add_argument("--json-out", default="", help="Optional path to save full JSON report")

    cal_p = sub.add_parser("calibrate", help="Print statistical baseline calibration JSON for a reference official endpoint.")
    cal_p.add_argument("--base-url", required=True)
    cal_p.add_argument("--model", required=True)
    cal_p.add_argument("--api-key", default="")
    cal_p.add_argument("--protocol", default="auto")
    cal_p.add_argument("--out", required=True)

    srv_p = sub.add_parser("serve", help="Start the Guard Check FastAPI server.")
    srv_p.add_argument("--host", default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8420)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("guard_check.server:app", host=args.host, port=args.port, reload=False)
        return 0

    api_key = (args.api_key or os.environ.get("GUARD_CHECK_API_KEY", "")).strip()
    if not api_key:
        print("Error: supply --api-key or set GUARD_CHECK_API_KEY.", file=sys.stderr)
        return 2

    cfg = ServerConfig()
    store = ReportStore(cfg.db_path)

    if args.cmd == "run":
        visual_list = args.visual if isinstance(args.visual, list) else _parse_visual_arg(str(args.visual))
        req = CheckRequest(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            protocol=args.protocol,
            mode=args.mode,
            include_long_context=args.long_context,
            visual_test=visual_list[0] if visual_list else None,
            visual_tests=visual_list,
            reveal_host=args.reveal_host,
            lang=args.lang,
            save_report=False,
        )
        rep = asyncio.run(run_check_sync(req, cfg, store))
        print(f"Status:     {rep.status} (confidence {rep.confidence}%, score {rep.overall_score}%)")
        print(f"Model:      {rep.canonical_model} (echo: {rep.model_echo or '—'}, protocol: {rep.protocol_used})")
        print(f"Verdict:    {rep.headline_ru if args.lang == 'ru' else rep.headline_en}")
        print(f"Reason:     {rep.verdict_reason_ru if args.lang == 'ru' else rep.verdict_reason_en}")
        for lyr in rep.layers:
            print(f"  L{lyr.layer} [{lyr.status:4s}] {lyr.title_en}: {lyr.score if lyr.score is not None else '—'}")
        if args.json_out:
            Path(args.json_out).write_text(rep.model_dump_json(indent=2), encoding="utf-8")
            print(f"Saved JSON: {args.json_out}")
        return 0 if rep.status == "verified" else (1 if rep.status == "suspected_substitution" else 3)

    if args.cmd == "calibrate":
        req = CheckRequest(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            protocol=args.protocol,
            mode="full",
            visual_test=None,
            save_report=False,
        )
        rep = asyncio.run(run_check_sync(req, cfg, store))
        Path(args.out).write_text(rep.model_dump_json(indent=2), encoding="utf-8")
        print(f"Calibration snapshot written to {args.out}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
