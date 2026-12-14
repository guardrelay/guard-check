# Guard Check

Universal open-source 6-layer authenticity verifier for any AI API endpoint (official providers, routers, aggregators, and self-hosted relays).

This repository contains the core verification engine, calibrated baseline profiles (`guard_check/models/baselines.json` covering 36 models across 7 families), local CLI, JSON/SSE FastAPI server, SSRF-hardened HTTP client, and isolated visual-test sandbox.

## 6 Verification Layers

1. **Cryptographic & Protocol Trace** — live same-endpoint replay + 1-byte tamper negative control + prefix-binding checks for Anthropic `thinking.signature`, OpenAI/xAI `/v1/responses` `reasoning.encrypted_content`, and Gemini `thoughtSignature`, plus protocol schema & foreign-field leakage checks.
2. **Differential 16-Probe Tokenizer & Billing Audit** — differential token deltas `(tokens(base + K*probe) - tokens(base)) / K` on a `>= 3,200`-token neutral encyclopedic base (immune to system wrappers), `/v1/messages/count_tokens`, stream vs non-stream usage parity, and neutral `INFO` detection for proxy system prefixes.
3. **Capabilities, Caching & Dynamic Vision** — Prompt Caching (`>= 4,200` neutral tokens), 2-turn `tool_use` / `tool_result` round-trip, strict JSON dynamic arithmetic, in-RAM dynamic `VRF-XXXX` PNG Vision, and optional 3-needle 32k long-context check.
4. **Statistical Weight & Behavioral Fingerprint** — multilingual Dubias numerical distribution (`3 x 300` integers 1–355, Hellinger distance + positional quartiles + last-digit profile) + Relaycheck finite-choice probes + conditional per-model `logprobs`.
5. **SSE Streaming Physics** — per-chunk timing telemetry (TTFT, median/p95 inter-chunk gap, tokens/sec, burstiness) to detect buffered fake streaming.
6. **4 Popular Visual & Interactive Tests** — Pelican on Bicycle (SVG), Bouncing Ball in Rotating Hexagon (HTML5 Canvas), Analog Clock with one-time random time (SVG), and Interactive Weather Card (HTML/CSS/JS), strictly XSS-sanitized and isolated inside HTTP CSP `sandbox allow-scripts;` frames.

## Zero-Key-Persistence & Security

- User API keys live strictly in RAM for a single check and are never written to disk, SQLite, logs, reports, or JSON outputs.
- Outbound HTTP requests enforce TCP IP pinning (`httpcore.AsyncNetworkBackend`) to prevent DNS rebinding, block private/loopback/CGNAT/NAT64/metadata CIDRs and non-443 ports, and disable redirects.
- Target relay hostnames are hidden from saved reports by default unless explicitly revealed via `--reveal-host` / `reveal_host=true`.

## Quick Start

```bash
git clone https://github.com/guardrelay/guard-check.git
cd guard-check
pip install -e .

# Run locally (API key never leaves your machine)
export GUARD_CHECK_API_KEY="your-api-key"
guard-check run \
  --base-url https://api.anthropic.com \
  --model claude-sonnet-5-5 \
  --mode full

# Save full JSON report
guard-check run \
  --base-url https://api.anthropic.com \
  --model claude-sonnet-5-5 \
  --json-out report.json

# Or start the JSON/SSE API server
guard-check serve --host 127.0.0.1 --port 8420
```

## Docker

```bash
docker compose up --build
# Health check:
curl http://127.0.0.1:8420/healthz
```

## Testing

```bash
pip install -e ".[dev]"
pytest -q
```

## License

Source code is released under the [MIT License](LICENSE). See [TRADEMARKS.md](TRADEMARKS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for brand and third-party notices.
