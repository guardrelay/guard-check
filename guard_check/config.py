"""Runtime configuration loaded purely from environment variables.
Zero hardcoded internal IPs, keys, or private deployment paths exist in MIT code.
"""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path


def _parse_cidrs(raw: str) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        if "/" not in token:
            addr = ipaddress.ip_address(token)
            token = f"{addr}/32" if addr.version == 4 else f"{addr}/128"
        nets.append(ipaddress.ip_network(token, strict=False))
    return tuple(nets)


@dataclass(frozen=True)
class ServerConfig:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("GUARD_CHECK_DATA_DIR", "/tmp/guard-check-data")))
    public_origin: str = field(default_factory=lambda: os.environ.get("GUARD_CHECK_PUBLIC_ORIGIN", "http://127.0.0.1:8420").rstrip("/"))
    brand_name: str = field(default_factory=lambda: os.environ.get("GUARD_CHECK_BRAND_NAME", "Guard Check"))
    allow_insecure_local_test: bool = field(default_factory=lambda: os.environ.get("GUARD_CHECK_ALLOW_LOCAL_HTTP", "0") == "1")
    deny_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = field(
        default_factory=lambda: _parse_cidrs(os.environ.get("GUARD_CHECK_DENY_CIDRS", ""))
    )
    # Optional cross-account Anthropic verifier key (only in server env, never logged/persisted)
    anthropic_verifier_key: str = field(default_factory=lambda: os.environ.get("GUARD_CHECK_VERIFIER_ANTHROPIC_KEY", "").strip())
    verifier_daily_budget_usd: float = field(default_factory=lambda: float(os.environ.get("GUARD_CHECK_VERIFIER_DAILY_BUDGET_USD", "10.0")))
    verifier_hourly_limit: int = field(default_factory=lambda: int(os.environ.get("GUARD_CHECK_VERIFIER_HOURLY_LIMIT", "120")))
    # Internal admin telemetry channel (HMAC-compared secret)
    internal_secret: str = field(default_factory=lambda: os.environ.get("GUARD_CHECK_INTERNAL_SECRET", "").strip())
    # Storage hygiene
    report_ttl_days: int = field(default_factory=lambda: int(os.environ.get("GUARD_CHECK_REPORT_TTL_DAYS", "90")))
    max_disk_bytes: int = field(default_factory=lambda: int(os.environ.get("GUARD_CHECK_MAX_DISK_BYTES", str(2 * 1024 * 1024 * 1024))))
    # Per-IP rate limiting & concurrency cap (for 1 vCPU / 1G RAM hosts)
    rate_limit_per_min: int = field(default_factory=lambda: int(os.environ.get("GUARD_CHECK_RATE_LIMIT_PER_MIN", "15")))
    max_concurrent_checks: int = field(default_factory=lambda: int(os.environ.get("GUARD_CHECK_MAX_CONCURRENT_CHECKS", "4")))
    # Optional path to static HTML files if self-hosting a custom frontend
    static_dir: Path | None = field(
        default_factory=lambda: Path(os.environ["GUARD_CHECK_STATIC_DIR"])
        if os.environ.get("GUARD_CHECK_STATIC_DIR")
        else None
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "reports.sqlite3"
