"""Negative-control tests for TCP IP-pinned SSRF protection."""
from __future__ import annotations

import ipaddress
import pytest

from guard_check.security.ssrf import SSRFBlockedError, is_ip_allowed, validate_target_url


@pytest.mark.parametrize("url", [
    "http://api.openai.com",
    "https://api.openai.com:8080",
    "https://api.openai.com:8443",
    "https://127.0.0.1",
    "https://127.0.0.1:8080",
    "https://127.0.0.1:18190",
    "https://[::1]",
    "https://[::ffff:127.0.0.1]",
    "https://169.254.169.254/latest/meta-data/",
    "https://10.0.0.1",
    "https://172.16.0.5",
    "https://192.168.1.1",
    "https://100.64.0.1",
    "https://localhost/v1/models",
    "https://foo.localhost/v1",
    "https://user:pass@api.openai.com",
    "https://:@api.openai.com",
    "https://@api.openai.com",
    "https://api.openai.com:0",
])
def test_ssrf_blocks_dangerous_urls(url: str) -> None:
    with pytest.raises(SSRFBlockedError):
        validate_target_url(url)


@pytest.mark.parametrize("raw_ip", [
    "127.0.0.1",
    "::1",
    "::ffff:127.0.0.1",
    "::ffff:169.254.169.254",
    "169.254.169.254",
    "10.12.34.56",
    "172.20.0.1",
    "192.168.0.1",
    "100.64.10.20",
    "64:ff9b::1.2.3.4",
    "fd00:ec2::254",
    "fe80::1",
    "fec0::1",
    "2002:7f00:0001::1",
    "192.88.99.1",
    "0.0.0.0",
])
def test_ssrf_blocks_private_and_mapped_ips(raw_ip: str) -> None:
    ok, _ = is_ip_allowed(raw_ip)
    assert ok is False


def test_ssrf_blocks_custom_deny_cidrs() -> None:
    deny = (ipaddress.ip_network("203.0.114.10/32"), ipaddress.ip_network("198.51.101.0/24"))
    assert is_ip_allowed("203.0.114.10", deny)[0] is False
    assert is_ip_allowed("198.51.101.55", deny)[0] is False
    assert is_ip_allowed("::ffff:203.0.114.10", deny)[0] is False
    assert is_ip_allowed("8.8.8.8", deny)[0] is True
    with pytest.raises(SSRFBlockedError):
        validate_target_url("https://203.0.114.10", deny_cidrs=deny)


def test_ssrf_prefers_ipv4_and_rejects_mixed_private_dns() -> None:
    import socket
    from guard_check.security.ssrf import _select_pinned_ip, build_safe_async_client

    # IPv6 first, IPv4 second -> must select IPv4 for IPv4-only VPS compatibility
    mixed_public = [
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700:4700::1111", 443, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443)),
    ]
    assert _select_pinned_ip("example.com", mixed_public) == "1.1.1.1"

    # If ANY record is private/blocked, must reject the whole hostname
    mixed_evil = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443)),
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::ffff:127.0.0.1", 443, 0, 0)),
    ]
    with pytest.raises(SSRFBlockedError):
        _select_pinned_ip("rebind.example", mixed_evil)

    # httpx client must disable env proxies (trust_env=False)
    cli = build_safe_async_client()
    assert cli._trust_env is False


def test_ssrf_neutral_messages_no_ip_or_denylist_oracle() -> None:
    deny = (ipaddress.ip_network("203.0.114.10/32"),)
    ok_priv, msg_priv = is_ip_allowed("127.0.0.1", deny)
    ok_deny, msg_deny = is_ip_allowed("203.0.114.10", deny)
    assert ok_priv is False and ok_deny is False
    # Must not reveal IP or distinguish deny-list from built-in blocks (prevents fleet IP enumeration oracle)
    assert msg_priv == msg_deny
    assert "deny-list" not in msg_deny.lower()
    assert "203.0.114.10" not in msg_deny


def test_ssrf_domain_resolving_to_deny_cidr_never_leaks_or_saves_report(tmp_path, monkeypatch) -> None:
    import asyncio
    import socket
    from fastapi.testclient import TestClient
    from guard_check.config import ServerConfig
    from guard_check.server import create_app

    denied_ip = "203.0.114.10"

    async def _fake_getaddrinfo(self, host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (denied_ip, port))]

    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", _fake_getaddrinfo, raising=True)

    cfg = ServerConfig(
        data_dir=tmp_path / "data",
        deny_cidrs=(ipaddress.ip_network(f"{denied_ip}/32"),),
        internal_secret="s" * 40,
        rate_limit_per_min=50,
    )
    app = create_app(cfg)
    c = TestClient(app)

    # 1. /api/v1/models/discover MUST return 400 (not 200) and never leak denied_ip or 'deny-list'
    r_disc = c.post(
        "/api/v1/models/discover",
        json={"base_url": "https://fleet-node.example", "api_key": "sk-test-key"},
    )
    assert r_disc.status_code == 400
    assert denied_ip not in r_disc.text
    assert "deny-list" not in r_disc.text.lower()

    # 2. /api/v1/checks MUST emit SSE event: error (ssrf_blocked), never leak IP, and save 0 reports in SQLite
    r_chk = c.post(
        "/api/v1/checks",
        json={
            "base_url": "https://fleet-node.example",
            "api_key": "sk-test-key",
            "model": "claude-sonnet-5-5",
            "mode": "quick",
            "save_report": True,
        },
    )
    assert r_chk.status_code == 200
    assert "event: error" in r_chk.text
    assert "ssrf_blocked" in r_chk.text
    assert "event: report_ready" not in r_chk.text
    assert denied_ip not in r_chk.text
    assert "deny-list" not in r_chk.text.lower()

    # 3. /api/v1/visual MUST return 400, never leak IP, and save 0 reports in SQLite
    r_vis = c.post(
        "/api/v1/visual",
        json={
            "base_url": "https://fleet-node.example",
            "api_key": "sk-test-key",
            "model": "claude-sonnet-5-5",
            "test_kind": "pelican",
        },
    )
    assert r_vis.status_code == 400
    assert denied_ip not in r_vis.text
    assert "deny-list" not in r_vis.text.lower()

    # Verify 0 persisted reports / hosts in admin telemetry
    r_stats = c.get("/api/v1/internal/stats?period=all", headers={"X-Internal-Secret": "s" * 40})
    assert r_stats.status_code == 200
    assert r_stats.json()["totals"]["checks"] == 0
    assert r_stats.json()["top_hosts"] == []
