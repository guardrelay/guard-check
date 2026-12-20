"""Zero-DNS-rebinding SSRF protection via async TCP IP-pinning in custom httpcore.AsyncNetworkBackend.

Guarantees:
1. Only `https://` on port 443 is permitted (unless `allow_insecure_local_test=True` in test harnesses).
2. Rejects any URL credentials / `@` userinfo and explicit `:0` or non-443 ports.
3. Unwraps IPv4-mapped IPv6 addresses (`::ffff:127.0.0.1` -> `127.0.0.1`) before CIDR inspection.
4. Blocks loopback, private, link-local, site-local (`fec0::/10`), 6to4 (`192.88.99.0/24`, `2002::/16`),
   multicast, unspecified, reserved, CGNAT (`100.64.0.0/10`), NAT64 (`64:ff9b::/96`), benchmark (`198.18.0.0/15`),
   cloud metadata (`169.254.169.254`, `fd00:ec2::254`), and any custom CIDR in `GUARD_CHECK_DENY_CIDRS`.
5. Resolves DNS asynchronously (never blocks event loop), checks EVERY returned record, prefers IPv4
   for IPv4-only hosts, and opens the TCP socket directly to the verified IP while preserving
   `server_hostname` for TLS SNI and certificate verification (prevents DNS rebinding completely).
6. Always disables HTTP redirects (`follow_redirects=False`) and ignores proxy env vars (`trust_env=False`).
"""
from __future__ import annotations

import asyncio
import ipaddress
import socket
import ssl
import typing
from urllib.parse import urlparse

import httpcore
from httpcore._backends.anyio import AnyIOBackend
import httpx


class SSRFBlockedError(ValueError):
    """Raised when a target URL or resolved IP violates SSRF policy."""


_BUILTIN_BLOCKED_V4 = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),      # CGNAT
    ipaddress.ip_network("127.0.0.0/8"),        # Loopback
    ipaddress.ip_network("169.254.0.0/16"),     # Link-local / AWS/GCP/Azure metadata
    ipaddress.ip_network("172.16.0.0/12"),      # RFC1918
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("192.88.99.0/24"),     # 6to4 relay anycast (RFC 7526)
    ipaddress.ip_network("192.168.0.0/16"),     # RFC1918
    ipaddress.ip_network("198.18.0.0/15"),      # Benchmark
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("224.0.0.0/4"),        # Multicast
    ipaddress.ip_network("240.0.0.0/4"),        # Reserved
)

_BUILTIN_BLOCKED_V6 = (
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("64:ff9b::/96"),       # NAT64
    ipaddress.ip_network("64:ff9b:1::/48"),
    ipaddress.ip_network("100::/64"),
    ipaddress.ip_network("2001:db8::/32"),      # Documentation
    ipaddress.ip_network("2002::/16"),          # 6to4 (can encapsulate private IPv4)
    ipaddress.ip_network("fc00::/7"),           # ULA / fd00:ec2::254
    ipaddress.ip_network("fe80::/10"),          # Link-local
    ipaddress.ip_network("fec0::/10"),          # Deprecated site-local
    ipaddress.ip_network("ff00::/8"),           # Multicast
)


def _normalize_ip(raw_ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    addr = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def is_ip_allowed(
    raw_ip: str,
    deny_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
) -> tuple[bool, str]:
    try:
        addr = _normalize_ip(raw_ip)
    except ValueError:
        return False, f"invalid IP address: {raw_ip}"

    if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_reserved or addr.is_unspecified:
        return False, "address is blocked by security policy"

    nets = _BUILTIN_BLOCKED_V4 if addr.version == 4 else _BUILTIN_BLOCKED_V6
    for net in nets:
        if addr in net:
            return False, "address is blocked by security policy"

    for net in deny_cidrs:
        if net.version == addr.version and addr in net:
            return False, "address is blocked by security policy"

    return True, str(addr)


def validate_target_url(
    url: str,
    deny_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
    allow_insecure_local_test: bool = False,
) -> tuple[str, str, int]:
    """Validate URL syntax, scheme, port, and literal IP (if any). Returns (scheme, host, port)."""
    raw = (url or "").strip()
    if not raw:
        raise SSRFBlockedError("Target URL must include a valid hostname.")
    if any(ch.isspace() or ord(ch) <= 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in raw) or "\\" in raw:
        raise SSRFBlockedError("Target URL contains forbidden whitespace, backslash, or control characters.")
    if "?" in raw or "#" in raw or ";" in raw:
        raise SSRFBlockedError("Target URL must not contain query parameters, path params, or fragments.")

    parsed = urlparse(raw)
    if parsed.query or parsed.fragment or parsed.params:
        raise SSRFBlockedError("Target URL must not contain query parameters, path params, or fragments.")
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise SSRFBlockedError("Target URL must include a valid hostname.")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise SSRFBlockedError("Credentials or userinfo embedded in URL are not allowed.")

    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise SSRFBlockedError(f"Invalid port in URL: {exc}") from exc

    if allow_insecure_local_test and scheme in ("http", "https"):
        port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
        if port <= 0:
            raise SSRFBlockedError(f"Invalid port {port}.")
        return scheme, host, port

    if scheme != "https":
        raise SSRFBlockedError("Only HTTPS endpoints on port 443 are permitted.")
    if explicit_port is not None and explicit_port != 443:
        raise SSRFBlockedError(f"Non-standard port {explicit_port} is blocked; only port 443 is permitted.")
    port = 443

    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost") or host.endswith(".internal"):
        raise SSRFBlockedError(f"Blocked internal hostname: {host}")

    # Check if host is an IP literal right away (never swallow SSRFBlockedError!)
    is_literal = False
    try:
        _normalize_ip(host)
        is_literal = True
    except ValueError:
        is_literal = False
    if is_literal:
        ok, reason = is_ip_allowed(host, deny_cidrs)
        if not ok:
            raise SSRFBlockedError(reason)

    return scheme, host, port


def _select_pinned_ip(
    host: str,
    infos: list[typing.Any],
    deny_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
) -> str:
    if not infos:
        raise SSRFBlockedError(f"DNS returned no records for {host}")

    pinned_v4: str | None = None
    pinned_v6: str | None = None
    for _family, _socktype, _proto, _canon, sockaddr in infos:
        raw_ip = sockaddr[0]
        ok, _reason = is_ip_allowed(raw_ip, deny_cidrs)
        if not ok:
            raise SSRFBlockedError(f"Target {host} is blocked by security policy")
        norm = _normalize_ip(raw_ip)
        if norm.version == 4 and pinned_v4 is None:
            pinned_v4 = str(norm)
        elif norm.version == 6 and pinned_v6 is None:
            pinned_v6 = str(norm)

    pinned = pinned_v4 or pinned_v6
    if pinned is None:
        raise SSRFBlockedError(f"DNS returned no usable addresses for {host}")
    return pinned


def resolve_and_pin_ip(
    host: str,
    port: int,
    deny_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
) -> str:
    """Synchronous DNS resolution helper (verifies EVERY record; prefers IPv4)."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SSRFBlockedError(f"DNS resolution failed for {host}: {exc}") from exc
    return _select_pinned_ip(host, infos, deny_cidrs)


async def resolve_and_pin_ip_async(
    host: str,
    port: int,
    deny_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
) -> str:
    """Non-blocking async DNS resolution helper (never blocks the asyncio event loop)."""
    loop = asyncio.get_running_loop()
    try:
        infos = await asyncio.wait_for(
            loop.getaddrinfo(host, port, type=socket.SOCK_STREAM),
            timeout=8.0,
        )
    except asyncio.TimeoutError as exc:
        raise SSRFBlockedError(f"DNS resolution timed out for {host}") from exc
    except socket.gaierror as exc:
        raise SSRFBlockedError(f"DNS resolution failed for {host}: {exc}") from exc
    return _select_pinned_ip(host, infos, deny_cidrs)


class PinnedSSLStream(httpcore.AsyncNetworkStream):
    """Wrapper ensuring start_tls keeps original hostname for SNI/cert verification while TCP used pinned IP."""

    def __init__(self, inner: httpcore.AsyncNetworkStream, orig_hostname: str) -> None:
        self._inner = inner
        self._orig_hostname = orig_hostname

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return await self._inner.read(max_bytes, timeout=timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        return await self._inner.write(buffer, timeout=timeout)

    async def aclose(self) -> None:
        return await self._inner.aclose()

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        return await self._inner.start_tls(
            ssl_context=ssl_context,
            server_hostname=self._orig_hostname or server_hostname,
            timeout=timeout,
        )

    def get_extra_info(self, info: str) -> typing.Any:
        return self._inner.get_extra_info(info)


class SSRFPinnedNetworkBackend(AnyIOBackend):
    """Custom httpcore AsyncNetworkBackend that enforces async TCP IP pinning on every outbound connection."""

    def __init__(
        self,
        deny_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
        allow_insecure_local_test: bool = False,
    ) -> None:
        super().__init__()
        self._deny_cidrs = deny_cidrs
        self._allow_insecure_local_test = allow_insecure_local_test

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: typing.Iterable[typing.Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        if self._allow_insecure_local_test:
            if host not in ("127.0.0.1", "localhost", "::1"):
                pinned = await resolve_and_pin_ip_async(host, port, self._deny_cidrs)
                inner = await super().connect_tcp(
                    pinned, port, timeout=timeout, local_address=local_address, socket_options=socket_options
                )
                return PinnedSSLStream(inner, orig_hostname=host)
            return await super().connect_tcp(
                host, port, timeout=timeout, local_address=local_address, socket_options=socket_options
            )

        if port != 443:
            raise SSRFBlockedError(f"Blocked TCP connect to port {port}; only port 443 is allowed.")
        pinned = await resolve_and_pin_ip_async(host, port, self._deny_cidrs)
        inner = await super().connect_tcp(
            pinned,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )
        return PinnedSSLStream(inner, orig_hostname=host)


def build_safe_async_client(
    deny_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
    allow_insecure_local_test: bool = False,
    timeout_read: float = 90.0,
) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient backed by SSRFPinnedNetworkBackend with redirects and proxy env disabled."""
    backend = SSRFPinnedNetworkBackend(
        deny_cidrs=deny_cidrs,
        allow_insecure_local_test=allow_insecure_local_test,
    )
    transport = httpx.AsyncHTTPTransport(
        verify=True,
        http1=True,
        http2=False,
        retries=0,
    )
    # Inject our IP-pinned backend directly into httpcore's AsyncConnectionPool
    transport._pool._network_backend = backend
    return httpx.AsyncClient(
        transport=transport,
        follow_redirects=False,
        trust_env=False,
        timeout=httpx.Timeout(connect=12.0, read=timeout_read, write=25.0, pool=15.0),
        headers={"User-Agent": "GuardCheck/1.0 (+https://github.com/guardrelay/guard-check)"},
    )
