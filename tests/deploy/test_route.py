"""The host's route out (deploy/self-hosted/deployer/autodeploy.py, Route),
over real sockets: a fake origin, a fake host proxy that tunnels, refuses or
is not there, and clients speaking HTTP proxy to the route."""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "autodeploy", ROOT / "deploy" / "self-hosted" / "deployer" / "autodeploy.py")
autodeploy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(autodeploy)

OK = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n"


class Origin:
    """Answers every request with `ok` and records each request head."""

    def __init__(self):
        self.heads: list[bytes] = []

    async def serve(self, reader, writer):
        self.heads.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(OK + b"ok")
        await writer.drain()
        writer.close()


class HostProxy:
    """The host's proxy: tunnels CONNECT to the origin (or refuses it with
    502, or never answers), answers plain HTTP itself with `px`; records what
    it was asked."""

    def __init__(self, origin_port: int):
        self.origin_port, self.refuse, self.silent, self.asked = origin_port, False, False, []

    async def serve(self, reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        self.asked.append(head.split(b"\r\n", 1)[0].decode())
        if self.silent:                                 # accepts, its own upstream is dead
            await asyncio.sleep(60)
        if not head.startswith(b"CONNECT"):
            writer.write(OK.replace(b"ok", b"px") + b"px")
        elif self.refuse:
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
        else:
            r, w = await asyncio.open_connection("127.0.0.1", self.origin_port)
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await asyncio.gather(autodeploy.Route._pump(reader, w),
                                 autodeploy.Route._pump(r, writer))
        await writer.drain()
        writer.close()


async def _listen(handler):
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def _dead_port() -> int:
    server, port = await _listen(lambda r, w: None)
    server.close()
    await server.wait_closed()
    return port


class Bench:
    def __init__(self, tmp_path: Path):
        self.secrets = tmp_path / "prod.env"
        self.secrets.write_text("")
        self.now = 0.0
        # The fakes listen on loopback, which the route refuses in production.
        self.route = autodeploy.Route(self.secrets, clock=lambda: self.now,
                                      internet_only=False)

    async def start(self):
        self.origin = Origin()
        self._origin_server, self.origin_port = await _listen(self.origin.serve)
        self.proxy = HostProxy(self.origin_port)
        self._proxy_server, self.proxy_port = await _listen(self.proxy.serve)
        self._route_server, self.route_port = await _listen(self.route.serve)
        return self

    def proxy_at(self, port: int) -> None:
        self.secrets.write_text(f"HTTPS_PROXY='http://127.0.0.1:{port}'\n")

    async def https(self, host: str = "127.0.0.1") -> bytes:
        """CONNECT to the origin through the route, then a request inside."""
        r, w = await asyncio.open_connection("127.0.0.1", self.route_port)
        w.write(f"CONNECT {host}:{self.origin_port} HTTP/1.1\r\n\r\n".encode())
        established = await r.readuntil(b"\r\n\r\n")
        assert b" 200 " in established, established
        w.write(b"GET /inside HTTP/1.1\r\nHost: origin\r\n\r\n")
        body = await r.read()
        w.close()
        return body

    async def http(self) -> bytes:
        r, w = await asyncio.open_connection("127.0.0.1", self.route_port)
        w.write(f"GET http://127.0.0.1:{self.origin_port}/plain?q=1 HTTP/1.1\r\n"
                "Host: origin\r\nProxy-Connection: keep-alive\r\n\r\n".encode())
        body = await r.read()
        w.close()
        return body


def _run(tmp_path, scenario):
    async def main():
        bench = await Bench(tmp_path).start()
        await scenario(bench)
    asyncio.run(asyncio.wait_for(main(), 30))


def test_a_dead_proxy_sends_connections_direct_until_it_works_again(tmp_path, capsys):
    """Production 2026-12-01: the host's proxy down took every sign-in with
    it, though Supabase answers direct. The route goes direct, stops paying
    a connect per request while the proxy is down, and returns to it."""
    async def scenario(b: Bench):
        b.proxy_at(await _dead_port())
        assert (await b.https()).endswith(b"ok")
        assert b.origin.heads[-1].startswith(b"GET /inside")
        assert "going direct" in capsys.readouterr().out
        b.proxy_at(b.proxy_port)                            # back, but the route waits
        assert (await b.https()).endswith(b"ok")
        assert b.proxy.asked == []
        b.now += autodeploy.Route.RETRY_S
        assert (await b.https()).endswith(b"ok")
        assert b.proxy.asked == [f"CONNECT 127.0.0.1:{b.origin_port} HTTP/1.1"]
        assert "works again" in capsys.readouterr().out
    _run(tmp_path, scenario)


def test_a_live_proxy_carries_the_tunnel(tmp_path):
    async def scenario(b: Bench):
        b.proxy_at(b.proxy_port)
        assert (await b.https()).endswith(b"ok")
        assert b.proxy.asked == [f"CONNECT 127.0.0.1:{b.origin_port} HTTP/1.1"]
    _run(tmp_path, scenario)


def test_a_refused_tunnel_goes_direct_for_that_connection_only(tmp_path):
    """The proxy answered: it is up, the destination may be what failed, so
    the next connection still asks the proxy first."""
    async def scenario(b: Bench):
        b.proxy_at(b.proxy_port)
        b.proxy.refuse = True
        assert (await b.https()).endswith(b"ok")
        assert b.origin.heads[-1].startswith(b"GET /inside")
        b.proxy.refuse = False
        await b.https()
        assert len(b.proxy.asked) == 2
    _run(tmp_path, scenario)


def test_no_proxy_in_the_secrets_is_direct(tmp_path):
    async def scenario(b: Bench):
        assert (await b.https()).endswith(b"ok")
        assert (await b.http()).endswith(b"ok")
        assert b.proxy.asked == []
    _run(tmp_path, scenario)


def test_plain_http_direct_is_rewritten_to_origin_form(tmp_path):
    async def scenario(b: Bench):
        b.proxy_at(await _dead_port())
        assert (await b.http()).endswith(b"ok")
        head = b.origin.heads[-1].decode()
        assert head.startswith("GET /plain?q=1 HTTP/1.1\r\n")
        assert "Proxy-" not in head and "Connection: close" in head
    _run(tmp_path, scenario)


def test_plain_http_through_the_proxy_is_handed_over_as_is(tmp_path):
    async def scenario(b: Bench):
        b.proxy_at(b.proxy_port)
        assert (await b.http()).endswith(b"px")
        assert b.proxy.asked == [f"GET http://127.0.0.1:{b.origin_port}/plain?q=1 HTTP/1.1"]
    _run(tmp_path, scenario)


def test_a_silent_proxy_counts_as_down(tmp_path, capsys):
    """Clash accepting connections while its own upstream is dead: one
    connection waits out the reply timeout, the rest go direct at once."""
    async def scenario(b: Bench):
        b.route.REPLY_TIMEOUT_S = 0.5
        b.proxy_at(b.proxy_port)
        b.proxy.silent = True
        assert (await b.https()).endswith(b"ok")
        assert (await b.https()).endswith(b"ok")
        assert len(b.proxy.asked) == 1
        assert "going direct" in capsys.readouterr().out
    _run(tmp_path, scenario)


def test_a_misnamed_proxy_is_a_down_proxy_not_a_down_route(tmp_path, capsys):
    async def scenario(b: Bench):
        b.secrets.write_text("HTTPS_PROXY=socks5://127.0.0.1:7891\n")
        assert (await b.https()).endswith(b"ok")
        assert (await b.http()).endswith(b"ok")
        assert "socks5" in capsys.readouterr().out
    _run(tmp_path, scenario)


def test_an_ipv6_target_reaches_the_proxy_bracketed(tmp_path):
    async def scenario(b: Bench):
        b.proxy_at(b.proxy_port)
        await b.https("[::1]")
        assert b.proxy.asked == [f"CONNECT [::1]:{b.origin_port} HTTP/1.1"]
    _run(tmp_path, scenario)


def test_the_route_carries_nothing_but_the_internet(tmp_path):
    """It runs past the egress rules that keep containers off the LAN, so it
    refuses the same destinations itself — through the host's proxy too
    (which would reach the LAN for us), and by what a name resolves to."""
    async def scenario(b: Bench):
        b.route.internet_only = True
        b.proxy_at(b.proxy_port)
        for target in ("127.0.0.1", "localhost", "[::1]", "10.0.0.1", "192.168.5.2",
                       "169.254.169.254", "100.64.0.1", "[fd00::1]", "[::ffff:10.0.0.1]"):
            r, w = await asyncio.open_connection("127.0.0.1", b.route_port)
            w.write(f"CONNECT {target}:{b.origin_port} HTTP/1.1\r\n\r\n".encode())
            assert (await r.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 403"), target
            w.close()
        r, w = await asyncio.open_connection("127.0.0.1", b.route_port)
        w.write(b"GET http://169.254.169.254/latest/meta-data/ HTTP/1.1\r\n\r\n")
        assert (await r.read()).startswith(b"HTTP/1.1 403")
        assert b.proxy.asked == [] and b.origin.heads == []
    _run(tmp_path, scenario)


def test_the_egress_rules_drop_only_what_the_route_refuses():
    """Two encodings of "not the internet": the iptables ranges for
    containers and the route's `is_global`. A range the rules drop that the
    route would carry is a way round the rules."""
    from ipaddress import ip_network
    for net in autodeploy.Egress.PRIVATE:
        network = ip_network(net)
        for ip in (network[0], network[-1]):
            assert not ip.is_global, (net, ip)
