#!/usr/bin/env python3
"""Pull-based deploys of the self-hosted host, from inside its Docker VM.

At start, and again before every deploy, the egress rules: containers reach
the internet, never the LAN or the VM's host (`Egress`). The rules live in the
VM's iptables, which only a VM restart empties — and the deployer restarts
with the VM.

The host's one route out is `autodeploy egress`, its own service beside the
deployer (`Route`): every container, the image build and the deployer itself
reach the internet through it, and it decides per connection whether that is
the host's proxy or direct. No client decides it on its own.

Every `HA_INTERVAL_S` seconds (default 30):

  1. `git ls-remote` names the branch's head (no API quota spent);
  2. a head already deployed, or already failed, is left alone;
  3. the head deploys only when GitHub says its release gate passed — the
     check run `HA_GATE_CHECK` (deploy.yml's job) concluded `success`; a
     pending gate is waited for, a failed one is never deployed;
  4. deploy: check the head out in the deployer's own clone and run
     `deploy/self-hosted/deploy.sh` (build, roll, smoke).

Nothing tells the deployer what to deploy: it reads main and the gate itself,
so no credential anywhere can make it run anything but a gated main commit.

    autodeploy run      the loop (the container's command)
    autodeploy deploy   deploy the head now, even one already deployed or
                        failed (after a secrets change, a lake refresh), once
                        its gate passed
    autodeploy egress   the route out (the egress service's command)

A pending gate is asked about at most every HA_GATE_POLL_S seconds (default
120: 30 requests an hour, inside GitHub's anonymous quota of 60).

Environment: HA_REPO_URL, HA_BRANCH, HA_GATE_CHECK, HA_ENV_FILE (the host's
secrets; this reads HA_DEPLOY_GITHUB_TOKEN, an optional read-only token for
the API quota, HA_PUBLIC_URL, the public smoke's base URL, and the standard
HTTP_PROXY / HTTPS_PROXY naming the host's proxy, which only the route uses),
HA_EGRESS_PORT (the route's port on the VM; its address is this host's, read
off the bridge, never a name whose meaning is the engine's — `route_host`),
HA_WORK (/work), HA_INTERVAL_S,
HA_GATE_POLL_S.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from ipaddress import ip_address
from urllib.parse import urlsplit
from pathlib import Path
from typing import Callable

SHA = re.compile(r"^[0-9a-f]{40}$")
#: What a call that could not get through raises (a stalled route).
UNREACHABLE = (subprocess.CalledProcessError, subprocess.TimeoutExpired,
               urllib.error.URLError, OSError)


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), message, flush=True)


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=value lines; one pair of surrounding quotes is stripped."""
    env = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        env[name.strip()] = value
    return env


def github_json(url: str, token: str | None, proxy: str | None = None) -> dict:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "huggingarch-deployer"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(
        {"http": proxy, "https": proxy} if proxy else {}))
    with opener.open(urllib.request.Request(url, headers=headers), timeout=20) as r:
        return json.load(r)


def route_env(port: str | int, host: str = "127.0.0.1") -> dict[str, str]:
    """The proxy variables that send a client through the route, in both
    spellings; loopback stays direct."""
    url = f"http://{host}:{port}"
    no_proxy = "localhost,127.0.0.1,::1"
    return {"HTTP_PROXY": url, "HTTPS_PROXY": url, "http_proxy": url, "https_proxy": url,
            "NO_PROXY": no_proxy, "no_proxy": no_proxy}


#: The bridge whose address on this host is what a container reaches the host
#: at. Docker's own default bridge: every container, on this network or a
#: compose one, routes to it.
BRIDGE = "docker0"


def interface_ipv4(name: str) -> str | None:
    """An interface's IPv4 address (Linux SIOCGIFADDR), None without one."""
    import fcntl
    import socket
    import struct
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            packed = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
        except OSError:
            return None
    return socket.inet_ntoa(packed[20:24])


def route_host() -> str | None:
    """The address a container reaches this host's route at, read off the
    bridge, or None when this host has no bridge address.

    It is not a name. `host.docker.internal` is resolved by the engine, and
    the engine decides what it means: on a Linux host it is this host's
    bridge gateway; under a Linux VM on another OS it is the machine outside
    the VM, where no route runs. The route listens here, so this host says
    where that is and every client is given the address."""
    return interface_ipv4(BRIDGE)


class Refused(Exception):
    """A destination the route does not carry traffic to."""


class Route:
    """The host's one route out: a forwarding HTTP proxy every container, the
    image build and the deployer are told to use. Each connection goes
    through the host's proxy (the secrets' HTTPS_PROXY / HTTP_PROXY) when they
    name one, and direct when that proxy is unusable — unreachable, silent,
    or named wrongly — so a dead proxy does not take down what the internet
    serves without it (Supabase, GitHub). After that, the route goes direct
    for RETRY_S before trying the proxy again, so a dead proxy costs one
    failed attempt per period, not one per request; each change of route is
    logged once. A proxy that answers but refuses a tunnel is alive: that
    one connection goes direct.

    It carries traffic to the internet only. The route runs on the VM's own
    network, past the egress rules that keep containers off the LAN, so it
    enforces the same thing itself: a destination that resolves to any
    non-global address (private, loopback, link-local, CGNAT, ULA) is
    refused, and a direct connection goes to the address that was checked.
    Plain HTTP falls back only when the proxy cannot be connected — a request
    already handed over cannot be taken back."""

    RETRY_S = 30.0
    CONNECT_TIMEOUT_S = 5.0
    REPLY_TIMEOUT_S = 15.0
    IDLE_TIMEOUT_S = 900.0

    def __init__(self, env_file: Path, clock: Callable = time.monotonic,
                 internet_only: bool = True):
        self.env_file, self.clock, self.internet_only = env_file, clock, internet_only
        self._direct_until: float | None = None      # set while the proxy is down

    def upstream(self) -> tuple[str, int] | None:
        """The host's proxy, read per connection: a secrets change needs no
        restart. Raises when it is named but unusable."""
        secrets = read_env_file(self.env_file)
        proxy = secrets.get("HTTPS_PROXY") or secrets.get("HTTP_PROXY")
        if not proxy:
            return None
        parts = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError(f"the host's proxy must be http://<host>:<port>, got {proxy!r}")
        return parts.hostname, parts.port or 80

    async def resolve(self, host: str, port: int) -> str:
        """The address to connect to; Refused unless every address the name
        resolves to is on the internet."""
        loop = asyncio.get_running_loop()
        infos = await asyncio.wait_for(
            loop.getaddrinfo(host, port, type=socket.SOCK_STREAM), self.CONNECT_TIMEOUT_S)
        addresses = [info[4][0] for info in infos]
        if self.internet_only:
            for address in addresses:
                ip = ip_address(address.split("%", 1)[0])
                ip = getattr(ip, "ipv4_mapped", None) or ip
                if not ip.is_global:
                    raise Refused(f"{host} is not on the internet ({ip})")
        return addresses[0]

    def _proxy(self) -> tuple[str, int] | None:
        """The proxy to try for this connection, None to go direct."""
        if self._direct_until is not None and self.clock() < self._direct_until:
            return None
        try:
            return self.upstream()
        except (OSError, ValueError) as e:
            self._down(e)
            return None

    def _down(self, error: BaseException) -> None:
        if self._direct_until is None:
            log(f"the host's proxy is unusable ({type(error).__name__}: {error}); "
                f"going direct, retrying it every {self.RETRY_S:g}s")
        self._direct_until = self.clock() + self.RETRY_S

    def _up(self) -> None:
        if self._direct_until is not None:
            log("the host's proxy works again")
        self._direct_until = None

    async def _open(self, host: str, port: int):
        return await asyncio.wait_for(asyncio.open_connection(host, port),
                                      self.CONNECT_TIMEOUT_S)

    async def _direct(self, host: str, port: int):
        return await self._open(await self.resolve(host, port), port)

    async def tunnel(self, host: str, port: int):
        """(reader, writer) to host:port for CONNECT."""
        await self.resolve(host, port)                  # refused before any route
        proxy = self._proxy()
        if proxy is not None:
            target = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
            remote = None
            try:
                remote = await self._open(*proxy)
                remote[1].write(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
                reply = await asyncio.wait_for(remote[0].readuntil(b"\r\n\r\n"),
                                               self.REPLY_TIMEOUT_S)
            except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError,
                    asyncio.LimitOverrunError) as e:
                self._down(e)
            else:
                self._up()
                if reply.split(b" ", 2)[1:2] == [b"200"]:
                    return remote
            if remote is not None:
                remote[1].close()
        return await self._direct(host, port)

    async def forward(self, head: bytes, method: str, target: str, version: str):
        """(reader, writer) carrying a plain-HTTP request (absolute form)."""
        url = urlsplit(target)
        if url.scheme != "http" or not url.hostname:
            raise ValueError(f"not an absolute http URL: {target!r}")
        port = url.port or 80
        await self.resolve(url.hostname, port)
        proxy = self._proxy()
        if proxy is not None:
            try:
                reader, writer = await self._open(*proxy)
            except (OSError, asyncio.TimeoutError) as e:
                self._down(e)
            else:
                self._up()
                writer.write(head)
                return reader, writer
        path = (url.path or "/") + (f"?{url.query}" if url.query else "")
        hop = (b"proxy-", b"connection:", b"keep-alive:", b"te:", b"upgrade:", b"trailer:")
        headers = [h for h in head.split(b"\r\n")[1:] if h and not h.lower().startswith(hop)]
        reader, writer = await self._direct(url.hostname, port)
        writer.write(b"\r\n".join([f"{method} {path} {version}".encode(), *headers,
                                   b"Connection: close", b"", b""]))
        return reader, writer

    @classmethod
    async def _pump(cls, source, sink) -> None:
        try:
            while data := await asyncio.wait_for(source.read(1 << 16), cls.IDLE_TIMEOUT_S):
                sink.write(data)
                await sink.drain()
            if sink.can_write_eof():
                sink.write_eof()
        except (OSError, RuntimeError, asyncio.TimeoutError):
            sink.close()

    async def serve(self, reader, writer) -> None:
        remote = None
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), self.REPLY_TIMEOUT_S)
            method, target, version = head.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)
            if method == "CONNECT":
                host, _, port = target.rpartition(":")
                remote = await self.tunnel(host.strip("[]"), int(port))
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            else:
                remote = await self.forward(head, method, target, version)
        except Exception as e:                          # each connection fails alone
            status = "403 Forbidden" if isinstance(e, Refused) else "502 Bad Gateway"
            if not writer.is_closing():
                writer.write(f"HTTP/1.1 {status}\r\nContent-Type: text/plain\r\n"
                             f"Connection: close\r\n\r\nroute out: {type(e).__name__}: {e}\n"
                             .encode())
            writer.close()
            return
        try:
            await asyncio.gather(self._pump(reader, remote[1]), self._pump(remote[0], writer))
        finally:
            remote[1].close()
            writer.close()

    async def run(self, port: int) -> None:
        """Listens on loopback (the deployer) and the bridge address
        containers reach this host at (`route_host`) — never on every
        address, which would make it a proxy for whatever reaches the VM."""
        hosts = ["127.0.0.1"]
        gateway = route_host()
        if gateway:
            hosts.append(gateway)
        else:
            log(f"NO {BRIDGE} ADDRESS: containers cannot reach the route; loopback only")
        server = await asyncio.start_server(self.serve, hosts, port)
        try:
            upstream = self.upstream()
        except (OSError, ValueError) as e:
            upstream = f"unusable ({e}), direct"
        log(f"route out on {', '.join(hosts)}:{port}; the host's proxy: "
            f"{'%s:%d' % upstream if isinstance(upstream, tuple) else upstream or 'none, direct'}")
        async with server:
            await server.serve_forever()


class Egress:
    """The VM's DOCKER-USER chain jumps to HA-EGRESS, which drops container
    traffic to private, link-local and CGNAT ranges (the LAN, the VM's host
    gateway) and lets container-to-container and internet traffic through.
    The host's proxy is not let through: containers reach the internet via
    the route (`Route`), which runs on the VM's own network, not a bridge,
    and refuses these destinations itself."""

    CHAIN = "HA-EGRESS"
    PRIVATE = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
               "169.254.0.0/16", "100.64.0.0/10")

    def __init__(self, run: Callable = subprocess.run):
        self.run = run

    def _binary(self) -> str | None:
        """The iptables whose ruleset Docker's chains are in (nft or legacy)."""
        for binary in ("iptables", "iptables-legacy"):
            if self.run([binary, "-S", "DOCKER-USER"], capture_output=True).returncode == 0:
                return binary
        return None

    def rules(self) -> list[list[str]]:
        return ([["-A", self.CHAIN, "-m", "conntrack", "--ctstate", "RELATED,ESTABLISHED",
                  "-j", "RETURN"],
                 ["-A", self.CHAIN, "-o", "br+", "-j", "RETURN"],
                 ["-A", self.CHAIN, "-o", "docker0", "-j", "RETURN"]]
                + [["-A", self.CHAIN, "-d", net, "-j", "DROP"] for net in self.PRIVATE]
                + [["-A", self.CHAIN, "-j", "RETURN"]])

    def ensure(self) -> bool:
        """Rebuilt only when the chain differs from `rules()`, so checking it
        never opens a window without the drops."""
        ipt = self._binary()
        if ipt is None:
            log("EGRESS NOT APPLIED: no DOCKER-USER chain in iptables or iptables-legacy")
            return False
        listed = self.run([ipt, "-S", self.CHAIN], capture_output=True, text=True)
        rules = self.rules()
        want = [f"-N {self.CHAIN}"] + [" ".join(rule) for rule in rules]
        if listed.returncode or listed.stdout.split("\n")[:-1] != want:
            if listed.returncode:
                self.run([ipt, "-N", self.CHAIN], check=True, capture_output=True)
            else:
                self.run([ipt, "-F", self.CHAIN], check=True, capture_output=True)
            for rule in rules:
                self.run([ipt, *rule], check=True, capture_output=True)
            log("egress rules (re)applied")
        if self.run([ipt, "-C", "DOCKER-USER", "-j", self.CHAIN], capture_output=True).returncode:
            self.run([ipt, "-I", "DOCKER-USER", "1", "-j", self.CHAIN], check=True,
                     capture_output=True)
        return True


class Deployer:
    def __init__(self, env: dict = os.environ, run: Callable = subprocess.run,
                 api: Callable = github_json, clock: Callable = time.monotonic):
        self.repo_url = env["HA_REPO_URL"]
        self.branch = env.get("HA_BRANCH", "main")
        self.gate_check = env["HA_GATE_CHECK"]
        self.env_file = Path(env["HA_ENV_FILE"])
        self.work = Path(env.get("HA_WORK", "/work"))
        self.interval = float(env.get("HA_INTERVAL_S", "30"))
        self.gate_poll = float(env.get("HA_GATE_POLL_S", "120"))
        self.egress_port = str(env["HA_EGRESS_PORT"])
        self.route = route_env(self.egress_port)
        match = re.search(r"github\.com[/:]([^/]+/[^/.]+?)(?:\.git)?/?$", self.repo_url)
        if not match:
            raise SystemExit(f"HA_REPO_URL is not a GitHub repository: {self.repo_url}")
        self.slug = match.group(1)
        self.run, self.api, self.clock = run, api, clock
        self.egress = Egress(run)
        self._announced: tuple[str, str] | None = None
        self._pending: tuple[str, float] | None = None    # (sha, when its gate was asked)

    # ---- state: the last deployed and the last failed head

    @property
    def checkout(self) -> Path:
        return self.work / "HuggingArch"

    def state(self) -> dict:
        path = self.work / "state.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def record(self, **changes) -> None:
        state = {**self.state(), **changes}
        (self.work / "state.json").write_text(json.dumps(state, indent=1))

    # ---- what to deploy

    def head(self) -> str:
        out = self.run(
            ["git", "ls-remote", self.repo_url, f"refs/heads/{self.branch}"],
            check=True, capture_output=True, text=True, timeout=60,
            env=dict(os.environ, **self.route)).stdout.split()
        if not out or not SHA.match(out[0]):
            raise RuntimeError(f"git ls-remote named no head for {self.branch}: {out!r}")
        return out[0]

    def ensure_egress(self) -> bool:
        return self.egress.ensure()

    def gate(self, sha: str) -> str:
        """'passed', 'failed' or 'pending' (not run yet, or running)."""
        token = read_env_file(self.env_file).get("HA_DEPLOY_GITHUB_TOKEN") or None
        url = (f"https://api.github.com/repos/{self.slug}/commits/{sha}/check-runs"
               f"?check_name={self.gate_check}&filter=latest")
        runs = self.api(url, token, self.route["HTTPS_PROXY"]).get("check_runs", [])
        if not runs:
            return "pending"
        if any(r.get("status") != "completed" for r in runs):
            return "pending"
        return "passed" if all(r.get("conclusion") == "success" for r in runs) else "failed"

    # ---- doing it

    def deploy(self, sha: str, host: str) -> bool:
        git = ["git", "-C", str(self.checkout)]
        net = dict(os.environ, **self.route)
        if not (self.checkout / ".git").exists():
            self.run(["git", "clone", "--quiet", self.repo_url, str(self.checkout)], check=True,
                     timeout=900, env=net)
        self.run([*git, "fetch", "--quiet", "origin", self.branch], check=True, timeout=600,
                 env=net)
        self.run([*git, "checkout", "--quiet", "--detach", sha], check=True)
        secrets = read_env_file(self.env_file)
        env = dict(net, NO_PULL="1", HA_ENV_FILE=str(self.env_file),
                   # Where the app's containers and its build reach the route:
                   # this host's address and port, as a pair, from the one
                   # place that knows both.
                   HA_EGRESS_HOST=host, HA_EGRESS_PORT=self.egress_port,
                   HA_PUBLIC_URL=secrets.get("HA_PUBLIC_URL", ""))
        return self.run(["bash", str(self.checkout / "deploy/self-hosted/deploy.sh")],
                        env=env).returncode == 0

    def _announce(self, sha: str, what: str) -> None:
        if self._announced != (sha, what):
            log(f"{sha[:12]}: {what}")
            self._announced = (sha, what)

    def step(self, again: bool = False) -> str:
        """One pass; returns what happened. `again` deploys the head even
        when it is the deployed or the failed one."""
        sha = self.head()
        state = self.state()
        if sha == state.get("deployed") and not again:
            return "current"
        if sha == state.get("failed") and not again:
            self._announce(sha, "failed before; not retried (autodeploy deploy retries)")
            return "failed-before"
        if self._pending and self._pending[0] == sha and \
                self.clock() - self._pending[1] < self.gate_poll:
            return "gate-pending"
        gate = self.gate(sha)
        self._pending = (sha, self.clock()) if gate == "pending" else None
        if gate != "passed":
            self._announce(sha, f"release gate {gate}")
            return f"gate-{gate}"
        host = route_host()
        if host is None:
            # This host, not this commit: nothing about `sha` failed, so it
            # is not recorded failed (which is never retried on its own) —
            # the next pass tries again.
            self._announce(sha, f"NO {BRIDGE} ADDRESS: the app's containers and its build "
                                f"would have no way out; not rolling")
            return "no-route"
        log(f"{sha[:12]}: release gate passed; deploying")
        self.ensure_egress()
        if self.deploy(sha, host):
            self.record(deployed=sha)
            log(f"{sha[:12]}: deployed")
            return "deployed"
        self.record(failed=sha)
        log(f"{sha[:12]}: DEPLOY FAILED; what serves now is in deploy.sh's output above")
        return "deploy-failed"

    def loop(self) -> None:
        log(f"watching {self.slug}@{self.branch}, gate {self.gate_check!r}, "
            f"every {self.interval:g}s")
        self.ensure_egress()
        while True:
            try:
                self.step()
            except (*UNREACHABLE, RuntimeError, ValueError) as e:
                log(f"pass failed: {type(e).__name__}: {e}")
            time.sleep(self.interval)


def main(argv: list[str]) -> int:
    command = argv[1] if len(argv) > 1 else "run"
    if command == "egress":
        asyncio.run(Route(Path(os.environ["HA_ENV_FILE"])).run(int(os.environ["HA_EGRESS_PORT"])))
        return 0
    deployer = Deployer()
    if command == "run":
        deployer.loop()
        return 0
    if command == "deploy":
        outcome = deployer.step(again=True)
        log(f"outcome: {outcome}")
        return 0 if outcome == "deployed" else 1
    raise SystemExit(f"unknown command {command!r}: run | deploy | egress")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
