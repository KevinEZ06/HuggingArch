"""What a user hands the describe agent beside their words: files they
upload and pages they link. Each becomes one file the agent reads from its
workspace (`overlay.stage_attachments`).

The agent runs sandboxed with no network, so a link is fetched here, by the
server, and only from a public address: the host must resolve to global
addresses only, at every redirect, on the default port of http or https.
The connection goes to the address that was checked — directly, or as a
CONNECT tunnel to that address through the deployment's proxy — so no
second resolution (ours or a proxy's) can move it (DNS rebinding); TLS
still verifies the certificate against the link's host name.

Uploads and fetched pages are judged by one rule: what the bytes are, not
what the sender says they are. An image is kept as is (the agents read one
natively); a web page is kept as its text; anything else is refused —
a PDF included, until the agents that cannot read one are given its text
(only one of the three CLIs reads a PDF today, so accepting one would make
the model depend on which CLI the caller's key runs).
"""
from __future__ import annotations

import base64
import html
import http.client
import ipaddress
import re
import socket
import ssl
from contextlib import closing
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit
from urllib.request import getproxies

from fastapi import HTTPException
from pydantic import BaseModel

#: Per attachment, and over one turn's attachments.
MAX_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 20 * 1024 * 1024
MAX_COUNT = 6

_FETCH_TIMEOUT_S = 20.0
_MAX_REDIRECTS = 5


class UploadedFile(BaseModel):
    name: str
    #: The file's bytes, base64.
    data: str


@dataclass(frozen=True)
class Attachment:
    """One file for the agent: its name in the workspace, its bytes, and
    where it came from (the file name a user uploaded, or a URL)."""
    name: str
    data: bytes
    origin: str


def _refuse(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail=message)


#: The bytes this accepts, and what to name them. The one definition of
#: the kinds: the picker's `accept` list is a hint over it, nothing else.
_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"GIF87a", ".gif"),
    (b"GIF89a", ".gif"),
)


def _binary_kind(data: bytes) -> str | None:
    """The extension of the image the bytes are, or None."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return next((ext for magic, ext in _MAGIC if data.startswith(magic)), None)


def _text(data: bytes) -> str | None:
    """The bytes as text, when they are UTF-8 text."""
    if b"\x00" in data[:4096]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


_DROP = re.compile(r"<(script|style|noscript|svg|head)\b.*?</\1\s*>", re.S | re.I)
_BREAK = re.compile(r"<(br|/p|/div|/li|/tr|/h[1-6]|/pre|/blockquote|/section|/article)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")


def _page_text(markup: str) -> str:
    """A web page as its readable text."""
    text = _BREAK.sub("\n", _DROP.sub(" ", markup))
    text = html.unescape(_TAG.sub(" ", text))
    lines = (re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-")[:60]
    return stem or "attachment"


def _as_attachment(stem: str, data: bytes, origin: str, *, page: bool) -> Attachment:
    """The file the agent reads for `data`: an image as is; text (a page's,
    when `page`) as a `.txt` that names its origin."""
    if data.startswith(b"%PDF-"):
        raise _refuse(f"{origin}: a PDF is not supported yet. Attach the "
                      f"pages it matters for as images, or paste the text.")
    ext = _binary_kind(data)
    if ext is not None:
        return Attachment(f"{stem}{ext}", data, origin)
    text = _text(data)
    if text is None:
        raise _refuse(f"{origin}: not an image or text.")
    if page and re.search(r"<(html|body|p|div)\b", text[:20000], re.I):
        text = _page_text(text)
    return Attachment(f"{stem}.txt", f"Source: {origin}\n\n{text}".encode(), origin)


def _checked_address(url: str) -> tuple:
    """`(parts, address, port)` for `url` once its host is judged public:
    every address it resolves to is global, and the one returned is what
    the request will connect to."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise _refuse(f"{url}: only http and https links.")
    if parts.port not in (None, 80, 443):
        raise _refuse(f"{url}: only links on the default port.")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise _refuse(f"{url}: the host does not resolve.") from None
    addrs = [ipaddress.ip_address(info[4][0]) for info in infos]
    if not addrs or not all(a.is_global for a in addrs):
        raise _refuse(f"{url}: not a public address.")
    return parts, addrs[0], port


def _connect(address, port: int) -> socket.socket:
    """A TCP stream to `address:port` — the checked address itself, never a
    name: directly, or through the deployment's proxy as a CONNECT tunnel
    to that address (an `HTTPS_PROXY` the server needs to reach out)."""
    target = f"[{address}]:{port}" if address.version == 6 else f"{address}:{port}"
    proxy = getproxies().get("https")
    if not proxy:
        return socket.create_connection((str(address), port), timeout=_FETCH_TIMEOUT_S)
    p = urlsplit(proxy)
    sock = socket.create_connection((p.hostname, p.port or 80), timeout=_FETCH_TIMEOUT_S)
    sock.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
    reply = http.client.HTTPResponse(sock, method="CONNECT")
    reply.begin()
    if reply.status != 200:
        sock.close()
        raise OSError(f"the proxy refused the tunnel ({reply.status})")
    return sock


def _get(url: str) -> http.client.HTTPResponse:
    """GET a public `url` over a connection to its checked address; TLS
    verifies the certificate against the URL's host name."""
    parts, address, port = _checked_address(url)
    sock = _connect(address, port)
    if parts.scheme == "https":
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=parts.hostname)
    conn = http.client.HTTPConnection(parts.hostname, port, timeout=_FETCH_TIMEOUT_S)
    conn.sock = sock
    conn.request("GET", (parts.path or "/") + (f"?{parts.query}" if parts.query else ""), headers={
        "Host": parts.netloc.rsplit("@", 1)[-1],
        "User-Agent": "HuggingArch-describe/1.0", "Accept-Encoding": "identity"})
    return conn.getresponse()


def _fetch(url: str, budget: int) -> bytes:
    """The body at a public `url` (at most `budget` bytes), following
    redirects that stay public."""
    for _ in range(_MAX_REDIRECTS + 1):
        r = _get(url)
        with closing(r):
            if 300 <= r.status < 400:
                location = r.getheader("location")
                if not location:
                    raise _refuse(f"{url}: a redirect with no destination.")
                url = urljoin(url, location)
                continue
            if r.status >= 400:
                raise _refuse(f"{url}: the server answered {r.status}.")
            body = r.read(budget + 1)
            if len(body) > budget:
                raise _refuse(f"{url}: larger than the {budget >> 20} MB left for this turn.")
            return body
    raise _refuse(f"{url}: too many redirects.")


def collect(files: list[UploadedFile], urls: list[str]) -> list[Attachment]:
    """One turn's attachments, judged and fetched before any run starts: a
    refusal (400) names the attachment and why."""
    if len(files) + len(urls) > MAX_COUNT:
        raise _refuse(f"At most {MAX_COUNT} attachments a turn.")
    out: list[Attachment] = []
    for f in files:
        try:
            data = base64.b64decode(f.data, validate=True)
        except ValueError:
            raise _refuse(f"{f.name}: not base64.") from None
        if len(data) > MAX_BYTES:
            raise _refuse(f"{f.name}: larger than {MAX_BYTES >> 20} MB.")
        stem = _safe_stem(f.name.rsplit(".", 1)[0])
        out.append(_as_attachment(stem, data, f.name, page=False))
    if sum(len(a.data) for a in out) > MAX_TOTAL_BYTES:
        raise _refuse(f"Attachments total more than {MAX_TOTAL_BYTES >> 20} MB.")
    for url in urls:
        url = url.strip()
        parts = urlsplit(url)
        stem = _safe_stem(f"{parts.hostname or ''}{parts.path}")
        budget = min(MAX_BYTES, MAX_TOTAL_BYTES - sum(len(a.data) for a in out))
        try:
            body = _fetch(url, budget)
        except (OSError, http.client.HTTPException) as exc:   # the site's answer, not ours: say it
            raise _refuse(f"{url}: could not fetch it ({exc}).") from None
        out.append(_as_attachment(stem, body, url, page=True))
    return out
