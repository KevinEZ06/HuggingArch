"""What a user hands the describe agent beside their words: files they
upload and pages they link. Each becomes one file the agent reads from its
workspace (`overlay.stage_attachments`).

The agent runs sandboxed with no network, so a link is fetched here, by the
server, and only from a public address: the host must resolve to global
addresses only, at every redirect, on the default port of http or https.
Sent directly, the request goes to the address that was checked, so a
second resolution cannot move it (DNS rebinding). A deployment whose way
out is a proxy (`HTTPS_PROXY`) sends it through the proxy by name — TLS to
a pinned address cannot be tunnelled with the name's certificate — and
keeps the check but not the pin.

Uploads and fetched pages are judged by one rule: what the bytes are, not
what the sender says they are. A PDF or an image is kept as is (the agents
read them natively); a web page is kept as its text; anything else is
refused.
"""
from __future__ import annotations

import base64
import html
import ipaddress
import re
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit
from urllib.request import getproxies

import httpx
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


_MAGIC = (
    (b"%PDF-", ".pdf"),
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"GIF87a", ".gif"),
    (b"GIF89a", ".gif"),
)


def _binary_kind(data: bytes) -> str | None:
    """The extension of a PDF or an image the bytes are, or None."""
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
    """The file the agent reads for `data`: a PDF or image as is; text (a
    page's, when `page`) as a `.txt` that names its origin."""
    ext = _binary_kind(data)
    if ext is not None:
        return Attachment(f"{stem}{ext}", data, origin)
    text = _text(data)
    if text is None:
        raise _refuse(f"{origin}: not a PDF, an image or text.")
    if page and re.search(r"<(html|body|p|div)\b", text[:20000], re.I):
        text = _page_text(text)
    return Attachment(f"{stem}.txt", f"Source: {origin}\n\n{text}".encode(), origin)


def _public(url: str) -> tuple[str, dict, dict]:
    """How to request `url`, once its host is judged public: directly, the
    URL with its host replaced by a verified global address, the `Host`
    header and the TLS server name; through a proxy, the URL as is."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise _refuse(f"{url}: only http and https links.")
    if parts.port not in (None, 80, 443):
        raise _refuse(f"{url}: only links on the default port.")
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or 443,
                                   type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise _refuse(f"{url}: the host does not resolve.") from None
    addrs = [ipaddress.ip_address(info[4][0]) for info in infos]
    if not addrs or not all(a.is_global for a in addrs):
        raise _refuse(f"{url}: not a public address.")
    if getproxies().get(parts.scheme):
        return url, {}, {}
    host = f"[{addrs[0]}]" if addrs[0].version == 6 else str(addrs[0])
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    return (parts._replace(netloc=netloc).geturl(),
            {"Host": parts.netloc.rsplit("@", 1)[-1]},
            {"sni_hostname": parts.hostname})


def _fetch(url: str, budget: int) -> bytes:
    """The body at a public `url` (at most `budget` bytes), following
    redirects that stay public."""
    with httpx.Client(timeout=_FETCH_TIMEOUT_S, follow_redirects=False,
                      headers={"User-Agent": "HuggingArch-describe/1.0"}) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            target, headers, extensions = _public(url)
            with client.stream("GET", target, headers=headers,
                               extensions=extensions) as r:
                if r.is_redirect:
                    location = r.headers.get("location")
                    if not location:
                        raise _refuse(f"{url}: a redirect with no destination.")
                    url = urljoin(url, location)
                    continue
                if r.status_code >= 400:
                    raise _refuse(f"{url}: the server answered {r.status_code}.")
                body = bytearray()
                for chunk in r.iter_bytes():
                    body += chunk
                    if len(body) > budget:
                        raise _refuse(f"{url}: larger than the "
                                      f"{budget >> 20} MB left for this turn.")
                return bytes(body)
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
        except httpx.HTTPError as exc:   # the site's answer, not ours: say it
            raise _refuse(f"{url}: could not fetch it ({exc}).") from None
        out.append(_as_attachment(stem, body, url, page=True))
    return out
