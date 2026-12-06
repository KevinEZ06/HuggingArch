#!/usr/bin/env python3
"""The one producer-to-production release path.

A release is not a sequence of facts remembered by an operator.  It is:

1. warm the local release caches;
2. publish the three immutable Supabase artifacts;
3. verify the indexes this deployment will read, then delete the SOL
   bundles this code does not read (`scripts/prune_sol_pool.py`: the
   release is already published, this is the box's disk);
4. push ``HEAD`` to ``main`` and wait for the tests -> release gate;
5. wait for the self-hosted host to deploy it (it pulls main once the gate
   passed) and let the public content smoke fail the release.

Warm, publish and deployment all derive identity from the one global engine
hash in this checkout.

Run it from the release checkout:

    uv run python scripts/release.py

Useful stages when diagnosing a producer:

    uv run python scripts/release.py prepare --workers 12
    uv run python scripts/release.py verify
    uv run python scripts/release.py smoke
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


#: Proxy variables a release drops, so the artifact store is reached
#: directly. The box's proxy is for the general internet and uploads
#: through it at ~17 KB/s against ~1-4.5 MB/s direct (measured 2026-12-06:
#: the 126 MB SOL artifact took 53 minutes to get half way through the
#: proxy and 2 minutes without it). A release that genuinely needs one sets
#: HA_RELEASE_PROXY=keep; without that, a store the box can only reach
#: through a proxy fails the publish loudly rather than crawling.
_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "no_proxy",
               "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")


def _load_credentials() -> None:
    """Load the local release credentials and the release's network policy.

    Both are facts the release path would otherwise take from whatever
    shell started it."""
    load_dotenv(ROOT / ".env", override=False)
    if os.environ.get("HA_RELEASE_PROXY") != "keep":
        dropped = [name for name in _PROXY_VARS if os.environ.pop(name, None)]
        if dropped:
            print(f"publishing direct, not through {', '.join(dropped)} "
                  "(HA_RELEASE_PROXY=keep to use it)", flush=True)


def _child_env() -> dict[str, str]:
    """The environment a producer runs in.

    Which checkout a release publishes from is this script's own location,
    not whichever one the shared venv's editable install points at. A child
    started as `python scripts/<name>.py` puts the SCRIPT's directory on
    sys.path, so without this it imported `backend` from the install —
    another worktree, on another branch (2026-12-06: that worktree's
    sol_data had no ServingLawPool and the publish died on import; had it
    merely differed, the release would have published numbers computed by
    code nobody was releasing)."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)]
        + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    return env


def _run(command: list[str], env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(command), flush=True)
    child = _child_env()
    if env is not None:
        child.update(env)
    subprocess.run(command, cwd=ROOT, env=child, check=True)


def _cache_dir(env_name: str, default: str) -> pathlib.Path:
    return pathlib.Path(os.environ.get(env_name, default)).expanduser()


def _gallery_entries_can_ship(gallery: pathlib.Path) -> None:
    """Build the Gallery archive now and throw it away, so a directory this
    release cannot publish says so before the warm instead of after it.

    A Gallery entry names the code trace it was computed under, and the
    archive carries each named trace so a pulling machine can serve the
    entries; an entry whose trace this machine no longer keeps is refused —
    by the whole directory, since one archive is one build. The cache keeps
    every generation's entries, so the refusal is about entries a release
    did not write and would not have noticed: on 2026-12-06, 441 of them
    (seven generations) stopped the publish after a 6h45m warm had already
    run.

    It is the publisher's own `build` (`GALLERY_CACHE.build`, what
    `publish_gallery_cache.py` calls), not a second reading of the same
    question — a check with its own idea of what ships would drift from
    what does. An empty or absent cache is nothing to prove and not this
    step's business: the warm writes the entries, and a publish of none
    fails on its own terms.
    """
    from backend.gallery_cache_artifact import GALLERY_CACHE

    if not gallery.is_dir() or not GALLERY_CACHE.files(gallery):
        return
    with tempfile.TemporaryDirectory(prefix="gallery-probe.") as temporary:
        count = GALLERY_CACHE.build(
            gallery, pathlib.Path(temporary) / "probe.tar.gz")
    print(f"gallery cache {gallery}: {count} entries can ship", flush=True)


def prepare(workers: int) -> None:
    """Warm and publish SOL, Gallery and Scaling from this exact checkout.

    The Gallery cache is probed first (`_gallery_entries_can_ship`): what a
    release can publish of it is knowable in minutes, and the warm takes
    hours."""
    _load_credentials()
    home = pathlib.Path.home() / ".cache" / "huggingarch"
    # The workstation's home cache is NFS; a full Scaling warm writes one
    # model-level answer per model plus its local projections, and that I/O
    # still dominates on NFS.
    # Warm into the box's local overlay, then publish that directory.
    local_sweep = pathlib.Path("/tmp/huggingarch-release-sweep")
    local_sweep.mkdir(parents=True, exist_ok=True)
    sol = _cache_dir("HA_SOL_POOL_DIR", str(home / "sol-pool"))
    gallery = _cache_dir("HA_GALLERY_CACHE_DIR", str(home / "gallery"))
    sweep = local_sweep

    # Before the warm, because this is the one failure a release can know
    # about in minutes rather than hours (`_gallery_entries_can_ship`).
    _gallery_entries_can_ship(gallery)
    _run([sys.executable, "-m", "backend.warm_caches",
          "--workers", str(workers), "--nice", "0"],
         env={"HA_SWEEP_CACHE_DIR": str(local_sweep)})
    _run([sys.executable, "scripts/publish_sol_pool.py",
          "--pool-dir", str(sol)])
    _run([sys.executable, "scripts/publish_gallery_cache.py",
          "--cache-dir", str(gallery)])
    _run([sys.executable, "scripts/publish_sweep_cache.py",
          "--cache-dir", str(sweep)])
    verify()
    # Last, and only for this box's disk: `publish` already ships the live
    # bundles alone (`ServingLawPool.liveKeys`), so pruning is no part of
    # making a release — it is what the release box keeps afterwards. Before
    # the publish it would have deleted the previous generation's bundles on
    # the way to publishing a pool this warm had not finished (`warm_caches`
    # exits 0 when any model succeeded), with nothing between.
    _run([sys.executable, "scripts/prune_sol_pool.py",
          "--pool-dir", str(sol)])


def verify() -> None:
    """Every layer this deployment pulls has an index for its cache version."""
    _load_credentials()
    from backend.fingerprint import cache_engine_version
    # The layers a deployment pulls are declared in one place
    # (`backend.release_layers`): the container's entrypoint pulls them, and
    # the self-hosted deploy refuses to roll a release without them.
    from backend.release_layers import published

    engine = cache_engine_version()
    for layer, selected in published():
        if selected is None:
            raise RuntimeError(
                f"{layer.label} has no artifact index for {layer.prefix}/{engine}")
        parts = "" if not selected.parts else f" ({len(selected.parts)} parts)"
        print(f"RELEASE INDEX {layer.label}: {selected.path}{parts}", flush=True)


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True,
        text=True).stdout.strip()


def _github_repository() -> str:
    remote = _git("remote", "get-url", "origin")
    match = re.search(r"github\.com[:/]([^/]+)/([^/.]+)(?:\.git)?$", remote)
    if match is None:
        raise RuntimeError(f"cannot derive GitHub repository from {remote!r}")
    return f"{match.group(1)}/{match.group(2)}"


def _github_request(url: str) -> dict[str, Any]:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get(
        "GITHUB_ACCESS_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _wait_for_release_workflow(
        sha: str, *, timeout_minutes: int) -> None:
    repository = _github_repository()
    url = (f"https://api.github.com/repos/{repository}/actions/runs"
           f"?head_sha={sha}&per_page=100")
    deadline = time.monotonic() + timeout_minutes * 60
    print(f"RELEASE WATCH {repository} {sha}", flush=True)

    while time.monotonic() < deadline:
        try:
            document = _github_request(url)
        except (OSError, ValueError, urllib.error.URLError) as error:
            print(f"  GitHub API error: {error}", flush=True)
            time.sleep(30)
            continue
        runs = {run["name"]: run for run in document.get("workflow_runs", [])}
        tests, deploy = runs.get("tests"), runs.get("release gate")
        if tests is not None:
            print(f"  tests: {tests['status']} {tests['conclusion']}",
                  flush=True)
        if deploy is not None:
            print(f"  deploy: {deploy['status']} {deploy['conclusion']}",
                  flush=True)
        failed = [
            run for run in (tests, deploy)
            if run is not None and run["status"] == "completed"
            and run["conclusion"] not in ("success", "skipped")
        ]
        if failed:
            raise RuntimeError(
                "release workflow failed: "
                + "; ".join(f"{run['name']} {run['conclusion']} {run['html_url']}"
                            for run in failed))
        if (tests is not None and deploy is not None
                and tests["status"] == deploy["status"] == "completed"
                and tests["conclusion"] == deploy["conclusion"] == "success"):
            print("RELEASE WORKFLOW PASS", flush=True)
            return
        time.sleep(60)
    raise TimeoutError(f"release workflow did not finish in {timeout_minutes}m")


def promote(timeout_minutes: int) -> None:
    """Publish ``HEAD`` through the repository's tests -> release gate, then
    wait for the host to serve it."""
    _load_credentials()
    verify()
    subprocess.run(["git", "fetch", "origin"], cwd=ROOT, check=True)
    if _git("status", "--porcelain"):
        raise RuntimeError("release checkout has uncommitted changes")
    head = _git("rev-parse", "HEAD")
    remote = _git("rev-parse", "origin/main")
    if head != remote:
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", remote, head],
            cwd=ROOT, check=True)
        _run(["git", "push", "origin", "HEAD:main"])
    _wait_for_release_workflow(head, timeout_minutes=timeout_minutes)
    # The host pulls main after the gate; the smoke waits for it to serve
    # this commit's engine.
    smoke("https://www.huggingarch.com")


def smoke(base_url: str) -> None:
    """The content smoke the host's deployer runs, against ``base_url``."""
    _load_credentials()
    from backend.fingerprint import engine_version
    _run([
        sys.executable, "tools/post_deploy_smoke.py", base_url,
        "--expect-version", engine_version(),
        "--version-wait", "900", "--gallery-wait", "600",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout-minutes", type=int, default=120)
    subparsers = parser.add_subparsers(dest="command")

    prepare_parser = subparsers.add_parser(
        "prepare", help="warm, publish and verify artifacts")
    prepare_parser.add_argument("--workers", type=int, default=12)

    subparsers.add_parser("verify", help="verify the published indexes")

    promote_parser = subparsers.add_parser(
        "promote", help="push HEAD and wait for tests -> deploy")
    promote_parser.add_argument("--timeout-minutes", type=int, default=120)

    smoke_parser = subparsers.add_parser(
        "smoke", help="run post-deploy content smoke")
    smoke_parser.add_argument(
        "--base-url", default="https://www.huggingarch.com")

    arguments = parser.parse_args(argv)
    if arguments.command in (None, "release"):
        prepare(arguments.workers)
        promote(arguments.timeout_minutes)
    elif arguments.command == "prepare":
        prepare(arguments.workers)
    elif arguments.command == "verify":
        verify()
    elif arguments.command == "promote":
        promote(arguments.timeout_minutes)
    elif arguments.command == "smoke":
        smoke(arguments.base_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
