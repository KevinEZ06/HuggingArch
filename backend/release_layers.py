"""The release artifact layers a deployment pulls at start, declared once.

Each layer (`backend.release_artifacts`) is an immutable archive named by an
index per engine version. A release whose artifacts are not published still
boots — the layer says `NONE PUBLISHED` and starts cold, because failing
would crash-loop a machine — and then every view it serves is computed on
request: the public Gallery and Scaling answered 503 for hours after engine
2b1dbe7f122c3b71 shipped unpublished.

So the list of layers is declared here, and the three readers of it ask:

  * `scripts/entrypoint.sh` pulls each `module` at container start;
  * `scripts/release.py verify` requires an index for the engine it just
    published;
  * `deploy/self-hosted/deploy.sh` refuses to roll a release whose layers
    are not published (`check` below), so what serves keeps serving.

    python -m backend.release_layers check
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from typing import Optional

from backend.fingerprint import cache_engine_version
from backend.gallery_cache_artifact import GALLERY_CACHE
from backend.inference.sol_data import walkRecordSchema
from backend.release_artifacts import SelectedArtifact, artifact_to_pull, bucket, request
from backend.supabase_env import configured, service_role
from backend.sweep_cache_artifact import SWEEP_CACHE


@dataclass(frozen=True)
class Layer:
    #: What a release names this layer in its output.
    label: str
    #: The module whose `pull` installs it (`python -m <module> pull`).
    module: str
    #: The artifact index prefix: `<prefix>/<engine version>/index.json`.
    prefix: str


LAYERS: tuple[Layer, ...] = (
    Layer("SOL", "backend.sol_pool_artifact", walkRecordSchema),
    Layer("Gallery", "backend.gallery_cache_artifact", GALLERY_CACHE.prefix),
    Layer("Scaling", "backend.sweep_cache_artifact", SWEEP_CACHE.prefix),
)


def published(timeout: float = 30.0) -> list[tuple[Layer, Optional[SelectedArtifact]]]:
    """Every layer with the artifact this engine version would pull, None
    where its index names none. Reads what the pull reads."""
    if not configured():
        raise RuntimeError("Supabase is not configured; the artifact indexes cannot be read")
    engine = cache_engine_version()
    base, key = service_role()
    return [(layer, artifact_to_pull(
        "", f"{layer.prefix}/{engine}/index.json", engine, base.rstrip("/"), key,
        bucket(), timeout, request)) for layer in LAYERS]


def check(timeout: float = 30.0) -> int:
    """0 when every layer has an index for this engine version, 1 otherwise
    (naming the layers that have none)."""
    engine = cache_engine_version()
    missing = []
    for layer, selected in published(timeout):
        if selected is None:
            missing.append(layer)
            print(f"{layer.label}: NONE PUBLISHED for engine {engine} "
                  f"({layer.prefix}/{engine}/index.json)", file=sys.stderr, flush=True)
            continue
        parts = "" if not selected.parts else f" ({len(selected.parts)} parts)"
        print(f"{layer.label}: {selected.path}{parts}", flush=True)
    if missing:
        print(f"engine {engine} would start cold on "
              f"{', '.join(layer.label for layer in missing)}", file=sys.stderr, flush=True)
    return 1 if missing else 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["check"])
    parser.add_argument("--timeout", type=float, default=30.0)
    arguments = parser.parse_args(argv)
    return check(arguments.timeout)


if __name__ == "__main__":
    sys.exit(main())
