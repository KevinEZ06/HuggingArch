"""Publish the complete canonical SOL pool through its engine-version index
(`backend.sol_pool_artifact`; transport: `backend.release_artifacts`)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from backend.inference.sol_data import ServingLawPool, walkRecordSchema
from backend.inference.sol_pool import SolPool
from backend.release_artifacts import publish as publish_artifact
from backend.release_artifacts import write_archive


def build(root: Path, destination: Path) -> int:
    """Archive the pool's live bundles exactly as a warm leaves them on disk.

    Every record of a global-mode pool names the one engine trace, so a
    bundle's `traces.json` is a handful of bytes and ships verbatim.
    """
    # Only the bundles this code reads ship (`ServingLawPool.liveKeys`): a
    # release pool keeps every earlier schema's bundles, under keys no
    # current reader asks for. A bundle being written lives beside its key
    # (`SolPool._swapIn`: `<key>.<pid>.<thread>.new` / `.old`, the writer's
    # lock `<key>.writer`) and is never live.
    live = ServingLawPool(SolPool(root)).liveKeys()
    manifests = sorted(path for path in root.glob("*/*/manifest.json")
                       if path.parent.name in live)
    if not manifests:
        raise ValueError(f"no current SOL bundles under {root}")
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.name != ".writer"
        and len(path.relative_to(root).parts) == 3
        and path.relative_to(root).parts[1] in live)

    def members() -> Iterable[tuple[str, bytes]]:
        for path in files:
            yield path.relative_to(root).as_posix(), path.read_bytes()

    write_archive(destination, "sol", members())
    return len(manifests)


def publish(root: Path) -> str:
    return publish_artifact(walkRecordSchema, build, root, "manifests")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(publish(arguments.pool_dir.resolve()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
