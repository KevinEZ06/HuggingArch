"""Delete the SOL pool bundles this code no longer reads
(`sol_data.ServingLawPool.prune`): earlier schemas' and earlier keys'
bundles, and content no current record links. Refused while the pool holds
no current bundle, so it runs after a warm of this checkout
(`scripts/release.py prepare`)."""
from __future__ import annotations

import argparse
from pathlib import Path

from backend.inference.sol_data import ServingLawPool
from backend.inference.sol_pool import SolPool


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-dir", type=Path, required=True)
    args = parser.parse_args()
    kept, removed = ServingLawPool(SolPool(args.pool_dir)).prune()
    print(f"SOL pool {args.pool_dir}: kept {kept} bundles, removed {removed}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
