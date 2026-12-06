#!/usr/bin/env bash
# Build and roll the self-hosted deployment at the checkout's HEAD, then run the
# post-deploy content smoke. The deployer (deployer/autodeploy.py) runs it in
# its own clone inside the Docker VM; whichever checkout runs it, the compose
# project (`name:`), its volume and the secrets file are this host's one copy.
# A smoke the new release fails puts the image that was serving back, so a
# failed deploy leaves the last release that passed its smoke serving.
#   deploy/self-hosted/deploy.sh            # pull, build, restart
#   NO_PULL=1 deploy/self-hosted/deploy.sh  # build what is checked out
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
cd "$root"
# The host's secrets (template: env.example); the deployer passes them.
: "${HA_ENV_FILE:?set HA_ENV_FILE to the host secrets file}"
[ -f "$HA_ENV_FILE" ] || { echo "missing $HA_ENV_FILE (template: $here/env.example)" >&2; exit 1; }
[ "${NO_PULL:-0}" = 1 ] || git pull --ff-only
export HA_GIT_SHA="$(git rev-parse HEAD)"
export HA_GIT_COMMITTED_AT="$(git show -s --format=%cI HEAD)"
# A value of the secrets file (KEY=value, optionally quoted), empty when unset.
secret() { sed -n "s/^$1=['\"]\{0,1\}\([^'\"]*\)['\"]\{0,1\}\$/\1/p" "$HA_ENV_FILE" | tail -n 1; }
compose=(docker compose -f "$here/docker-compose.yml")
# Every service and the build reach the internet through the route
# (HA_EGRESS_PORT, from the deployer); NO_PROXY keeps loopback, the compose
# services' own names and the secrets' extra NO_PROXY names direct.
services="$(HA_NO_PROXY=- "${compose[@]}" --env-file "$HA_ENV_FILE" config --services | paste -sd, -)"
extra="$(secret NO_PROXY)"
export HA_NO_PROXY="localhost,127.0.0.1,::1,$services${extra:+,$extra}"
compose+=(--env-file "$HA_ENV_FILE")
# The image serving right now, read off the running container — not the
# `huggingarch:local` tag, which the build below moves. This is what a failed
# smoke puts back; empty on the first deploy, when there is nothing to put back.
serving=""
container="$("${compose[@]}" ps -q app 2>/dev/null | head -n1 || true)"
if [ -n "$container" ]; then
  serving="$(docker inspect -f '{{.Image}}' "$container" 2>/dev/null || true)"
fi
put_back() {
  if [ -z "$serving" ]; then
    echo "deploy.sh: the smoke failed and no earlier image was running:" \
         "THE RELEASE THAT FAILED ITS SMOKE IS SERVING" >&2
    return 0
  fi
  echo "deploy.sh: the smoke failed; putting $serving back" >&2
  if docker tag "$serving" huggingarch:local && "${compose[@]}" up -d; then
    echo "deploy.sh: rolled back to $serving" >&2
  else
    echo "deploy.sh: THE ROLL-BACK TO $serving FAILED; check what serves" >&2
  fi
}
"${compose[@]}" build app
# Before rolling: this engine's release artifacts must be published
# (`backend.release_layers`). A release that pulls none boots cold and
# computes every view on request — the public Gallery and Scaling answered
# 503 for hours after one shipped unpublished — and rolling it is worse than
# keeping what serves. HA_ALLOW_COLD=1 rolls anyway.
if [ "${HA_ALLOW_COLD:-0}" != 1 ]; then
  "${compose[@]}" run --rm --no-deps --entrypoint python app \
    -m backend.release_layers check
fi
"${compose[@]}" up -d
# The engine hash the new image serves, read inside it (no host Python env).
engine="$("${compose[@]}" run --rm --no-deps --entrypoint python app \
  -c 'from backend.fingerprint import engine_version; print(engine_version())')"
failed=0
python3 tools/post_deploy_smoke.py http://127.0.0.1:8000 \
  --expect-version "$engine" --version-wait 900 --gallery-wait 600 || failed=1
# Through the public edge too (Cloudflare -> tunnel -> app) when the host names
# its public URL (HA_PUBLIC_URL): the loopback smoke cannot see a broken
# tunnel or DNS record.
if [ "$failed" = 0 ] && [ -n "${HA_PUBLIC_URL:-}" ]; then
  python3 tools/post_deploy_smoke.py "$HA_PUBLIC_URL" \
    --expect-version "$engine" --version-wait 300 --gallery-wait 300 || failed=1
fi
if [ "$failed" = 1 ]; then
  put_back
  exit 1
fi
# Each build leaves the previous image dangling; the VM's disk is bounded.
docker image prune -f >/dev/null
