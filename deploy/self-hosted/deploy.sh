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
# deploy puts back. Empty only when nothing is running (the first deploy):
# a host that cannot say what serves cannot undo a roll, so it does not roll.
if ! container="$("${compose[@]}" ps -q app)"; then
  echo "deploy.sh: compose cannot say what serves; not rolling" >&2
  exit 1
fi
container="$(printf '%s' "$container" | head -n1)"
serving=""
if [ -n "$container" ] && ! serving="$(docker inspect -f '{{.Image}}' "$container")"; then
  echo "deploy.sh: cannot read the image of the running app ($container); not rolling" >&2
  exit 1
fi
put_back() {
  if [ -z "$serving" ]; then
    echo "deploy.sh: the deploy failed and no earlier image was running:" \
         "THE RELEASE THAT FAILED IS SERVING" >&2
    return 0
  fi
  if [ "$serving" = "$built" ]; then
    # A rebuild of the same commit: the image that failed IS the one that
    # was serving, so there is nothing else to put back.
    echo "deploy.sh: the deploy failed; the image that was serving is the one that" \
         "failed ($serving): THE RELEASE THAT FAILED IS SERVING" >&2
    return 0
  fi
  echo "deploy.sh: the deploy failed; putting $serving back" >&2
  if docker tag "$serving" huggingarch:local && "${compose[@]}" up -d; then
    echo "deploy.sh: rolled back to $serving" >&2
    # The roll-back restores the image, not the state the failed release may
    # have written. Say whether what serves now answers at all.
    if python3 tools/post_deploy_smoke.py http://127.0.0.1:8000 --gallery-wait 120; then
      echo "deploy.sh: the release put back passes its smoke" >&2
    else
      echo "deploy.sh: THE RELEASE PUT BACK DOES NOT PASS ITS SMOKE; check what serves" >&2
    fi
  else
    echo "deploy.sh: THE ROLL-BACK TO $serving FAILED; check what serves" >&2
  fi
}
# Any failure once the stack is rolled puts the previous image back — not just
# a failed smoke: `up -d` itself, reading the engine hash, the image prune.
rolled=0
finish() {
  status=$?
  if [ "$status" != 0 ] && [ "$rolled" = 1 ]; then
    put_back
  fi
  exit "$status"
}
trap finish EXIT
"${compose[@]}" build app
built="$(docker image inspect -f '{{.Id}}' huggingarch:local)"
# Before rolling: this engine's release artifacts must be published
# (`backend.release_layers`). A release that pulls none boots cold and
# computes every view on request — the public Gallery and Scaling answered
# 503 for hours after one shipped unpublished — and rolling it is worse than
# keeping what serves. HA_ALLOW_COLD=1 rolls anyway.
# It also proves the new image can reach the internet through the route (it
# reads Supabase through HTTP_PROXY) before anything is rolled onto it, which
# is why it runs even when a cold roll is allowed: status 1 is "the indexes
# could not be read", never waivable; 2 is "a layer has none", which
# HA_ALLOW_COLD=1 waives.
layers=0
"${compose[@]}" run --rm --no-deps --entrypoint python app \
  -m backend.release_layers check || layers=$?
if [ "$layers" = 1 ] || { [ "$layers" != 0 ] && [ "${HA_ALLOW_COLD:-0}" != 1 ]; }; then
  echo "deploy.sh: not rolling (release_layers check exited $layers)" >&2
  exit 1
fi
# The engine hash the new image serves, read inside it (no host Python env).
# Before the roll: a failure here must not leave an unsmoked release serving.
engine="$("${compose[@]}" run --rm --no-deps --entrypoint python app \
  -c 'from backend.fingerprint import engine_version; print(engine_version())')"
# From here the previous release may already be gone — `up -d` recreates the
# app before it reports — so the undo is armed before the roll, not after it.
rolled=1
"${compose[@]}" up -d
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
  exit 1                       # the trap puts the previous image back
fi
# Each build leaves the previous image dangling; the VM's disk is bounded.
# Housekeeping, after the release is accepted: a failure here is not a failed
# deploy (and must not put a release that passed its smoke back).
docker image prune -f >/dev/null \
  || echo "deploy.sh: docker image prune failed; the VM's disk keeps the old layers" >&2
