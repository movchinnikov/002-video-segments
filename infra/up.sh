#!/usr/bin/env bash
# Starts the whole demo stack (waits for the Docker daemon first).
#   up.sh             build and start (needs the registries: Docker Hub, MCR, Quay)
#   up.sh --no-build  start with the images that are already built (works offline)
set -euo pipefail
cd "$(dirname "$0")"
for _ in $(seq 1 40); do docker info >/dev/null 2>&1 && break; sleep 3; done
if [ "${1:-}" = "--no-build" ]; then
  docker compose up -d
else
  # one retry: registries sometimes time out on the TLS handshake
  docker compose up -d --build || { echo "build failed, retrying once in 10 s..."; sleep 10; docker compose up -d --build; }
fi
