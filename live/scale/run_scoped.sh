#!/usr/bin/env bash
# Run a capacity ramp inside a memory-capped systemd user scope.
#   live/scale/run_scoped.sh <MemoryMax in GB> <python -m live.scale.ramp args...>
# MemoryMax is a hard cgroup ceiling (the kernel OOM-kills inside the scope, never
# system wide); swap is off for the scope; TasksMax bounds forks. The policy's RAM
# guard (stop adding below 14 GB MemAvailable, close below 10 GB) works inside it.
set -euo pipefail
gb="${1:?memory cap in GB}"
shift
exec systemd-run --user --scope --quiet \
  -p "MemoryMax=${gb}G" -p MemorySwapMax=0 -p TasksMax=8000 \
  -- "$@"
