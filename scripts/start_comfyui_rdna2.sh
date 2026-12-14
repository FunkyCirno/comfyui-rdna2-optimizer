#!/usr/bin/env bash
set -euo pipefail

# Optimized launch script for AMD Radeon RX 6600 (RDNA 2 / gfx1032) on Arch Linux + ROCm 7.2
# Override COMFY_DIR if you cloned ComfyUI-rdna2 to a different location.
COMFY_DIR="${COMFY_DIR:-$HOME/ComfyUI-rdna2}"

# Required on ROCm to expose Navi 23 (gfx1032) as gfx1030
export HSA_OVERRIDE_GFX_VERSION=10.3.0

# jemalloc reduces host RAM fragmentation on 16 GB systems running DynamicVRAM
if [ -f /usr/lib/libjemalloc.so.2 ]; then
    export LD_PRELOAD=/usr/lib/libjemalloc.so.2
fi

cd "$COMFY_DIR"
# Do NOT pass --disable-pinned-memory or --cache-classic on 16 GB RAM:
# - Pinned memory (with 50% / 7.75 GiB Linux ceiling) keeps the GPU locked at 99% with zero stalls.
# - DynamicVRAM manages RAM <-> VRAM streaming for 12+ GB models automatically.
exec .venv/bin/python main.py --listen --enable-dynamic-vram "$@"
