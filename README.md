# ComfyUI RDNA 2 Optimizer

Low-level HIP/ROCm optimization stack for quantized DiT models (`INT8`, `W6A8`, `W4A8`) on **AMD RDNA 2** GPUs (tested on **RX 6600 8 GB / 16 GB RAM / ROCm 7.2**). Zero AOTriton dependency, zero quality loss.

## Results (RX 6600 8 GB, `1152×1728`, 8 steps)

| Benchmark | Before | After |
| :--- | :---: | :---: |
| Krea2 Turbo INT8 (finetunes) KSampler | `~17.0 s/it` | **`12.71 s/it`** |
| Krea2 full image (warm, Tiled VAE) | `~160–180 s` | **`104.6 s`** |
| Periodic `15–16 s` pinned-memory spikes | Every 3–4 steps | **Eliminated (`evict=0`)** |
| Bypass LoRA extra VRAM (MLP, rank 32) | `+504 MB` | **`+0.49 MB`** (`2.7×` faster on 2 LoRAs) |
| Krea2 Text Encoder (`Qwen3-VL-4B` W6A8 vs GGUF) | `18.2 s` load / `4.65 GB` | **`3.3 s` load / `3.92 GB`** (`cos = 0.9994`) |
| Anima (`Cosmos`) fused `LayerNorm+AdaLN` / `GatedAdd` | `31.4 ms` / `22.7 ms` | **`4.7 ms` (`6.7×`) / `5.6 ms` (`4.1×`)** |

## What's Included

- **`wheels/` & `patches/comfy_kitchen_rdna2_v0.2.44.patch`** — `comfy-kitchen 0.2.44` with Navi 23 tuned SIMT GEMM (`128×128×64`) and `reuse_quantized_input()`.
- **`kernels/rdna2_flash_attn.hip`** — Pure HIP Wave32-Uniform FlashAttention-2 V4 (full FP32 `O` accumulation, scalar SMEM `Q` / `v_readlane` `P`, `BN=128`, FP16/BF16, `D=64/128`, native GQA) + fused Krea2 & Anima kernels (`ctypes`, no PyTorch ABI dependency).
- **`patches/comfyui_rdna2_optimizations.patch`** — Hooks for FlashAttention-2, fused DiT kernels, in-place `addmm_` Bypass LoRA (with multi-LoRA stacking fix), and Linux 16 GB pinned-memory fix (`50%` ceiling + VRAM-first eviction).
- **`tools/quantize_text_encoder.py`** — Streaming `.gguf`/`.safetensors` → native `comfy_quant` (`w6a8`/`w4a8`/`int8`) converter (`< 3 GB` RAM).
- **`custom_nodes/rdna2_krea2_cache.py`** — Optional `RDNA2 Krea2 First-Block Cache` node (off by default, `0 MB` extra VRAM).
- **`tools/deploy_rdna2_stack.py`** — One-command installer, kernel compiler, and health check.

## Quick Install (Arch Linux + ROCm 7.2)

```bash
# 1. Clone repos
git clone https://github.com/FunkyCirno/comfyui-rdna2-optimizer.git ~/comfyui-rdna2-optimizer
git clone -b rdna2-all https://github.com/KornienkoDev/ComfyUI.git ~/ComfyUI-rdna2
git -C ~/ComfyUI-rdna2 checkout b5073a2e

# 2. Create venv with PyTorch ROCm 7.2 (do not overwrite torch with requirements.txt)
cd ~/ComfyUI-rdna2 && uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --pre torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/nightly/rocm7.2
grep -viE '^(torch|torchvision|torchaudio)([=<>!~]|$)' requirements.txt > /tmp/reqs_no_torch.txt
uv pip install --python .venv/bin/python -r /tmp/reqs_no_torch.txt

# 3. Apply patches, compile HIP kernels, install wheel, and verify
python ~/comfyui-rdna2-optimizer/tools/deploy_rdna2_stack.py --deploy-all --target ~/ComfyUI-rdna2

# 4. Run
~/comfyui-rdna2-optimizer/scripts/start_comfyui_rdna2.sh
```

## Notes

- Use **`VAE Decode (Tiled)`** at high resolutions (`1152×1728`+) on 8 GB VRAM.
- Use **`Load LoRA (Bypass, Model Only)`** on offloaded INT8 models to avoid per-step dequant/requant overhead.
- Do **not** install `ComfyUI-INT8-Fast-ROCM` (it overrides the native HIP SIMT kernel with slower Triton).
- Do **not** use `--disable-pinned-memory` or `--cache-classic` on 16 GB RAM.

## License

Apache 2.0.
