# Technical Notes & Optimization Roadmap — AMD RDNA 2 (RX 6600)

## 1. Target Hardware & Environment
* **GPU:** AMD Radeon RX 6600 8 GB VRAM (Navi 23 / `gfx1032`, exposed as `gfx1030` via `HSA_OVERRIDE_GFX_VERSION=10.3.0`), 28 CUs (14 WGPs), 32 MB L3 Infinity Cache, 128-bit GDDR6 (224 GB/s), no WMMA (SIMT DP4A `v_dot4_i32_i8`).
* **Host:** Ryzen 5 5600, 16 GB RAM + 4 GB `/dev/zram0`, PCIe 3.0 x8 (~6.2 GB/s H2D).
* **Stack:** Arch Linux, Python `3.12.14`, ROCm `7.2`, PyTorch `2.15.0.dev20260827+rocm7.2`.

---

## 2. Implemented Optimizations

1. **`comfy-kitchen 0.2.44` HIP SIMT GEMM (`patches/comfy_kitchen_rdna2_v0.2.44.patch`):**
   * Forward-ported RDNA 2 SIMT GEMM kernels (`int8_tensorwise`, `w6a8_int8`, `asym_w4a8_int8`) to `0.2.44`.
   * Tuned `128×128×64` tile geometry for Navi 23's 28 CUs and 32 MB L3.
   * Implemented scoped `reuse_quantized_input()` compatible with `torch.inference_mode()`.

2. **Pure HIP Wave32 FlashAttention-2 V2 + Fused DiT Kernels (`kernels/rdna2_flash_attn.hip`):**
   * Zero AOTriton / PyTorch C++ ABI dependency (`ctypes` C API).
   * `BM=128, BN=64`, XOR-swizzled LDS `Ks`, 1-cycle DPP `xor1`/`xor2` + `ds_swizzle` `xor4`, exact power-of-2 softmax renormalization (`l_i > 64 -> *= 2^-6, m_i += 6.0f`), FP16 & BF16, `D=64/128`, native GQA, automatic strided-Q contiguity guard against 4 KB L1 set-aliasing.
   * Fused Krea2 FP16 kernels: `RMSNorm(+1)`, `RMSNorm+AdaLN`, `QKNorm+RoPE (BHLD)`, `GatedResidualAdd`, `SwiGLU`, `MulSigmoid`.
   * Fused Anima / Cosmos Predict2 BF16/FP16 kernels: `LayerNorm+AdaLN` (1-pass) and in-place `GatedResidualAdd`.

3. **DynamicVRAM / Pinned Memory Fix (`comfy/model_management.py`):**
   * Raised Linux `MAX_PINNED_MEMORY` floor from 40% (`6.20 GiB`) to 50% (`7.75 GiB`) and fixed eviction tier ordering (`LOADED_PIN_SUBSETS + PIN_SUBSETS`) to eliminate per-step `cudaHostUnregister()` GPU pipeline drains.

4. **Fused In-Place Bypass LoRA (`comfy/weight_adapter/bypass.py`, `comfy/sd.py`):**
   * Eliminates per-step dequantize/add/requantize on offloaded INT8 weights, replaces ~504 MB temporary allocations per MLP layer with in-place `addmm_`, caches dtype casts once, fuses stacked LoRAs, and fixes multi-LoRA injection key collisions.

5. **Native `comfy_quant` Text Encoder Converter (`tools/quantize_text_encoder.py`):**
   * Streaming layer-by-layer conversion (`< 3 GB` peak RAM) from `.gguf` or `.safetensors` to native `w6a8_int8`, `asym_w4a8_int8`, or `int8_tensorwise`.
   * Validated on `Qwen3-VL-4B` (`W6A8`: 5.5× faster load, -737 MB VRAM vs GGUF `Q4_K_M`, `cos = 0.999381`) and `Qwen3-0.6B` (`W6A8`: 1.75× faster warm encode, `cos = 0.996669`).

6. **Optional `RDNA2 Krea2 First-Block Cache` (`custom_nodes/rdna2_krea2_cache.py`):**
   * Optional step-caching node storing cached residuals in CPU RAM (`0 MB` extra VRAM), zero overhead when unused.

---

## 3. Future Ideas
* **Small-M GEMM tuning (`M = 64–256`):** Add a specialized small-`BM` / Split-K dispatch path in `comfy-kitchen` for short-sequence text encoder prefill and small-batch DiT prompts.
* **Extended architecture fusion:** Port the same single-pass `LayerNorm/RMSNorm + AdaLN + RoPE` fusion pattern to future DiT architectures (Flux, Wan, Qwen-Image).
* **Upstream forward-porting:** Keep `patches/comfyui_rdna2_optimizations.patch` updated as `Comfy-Org/ComfyUI` advances to `0.48+`.
