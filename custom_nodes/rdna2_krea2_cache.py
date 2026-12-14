"""
RDNA2 Krea2 First-Block Cache (FBCache) Node for ComfyUI.

Skips blocks 1..N-1 of Krea2 SingleStreamDiT on denoising steps where Block 0's
residual changed by less than `residual_diff_threshold` (relative L1), reusing
the cached residual of blocks 1..N-1 stored in CPU RAM (0 MB extra VRAM!).

Zero overhead when not attached to a workflow.
"""

import logging
import torch


class _Krea2FBCacheState:
    def __init__(self, threshold: float, start: float, end: float, max_consecutive_skips: int):
        self.threshold = float(threshold)
        self.start = float(start)
        self.end = float(end)
        self.max_consecutive_skips = int(max_consecutive_skips)
        self.reset()

    def reset(self):
        # Keyed by (shape, cond_slot) so CFG / batched passes never collide
        self.prev_b0_res = {}
        self.prev_rem_res = {}
        self.consec_skips = {}
        self.last_sigma = None
        self.call_slot = 0
        self.hits = 0
        self.misses = 0

    def begin_step(self, sigma_val: float, progress: float):
        # Detect new generation (sigma increased or jumped back to start)
        if self.last_sigma is not None and sigma_val > self.last_sigma * 1.0001:
            self.reset()
        if self.last_sigma is None or abs(sigma_val - self.last_sigma) > 1e-6:
            self.call_slot = 0
            self.last_sigma = sigma_val
        else:
            self.call_slot += 1
        return self.call_slot, (self.start <= progress <= self.end)


def apply_krea2_fbcache_blocks(blocks, combined, tvec, freqs, timestep_zero_index, transformer_options, txtlen):
    """Run Krea2 blocks with First-Block Cache when enabled via transformer_options."""
    state: _Krea2FBCacheState = transformer_options.get("rdna2_fbcache_state")
    if state is None or state.threshold <= 0.0 or len(blocks) < 2:
        for i, block in enumerate(blocks):
            transformer_options["block_index"] = i
            combined = block(
                combined, tvec, freqs, None,
                timestep_zero_index=timestep_zero_index,
                transformer_options=transformer_options,
            )
        return combined

    sigmas = transformer_options.get("sample_sigmas")
    cur_sigmas = transformer_options.get("sigmas")
    sigma_val = float(cur_sigmas[0].item()) if cur_sigmas is not None and cur_sigmas.numel() > 0 else 0.0
    progress = 0.5
    if sigmas is not None and sigmas.numel() >= 2:
        s_max = float(sigmas[0].item())
        s_min = float(sigmas[-1].item())
        if s_max > s_min:
            progress = max(0.0, min(1.0, (s_max - sigma_val) / (s_max - s_min)))

    slot, in_window = state.begin_step(sigma_val, progress)
    key = (tuple(combined.shape), slot)

    # Always run Block 0
    b0_in_img = combined[:, txtlen:, :].detach()
    transformer_options["block_index"] = 0
    b0_out = blocks[0](
        combined, tvec, freqs, None,
        timestep_zero_index=timestep_zero_index,
        transformer_options=transformer_options,
    )
    b0_res_img = (b0_out[:, txtlen:, :] - b0_in_img).detach()
    del b0_in_img

    can_skip = False
    rel_diff = 1.0
    prev_b0 = state.prev_b0_res.get(key)
    prev_rem = state.prev_rem_res.get(key)
    consec = state.consec_skips.get(key, 0)

    if in_window and prev_b0 is not None and prev_rem is not None and consec < state.max_consecutive_skips:
        prev_b0_gpu = prev_b0.to(device=b0_res_img.device, dtype=torch.float32, non_blocking=True)
        cur_f = b0_res_img.float()
        num = (cur_f - prev_b0_gpu).abs().mean().item()
        den = prev_b0_gpu.abs().mean().item() + 1e-6
        rel_diff = num / den
        del prev_b0_gpu, cur_f
        if rel_diff < state.threshold:
            can_skip = True

    if can_skip:
        state.consec_skips[key] = consec + 1
        state.hits += 1
        rem_gpu = prev_rem.to(device=b0_out.device, dtype=b0_out.dtype, non_blocking=True)
        out = b0_out + rem_gpu
        del rem_gpu
        logging.info(f"[Krea2-FBCache] SKIPPED blocks 1..{len(blocks)-1} (rel_diff={rel_diff:.4f} < {state.threshold:.4f}, hits={state.hits})")
        return out

    # Full pass through remaining blocks 1..N-1
    state.consec_skips[key] = 0
    state.misses += 1
    # Save Block 0 residual in CPU RAM (0 MB VRAM!)
    state.prev_b0_res[key] = b0_res_img.to(device="cpu", dtype=torch.float16)
    del b0_res_img

    cur = b0_out
    for i in range(1, len(blocks)):
        transformer_options["block_index"] = i
        cur = blocks[i](
            cur, tvec, freqs, None,
            timestep_zero_index=timestep_zero_index,
            transformer_options=transformer_options,
        )

    # Save remaining blocks residual (cur - b0_out) in CPU RAM (0 MB VRAM!)
    state.prev_rem_res[key] = (cur - b0_out).detach().to(device="cpu", dtype=torch.float16)
    return cur


class RDNA2Krea2FirstBlockCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "residual_diff_threshold": ("FLOAT", {
                    "default": 0.12, "min": 0.0, "max": 0.50, "step": 0.01,
                    "tooltip": "0.00 = off, 0.08 = ultra-safe (~1.2x), 0.12 = balanced (~1.3-1.5x), 0.18 = fast (~1.6x)",
                }),
                "start": ("FLOAT", {
                    "default": 0.15, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Start fraction of denoising where cache can activate (keep >=0.15 to preserve composition).",
                }),
                "end": ("FLOAT", {
                    "default": 0.90, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "End fraction of denoising (keep <=0.90 so the final step runs full detail).",
                }),
                "max_consecutive_skips": ("INT", {
                    "default": 1, "min": 1, "max": 3, "step": 1,
                    "tooltip": "Maximum cached steps in a row (1 recommended for sharpest quality).",
                }),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "RDNA2 Optimization"

    def patch(self, model, residual_diff_threshold, start, end, max_consecutive_skips):
        m = model.clone()
        if residual_diff_threshold <= 0.0:
            return (m,)
        state = _Krea2FBCacheState(residual_diff_threshold, start, end, max_consecutive_skips)
        m.model_options = m.model_options.copy()
        to = m.model_options.get("transformer_options", {}).copy()
        to["rdna2_fbcache_state"] = state
        to["rdna2_fbcache_fn"] = apply_krea2_fbcache_blocks
        m.model_options["transformer_options"] = to
        return (m,)


NODE_CLASS_MAPPINGS = {
    "RDNA2Krea2FirstBlockCache": RDNA2Krea2FirstBlockCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RDNA2Krea2FirstBlockCache": "RDNA2 Krea2 First-Block Cache",
}
