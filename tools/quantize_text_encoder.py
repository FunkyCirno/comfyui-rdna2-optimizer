#!/usr/bin/env python3
"""
Streaming Text Encoder Quantizer for AMD RDNA 2 (comfy-kitchen native formats).
Converts FP16/BF16/FP8 .safetensors OR .gguf text encoders layer-by-layer into
ComfyUI-native comfy_quant .safetensors:
  - w6a8 : w6a8_int8       (6-bit uniform + ConvRot-256 + FP8 group scales; recommended from GGUF)
  - w4a8 : asym_w4a8_int8  (4-bit Lloyd-Max + ConvRot-256 + FP8 group scales; recommended from FP16/BF16)
  - int8 : int8_tensorwise (8-bit rowwise + ConvRot-256)

Safe for 16 GB RAM / 8 GB VRAM: processes one weight tensor at a time on GPU.
"""

import argparse
import gc
import importlib.util
import json
import os
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SKIP_PATTERNS = (
    "embed_tokens",
    "token_embd",
    "lm_head",
    "norm",
    "bias",
    "visual.",
    "patch_embed",
    "merger",
    "pos_embed",
)


def should_quantize(name: str, shape: tuple[int, ...], group_size: int, convrot_gs: int) -> bool:
    if not name.endswith(".weight") or len(shape) != 2:
        return False
    low = name.lower()
    for pat in SKIP_PATTERNS:
        if pat in low:
            return False
    n, k = shape
    return k >= convrot_gs and (k % convrot_gs) == 0 and (k % group_size) == 0 and (n % 16) == 0


def make_comfy_quant_tensor(meta: dict) -> torch.Tensor:
    raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


def quantize_one_weight(w_fp: torch.Tensor, fmt: str, device: torch.device, group_size: int = 16, convrot_gs: int = 256):
    from comfy_kitchen.tensor.w4a8_int8 import quantize_w4a8_int8_weight
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    w_gpu = w_fp.to(device=device, dtype=torch.float32)
    out = {}
    if fmt == "w4a8":
        qdata, s_rel, s_channel, correction, codebook = quantize_w4a8_int8_weight(
            w_gpu, group_size=group_size, convrot_groupsize=convrot_gs,
            symmetric=True, scale_dtype=torch.float8_e4m3fn, codebook=True, bits=4, scale_search=True,
        )
        out["weight"] = qdata.cpu().contiguous()
        out["weight_s_rel"] = s_rel.view(torch.uint8).cpu().contiguous()
        out["weight_s_channel"] = s_channel.cpu().contiguous()
        if codebook is not None:
            out["weight_codebook"] = codebook.cpu().contiguous()
        if correction is not None:
            out["weight_correction"] = correction.cpu().contiguous()
        out["comfy_quant"] = make_comfy_quant_tensor({
            "format": "asym_w4a8_int8", "group_size": group_size, "convrot_groupsize": convrot_gs,
        })
    elif fmt == "w6a8":
        qdata, s_rel, s_channel, correction, _ = quantize_w4a8_int8_weight(
            w_gpu, group_size=group_size, convrot_groupsize=convrot_gs,
            symmetric=True, scale_dtype=torch.float8_e4m3fn, codebook=False, bits=6, scale_search=True,
        )
        out["weight"] = qdata.cpu().contiguous()
        out["weight_s_rel"] = s_rel.view(torch.uint8).cpu().contiguous()
        out["weight_s_channel"] = s_channel.cpu().contiguous()
        if correction is not None:
            out["weight_correction"] = correction.cpu().contiguous()
        out["comfy_quant"] = make_comfy_quant_tensor({
            "format": "w6a8_int8", "group_size": group_size, "convrot_groupsize": convrot_gs,
        })
    elif fmt == "int8":
        qdata, params = TensorWiseINT8Layout.quantize(
            w_gpu.to(torch.float16), convrot=True, convrot_groupsize=convrot_gs,
        )
        out["weight"] = qdata.cpu().contiguous()
        out["weight_scale"] = params.scale.cpu().contiguous()
        out["comfy_quant"] = make_comfy_quant_tensor({
            "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": convrot_gs,
        })
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    del w_gpu
    return out


def iter_input_tensors(in_path: str, comfyui_dir: str):
    if in_path.endswith(".safetensors"):
        with safe_open(in_path, framework="pt", device="cpu") as f:
            for k in list(f.keys()):
                yield k, f.get_tensor(k)
    elif in_path.endswith(".gguf"):
        pkg_dir = os.path.join(comfyui_dir, "custom_nodes", "ComfyUI-GGUF")
        spec = importlib.util.spec_from_file_location(
            "comfyui_gguf_pkg", os.path.join(pkg_dir, "__init__.py"),
            submodule_search_locations=[pkg_dir],
        )
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["comfyui_gguf_pkg"] = pkg
        loader_spec = importlib.util.spec_from_file_location("comfyui_gguf_pkg.loader", os.path.join(pkg_dir, "loader.py"))
        loader_mod = importlib.util.module_from_spec(loader_spec)
        sys.modules["comfyui_gguf_pkg.loader"] = loader_mod
        loader_spec.loader.exec_module(loader_mod)
        dequant_mod = sys.modules["comfyui_gguf_pkg.dequant"]

        sd = loader_mod.gguf_clip_loader(in_path)
        for k in list(sd.keys()):
            t = sd.pop(k)
            if dequant_mod.is_quantized(t):
                t = dequant_mod.dequantize_tensor(t, dtype=torch.float16)
            yield k, t
    else:
        raise ValueError(f"Unsupported input file: {in_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="Input .safetensors or .gguf text encoder")
    ap.add_argument("output", help="Output comfy_quant .safetensors")
    ap.add_argument("--format", choices=["w4a8", "w6a8", "int8"], default="w6a8")
    ap.add_argument("--fp-dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--comfyui-dir", default=os.path.expanduser("~/ComfyUI-rdna2"))
    ap.add_argument("--keep-edge-layers", action="store_true")
    args = ap.parse_args()

    comfyui_dir = os.path.abspath(os.path.expanduser(args.comfyui_dir))
    sys.path.insert(0, comfyui_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp_dtype = torch.float16 if args.fp_dtype == "fp16" else torch.bfloat16

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    out_sd = {}
    n_quant = n_kept = bytes_quant = bytes_kept = 0

    for idx, (k, t) in enumerate(iter_input_tensors(args.input, comfyui_dir)):
        do_q = should_quantize(k, tuple(t.shape), group_size=16, convrot_gs=256)
        if do_q and args.keep_edge_layers and (".layers.0." in k or ".layers.35." in k or ".layers.27." in k):
            do_q = False

        if do_q:
            prefix = k[:-len("weight")]
            q_parts = quantize_one_weight(t, args.format, device)
            for sub_k, sub_t in q_parts.items():
                out_sd[prefix + sub_k] = sub_t
                bytes_quant += sub_t.numel() * sub_t.element_size()
            n_quant += 1
        else:
            keep_t = t.to(dtype=fp_dtype).contiguous() if t.is_floating_point() else t.contiguous()
            out_sd[k] = keep_t
            bytes_kept += keep_t.numel() * keep_t.element_size()
            n_kept += 1

        del t
        if (idx + 1) % 40 == 0:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            print(f"  processed {idx+1} tensors... (quant={n_quant}, kept={n_kept})", flush=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    print(f"Saving {len(out_sd)} tensors to {args.output}...", flush=True)
    save_file(out_sd, args.output)
    dt = time.perf_counter() - t0
    in_mb = os.path.getsize(args.input) / (1024 ** 2)
    out_mb = os.path.getsize(args.output) / (1024 ** 2)
    print(
        f"DONE in {dt:.1f}s | fmt={args.format} | quant_layers={n_quant} ({bytes_quant/1024**2:.1f} MB) | "
        f"kept_fp={n_kept} ({bytes_kept/1024**2:.1f} MB) | input={in_mb:.1f} MB -> output={out_mb:.1f} MB"
    )


if __name__ == "__main__":
    main()
