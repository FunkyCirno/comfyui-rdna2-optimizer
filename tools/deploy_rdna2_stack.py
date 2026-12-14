#!/usr/bin/env python3
"""
Portable RDNA 2 (RX 6600 / gfx1030-gfx1032) Optimization Stack Manager for ComfyUI.

Safely builds, installs, exports, and verifies all RDNA 2 optimizations WITHOUT
ever overwriting PyTorch ROCm. Uses paths relative to this repository so it works
from any clone location after an OS reinstall.

Usage:
  python tools/deploy_rdna2_stack.py --deploy-all --target /path/to/ComfyUI-rdna2
  python tools/deploy_rdna2_stack.py --check --target /path/to/ComfyUI-rdna2
  python tools/deploy_rdna2_stack.py --build-kernels --target /path/to/ComfyUI-rdna2
  python tools/deploy_rdna2_stack.py --install-wheel --target /path/to/ComfyUI-rdna2
"""

import argparse
import ctypes
import os
import py_compile
import shutil
import subprocess

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TARGET = os.path.expanduser("~/ComfyUI-rdna2")
HIP_SRC = os.path.join(REPO_DIR, "kernels", "rdna2_flash_attn.hip")
FA_PY_SRC = os.path.join(REPO_DIR, "kernels", "rdna2_flash_attn.py")
FBCACHE_SRC = os.path.join(REPO_DIR, "custom_nodes", "rdna2_krea2_cache.py")
WHEEL_PATH = os.path.join(REPO_DIR, "wheels", "comfy_kitchen-0.2.44-cp312-abi3-linux_x86_64.whl")
PATCH_FILE = os.path.join(REPO_DIR, "patches", "comfyui_rdna2_optimizations.patch")

PATCHED_FILES = [
    "comfy/ldm/cosmos/blocks.py",
    "comfy/ldm/cosmos/predict2.py",
    "comfy/ldm/krea2/model.py",
    "comfy/ldm/modules/attention.py",
    "comfy/model_management.py",
    "comfy/ops.py",
    "comfy/pinned_memory.py",
    "comfy/samplers.py",
    "comfy/sd.py",
    "comfy/text_encoders/llama.py",
    "comfy/utils.py",
    "comfy/weight_adapter/bypass.py",
]

REQUIRED_SO_SYMBOLS = [
    "rdna2_flash_attn_fwd",
    "rdna2_rmsnorm_plus1_fp16",
    "rdna2_rmsnorm_adaln_fp16",
    "rdna2_qknorm_rope_d128_fp16",
    "rdna2_gated_residual_add_fp16",
    "rdna2_gated_residual_add_bf16",
    "rdna2_layernorm_adaln",
    "rdna2_swiglu_fp16",
    "rdna2_mul_sigmoid_fp16",
]


def run(cmd, **kwargs):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, **kwargs)


def build_kernels(target: str):
    so_out = os.path.join(target, "comfy", "ldm", "modules", "_rdna2_flash_attn.so")
    hipcc = "/opt/rocm/bin/hipcc"
    if not os.path.isfile(hipcc):
        hipcc = shutil.which("hipcc") or hipcc
    run([
        hipcc, "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx1030", "--offload-arch=gfx1032",
        "-o", so_out, HIP_SRC,
    ])
    print(f"[OK] Compiled {so_out}")


def install_wheel(target: str):
    if not os.path.isfile(WHEEL_PATH):
        raise FileNotFoundError(f"Missing wheel: {WHEEL_PATH}")
    venv_py = os.path.join(target, ".venv", "bin", "python")
    uv_bin = shutil.which("uv")
    if uv_bin:
        run([uv_bin, "pip", "install", "--python", venv_py, "--no-deps", "--force-reinstall", WHEEL_PATH])
    else:
        run([venv_py, "-m", "pip", "install", "--no-deps", "--force-reinstall", WHEEL_PATH])
    print(f"[OK] Installed {os.path.basename(WHEEL_PATH)} (--no-deps, PyTorch untouched)")


def install_standalone_files(target: str):
    pairs = [
        (FA_PY_SRC, os.path.join(target, "comfy", "ldm", "modules", "rdna2_flash_attn.py")),
        (FBCACHE_SRC, os.path.join(target, "custom_nodes", "rdna2_krea2_cache.py")),
    ]
    for src, dst in pairs:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        print(f"[OK] Installed {dst}")


def apply_patch(target: str):
    if not os.path.isfile(PATCH_FILE):
        raise FileNotFoundError(f"Missing patch file: {PATCH_FILE}")
    run(["git", "-C", target, "apply", "--check", PATCH_FILE])
    run(["git", "-C", target, "apply", PATCH_FILE])
    install_standalone_files(target)
    print(f"[OK] Applied {PATCH_FILE} cleanly to {target}")


def check_stack(target: str):
    print(f"=== Verifying RDNA 2 Optimization Stack in {target} ===")
    files_to_check = [os.path.join(target, p) for p in PATCHED_FILES] + [
        os.path.join(target, "comfy", "ldm", "modules", "rdna2_flash_attn.py"),
        os.path.join(target, "custom_nodes", "rdna2_krea2_cache.py"),
    ]
    for fp in files_to_check:
        py_compile.compile(fp, doraise=True)
    print(f"[OK] Syntax check passed for all {len(files_to_check)} Python modules")

    so_path = os.path.join(target, "comfy", "ldm", "modules", "_rdna2_flash_attn.so")
    lib = ctypes.CDLL(so_path)
    for sym in REQUIRED_SO_SYMBOLS:
        assert hasattr(lib, sym), f"Missing symbol {sym} in {so_path}"
    print(f"[OK] _rdna2_flash_attn.so exports all {len(REQUIRED_SO_SYMBOLS)} HIP kernels")

    venv_py = os.path.join(target, ".venv", "bin", "python")
    env = os.environ.copy()
    env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    code = f"""
import sys, importlib.metadata
sys.path.insert(0, {target!r})
import torch, comfy_kitchen as ck
assert torch.cuda.is_available(), "CUDA/ROCm not available"
assert "rocm" in torch.__version__, f"Unexpected torch version: {{torch.__version__}}"
from comfy_kitchen.registry import registry
assert registry.is_available("hip"), "comfy_kitchen HIP backend missing"
import comfy.model_management as mm
import comfy.ldm.modules.rdna2_flash_attn as fa
assert fa.RDNA2_FLASH_ATTN_AVAILABLE
import comfy.weight_adapter.bypass as bp
assert hasattr(bp, "_fast_linear_lora_params")
sys.path.insert(0, {os.path.join(target, "custom_nodes")!r})
import rdna2_krea2_cache as fbc
assert "RDNA2Krea2FirstBlockCache" in fbc.NODE_CLASS_MAPPINGS
ck_ver = importlib.metadata.version("comfy-kitchen")
print(f"[OK] PyTorch={{torch.__version__}} | GPU={{torch.cuda.get_device_name(0)}}")
print(f"[OK] comfy-kitchen={{ck_ver}} | HIP backend active | MAX_PINNED_MEMORY={{mm.MAX_PINNED_MEMORY/1024**3:.2f}} GiB")
print("[OK] FlashAttention-2 V2 + Fused Krea2/Anima + Fused Bypass LoRA + Krea2 FBCache: ALL ACTIVE")
"""
    run([venv_py, "-c", code], env=env)
    print("=== ALL CHECKS PASSED ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=DEFAULT_TARGET, help="Target ComfyUI-rdna2 directory")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--apply-patch", action="store_true")
    ap.add_argument("--build-kernels", action="store_true")
    ap.add_argument("--install-wheel", action="store_true")
    ap.add_argument("--deploy-all", action="store_true")
    args = ap.parse_args()

    target = os.path.abspath(os.path.expanduser(args.target))

    if args.deploy_all:
        apply_patch(target)
        build_kernels(target)
        install_wheel(target)
        check_stack(target)
        return

    if args.apply_patch:
        apply_patch(target)
    if args.build_kernels:
        build_kernels(target)
    if args.install_wheel:
        install_wheel(target)
    if args.check or not any([args.apply_patch, args.build_kernels, args.install_wheel]):
        check_stack(target)


if __name__ == "__main__":
    main()
