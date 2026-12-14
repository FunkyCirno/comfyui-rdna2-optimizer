"""Pure HIP Wave32 FlashAttention-2 Forward + Fused RMSNorm(+1) for AMD RDNA 2.

Loads `_rdna2_flash_attn.so` via ctypes (zero AOTriton / zero PyTorch C++ ABI dependency).
Supports FP16 and BF16, head_dim 64 and 128, arbitrary strides (no contiguous/bmm copy),
native GQA (H_q % H_kv == 0, zero KV repeat_interleave), and direct output layout writing.
"""

import ctypes
import logging
import math
import os
from typing import Optional

import torch

_LIB = None
RDNA2_FLASH_ATTN_AVAILABLE = False

_SO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rdna2_flash_attn.so")
if os.path.isfile(_SO_PATH):
    try:
        _LIB = ctypes.CDLL(_SO_PATH)
        _LIB.rdna2_flash_attn_fwd.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB.rdna2_flash_attn_fwd.restype = ctypes.c_int

        _LIB.rdna2_rmsnorm_plus1_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _LIB.rdna2_rmsnorm_plus1_fp16.restype = ctypes.c_int

        _LIB.rdna2_rmsnorm_adaln_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _LIB.rdna2_rmsnorm_adaln_fp16.restype = ctypes.c_int

        _LIB.rdna2_qknorm_rope_d128_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_void_p,
        ]
        _LIB.rdna2_qknorm_rope_d128_fp16.restype = ctypes.c_int

        _LIB.rdna2_gated_residual_add_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB.rdna2_gated_residual_add_fp16.restype = ctypes.c_int

        _LIB.rdna2_swiglu_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
        ]
        _LIB.rdna2_swiglu_fp16.restype = ctypes.c_int

        _LIB.rdna2_mul_sigmoid_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
        ]
        _LIB.rdna2_mul_sigmoid_fp16.restype = ctypes.c_int

        _LIB.rdna2_layernorm_adaln.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB.rdna2_layernorm_adaln.restype = ctypes.c_int

        _LIB.rdna2_gated_residual_add_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB.rdna2_gated_residual_add_bf16.restype = ctypes.c_int
        RDNA2_FLASH_ATTN_AVAILABLE = True
    except Exception as e:
        logging.warning(f"Failed to load _rdna2_flash_attn.so: {e}")
        _LIB = None


def _aligned16_strides(t: torch.Tensor) -> bool:
    if (t.data_ptr() & 15) != 0:
        return False
    if t.stride(-1) != 1:
        return False
    # 2 bytes per fp16/bf16 element; strides along B, H, S must keep 16-byte row alignment
    return ((t.stride(0) & 7) == 0) and ((t.stride(1) & 7) == 0) and ((t.stride(2) & 7) == 0)


def try_rdna2_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    mask: Optional[torch.Tensor] = None,
    skip_reshape: bool = False,
    skip_output_reshape: bool = False,
    scale: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """Run pure HIP Wave32 FlashAttention-2 forward if eligible; return None to fall back."""
    if not RDNA2_FLASH_ATTN_AVAILABLE or mask is not None:
        return None
    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        return None
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return None

    if skip_reshape:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return None
        b, h_q, s_q, d = q.shape
        bk, h_kv, s_kv, dk = k.shape
        bv, h_v, s_v, dv = v.shape
        if b != bk or b != bv or h_kv != h_v or s_kv != s_v or d != dk or d != dv:
            return None
        q4, k4, v4 = q, k, v
    else:
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            return None
        b, s_q, q_dim = q.shape
        bk, s_kv, k_dim = k.shape
        bv, s_v, v_dim = v.shape
        if b != bk or b != bv or s_kv != s_v or k_dim != v_dim or (q_dim % heads) != 0:
            return None
        d = q_dim // heads
        if d <= 0 or (k_dim % d) != 0:
            return None
        h_q = heads
        h_kv = k_dim // d
        # Zero-copy strided views [B, H, S, D]
        q4 = q.view(b, s_q, h_q, d).transpose(1, 2)
        k4 = k.view(b, s_kv, h_kv, d).transpose(1, 2)
        v4 = v.view(b, s_kv, h_kv, d).transpose(1, 2)

    if d not in (64, 128) or s_q <= 0 or s_kv <= 0 or h_kv <= 0 or (h_q % h_kv) != 0:
        return None
    # RDNA 2 L1 (TCP) is 16 KB, 4-way set associative (4 KB set alias).
    # In FlashAttention-2 V2 (TM_Q=8), Q is re-read every KV tile; if Q's sequence stride
    # in bytes aliases L1 sets (multiple of 1 KB, e.g. 4 KB in Cosmos/Anima or 12 KB in Krea2),
    # materializing Q contiguous once (0.15-0.9 ms) avoids 2x-3.4x L1 thrashing!
    if s_kv >= 256 and q4.stride(2) != d and ((q4.stride(2) * 2) & 1023) == 0:
        q4 = q4.contiguous()
    if not (_aligned16_strides(q4) and _aligned16_strides(k4) and _aligned16_strides(v4)):
        return None

    if skip_output_reshape:
        out = torch.empty((b, h_q, s_q, d), dtype=q.dtype, device=q.device)
        o_sb, o_sh, o_ss = out.stride(0), out.stride(1), out.stride(2)
    else:
        out = torch.empty((b, s_q, h_q * d), dtype=q.dtype, device=q.device)
        o_sb, o_sh, o_ss = s_q * h_q * d, d, h_q * d

    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    is_bf16 = 1 if q.dtype == torch.bfloat16 else 0
    stream = torch.cuda.current_stream(q.device).cuda_stream

    with torch.cuda.device(q.device):
        rc = _LIB.rdna2_flash_attn_fwd(
            q4.data_ptr(), k4.data_ptr(), v4.data_ptr(), out.data_ptr(),
            b, h_q, h_kv, s_q, s_kv, d,
            q4.stride(0), q4.stride(1), q4.stride(2),
            k4.stride(0), k4.stride(1), k4.stride(2),
            v4.stride(0), v4.stride(1), v4.stride(2),
            o_sb, o_sh, o_ss,
            sm_scale, is_bf16, stream,
        )
    if rc != 0:
        return None
    return out


_SCALE_DTYPE_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}


def try_rdna2_rmsnorm_plus1(
    x: torch.Tensor, scale: torch.Tensor, eps: float = 1e-5
) -> Optional[torch.Tensor]:
    """Fused FP16 RMSNorm with (1 + scale) weight convention and full FP32 accumulation."""
    if not RDNA2_FLASH_ATTN_AVAILABLE or x.device.type != "cuda" or x.dtype != torch.float16:
        return None
    d = x.shape[-1]
    if d <= 0 or (d & 7) != 0 or d > 8192:
        return None
    scale_code = _SCALE_DTYPE_CODE.get(scale.dtype)
    if scale_code is None or scale.numel() != d:
        return None

    transposed_4d = False
    if x.is_contiguous():
        x_work = x
    elif x.ndim == 4 and x.transpose(1, 2).is_contiguous():
        # Handles Krea2 QKNorm [B, H, L, D] view without allocating a contiguous copy
        x_work = x.transpose(1, 2)
        transposed_4d = True
    else:
        return None

    if (x_work.data_ptr() & 15) != 0:
        return None

    scale_dev = scale if (scale.device == x.device and scale.is_contiguous()) else scale.to(device=x.device).contiguous()
    rows = x_work.numel() // d
    out_work = torch.empty_like(x_work)
    stream = torch.cuda.current_stream(x.device).cuda_stream

    with torch.cuda.device(x.device):
        rc = _LIB.rdna2_rmsnorm_plus1_fp16(
            x_work.data_ptr(), scale_dev.data_ptr(), out_work.data_ptr(),
            rows, d, scale_code, float(eps), stream,
        )
    if rc != 0:
        return None
    return out_work.transpose(1, 2) if transposed_4d else out_work


def try_rdna2_rmsnorm_adaln_fp16(
    x: torch.Tensor,
    norm_scale: torch.Tensor,
    mod_scale: torch.Tensor,
    mod_shift: torch.Tensor,
    eps: float = 1e-5,
) -> Optional[torch.Tensor]:
    """Fused (1 + mod_scale) * RMSNorm(+1)(x) + mod_shift in 1 VRAM pass (FP16)."""
    if (
        not RDNA2_FLASH_ATTN_AVAILABLE
        or x.device.type != "cuda"
        or x.dtype != torch.float16
        or x.ndim != 3
        or not x.is_contiguous()
        or (x.data_ptr() & 15) != 0
    ):
        return None
    b, l, d = x.shape
    if b <= 0 or l <= 0 or d <= 0 or (d & 7) != 0 or d > 8192:
        return None
    scale_code = _SCALE_DTYPE_CODE.get(norm_scale.dtype)
    if scale_code is None or norm_scale.numel() != d:
        return None
    if mod_scale.device != x.device or mod_shift.device != x.device:
        return None
    if mod_scale.dtype != torch.float16 or mod_shift.dtype != torch.float16:
        return None
    ms = mod_scale.reshape(-1, d)
    msh = mod_shift.reshape(-1, d)
    if ms.shape != (b, d) or msh.shape != (b, d):
        return None
    if not ms.is_contiguous() or (ms.data_ptr() & 15) != 0:
        ms = ms.contiguous()
    if not msh.is_contiguous() or (msh.data_ptr() & 15) != 0:
        msh = msh.contiguous()
    if (ms.data_ptr() & 15) != 0 or (msh.data_ptr() & 15) != 0:
        return None

    ns = norm_scale if (norm_scale.device == x.device and norm_scale.is_contiguous()) else norm_scale.to(device=x.device).contiguous()
    out = torch.empty_like(x)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    with torch.cuda.device(x.device):
        rc = _LIB.rdna2_rmsnorm_adaln_fp16(
            x.data_ptr(), ns.data_ptr(), ms.data_ptr(), msh.data_ptr(), out.data_ptr(),
            b, l, d, scale_code, float(eps), stream,
        )
    return out if rc == 0 else None


def try_rdna2_qknorm_rope_d128_fp16(
    x_blhd: torch.Tensor,
    norm_scale: torch.Tensor,
    freqs: torch.Tensor,
    eps: float = 1e-5,
    inplace: bool = False,
    out_bhld: bool = False,
) -> Optional[torch.Tensor]:
    """Fused QKNorm(+1) + 2x2 RoPE on contiguous [B, L, H, 128] FP16 -> returns [B, H, L, 128].

    When out_bhld=True, writes contiguous [B, H, L, 128] directly (avoiding 4 KB L1 set aliasing
    on Q in FlashAttention-2 without any separate transpose copy).
    """
    if (
        not RDNA2_FLASH_ATTN_AVAILABLE
        or x_blhd.device.type != "cuda"
        or x_blhd.dtype != torch.float16
        or x_blhd.ndim != 4
        or x_blhd.shape[-1] != 128
        or not x_blhd.is_contiguous()
        or (x_blhd.data_ptr() & 15) != 0
    ):
        return None
    if (
        freqs is None
        or freqs.device != x_blhd.device
        or freqs.dtype != torch.float32
        or freqs.ndim != 6
        or freqs.shape[1] != 1
        or freqs.shape[3:] != (64, 2, 2)
        or (freqs.data_ptr() & 15) != 0
    ):
        return None
    b, l, h, _ = x_blhd.shape
    if freqs.shape[0] not in (1, b) or freqs.shape[2] < l:
        return None
    if freqs.stride(-1) != 1 or freqs.stride(-2) != 2 or freqs.stride(-3) != 4:
        return None
    f_sb = 0 if freqs.shape[0] == 1 else freqs.stride(0)
    f_sl = freqs.stride(2)
    if (f_sb & 3) != 0 or (f_sl & 3) != 0:
        return None
    scale_code = _SCALE_DTYPE_CODE.get(norm_scale.dtype)
    if scale_code is None or norm_scale.numel() != 128:
        return None

    ns = norm_scale if (norm_scale.device == x_blhd.device and norm_scale.is_contiguous()) else norm_scale.to(device=x_blhd.device).contiguous()
    if out_bhld:
        out = torch.empty((b, h, l, 128), dtype=torch.float16, device=x_blhd.device)
    else:
        out = x_blhd if inplace else torch.empty_like(x_blhd)
    stream = torch.cuda.current_stream(x_blhd.device).cuda_stream
    with torch.cuda.device(x_blhd.device):
        rc = _LIB.rdna2_qknorm_rope_d128_fp16(
            x_blhd.data_ptr(), ns.data_ptr(), freqs.data_ptr(), out.data_ptr(),
            b, l, h, scale_code, 1 if out_bhld else 0, f_sb, f_sl, float(eps), stream,
        )
    if rc != 0:
        return None
    return out if out_bhld else out.transpose(1, 2)


def try_rdna2_gated_residual_add_fp16(
    x: torch.Tensor,
    gate: torch.Tensor,
    delta: torch.Tensor,
    inplace_delta: bool = False,
) -> Optional[torch.Tensor]:
    """Fused x + gate * delta in FP16 (optionally overwriting freshly-created delta in-place)."""
    if (
        not RDNA2_FLASH_ATTN_AVAILABLE
        or x.device.type != "cuda"
        or x.dtype != torch.float16
        or delta.device != x.device
        or delta.dtype != torch.float16
        or gate.device != x.device
        or gate.dtype != torch.float16
        or x.ndim != 3
        or delta.shape != x.shape
        or not x.is_contiguous()
        or not delta.is_contiguous()
        or (x.data_ptr() & 15) != 0
        or (delta.data_ptr() & 15) != 0
    ):
        return None
    b, l, d = x.shape
    if (d & 7) != 0:
        return None
    g = gate.reshape(-1, d)
    if g.shape != (b, d):
        return None
    if not g.is_contiguous() or (g.data_ptr() & 15) != 0:
        g = g.contiguous()
    if (g.data_ptr() & 15) != 0:
        return None

    out = delta if inplace_delta else torch.empty_like(x)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    with torch.cuda.device(x.device):
        rc = _LIB.rdna2_gated_residual_add_fp16(
            x.data_ptr(), g.data_ptr(), delta.data_ptr(), out.data_ptr(),
            b, l, d, stream,
        )
    return out if rc == 0 else None


def try_rdna2_swiglu_fp16(
    gate: torch.Tensor, up: torch.Tensor, inplace_gate: bool = False
) -> Optional[torch.Tensor]:
    """Fused silu(gate) * up in FP16 (optionally overwriting gate in-place)."""
    if (
        not RDNA2_FLASH_ATTN_AVAILABLE
        or gate.device.type != "cuda"
        or gate.dtype != torch.float16
        or up.device != gate.device
        or up.dtype != torch.float16
        or gate.shape != up.shape
        or not gate.is_contiguous()
        or not up.is_contiguous()
        or (gate.data_ptr() & 15) != 0
        or (up.data_ptr() & 15) != 0
    ):
        return None
    numel = gate.numel()
    if numel <= 0 or (numel & 7) != 0:
        return None
    out = gate if inplace_gate else torch.empty_like(gate)
    stream = torch.cuda.current_stream(gate.device).cuda_stream
    with torch.cuda.device(gate.device):
        rc = _LIB.rdna2_swiglu_fp16(gate.data_ptr(), up.data_ptr(), out.data_ptr(), numel, stream)
    return out if rc == 0 else None


def try_rdna2_mul_sigmoid_fp16(
    a: torch.Tensor, gate: torch.Tensor, inplace_a: bool = False
) -> Optional[torch.Tensor]:
    """Fused a * sigmoid(gate) in FP16 (optionally overwriting a in-place)."""
    if (
        not RDNA2_FLASH_ATTN_AVAILABLE
        or a.device.type != "cuda"
        or a.dtype != torch.float16
        or gate.device != a.device
        or gate.dtype != torch.float16
        or a.shape != gate.shape
        or not a.is_contiguous()
        or not gate.is_contiguous()
        or (a.data_ptr() & 15) != 0
        or (gate.data_ptr() & 15) != 0
    ):
        return None
    numel = a.numel()
    if numel <= 0 or (numel & 7) != 0:
        return None
    out = a if inplace_a else torch.empty_like(a)
    stream = torch.cuda.current_stream(a.device).cuda_stream
    with torch.cuda.device(a.device):
        rc = _LIB.rdna2_mul_sigmoid_fp16(a.data_ptr(), gate.data_ptr(), out.data_ptr(), numel, stream)
    return out if rc == 0 else None


def try_rdna2_layernorm_adaln(
    x: torch.Tensor,
    mod_scale: torch.Tensor,
    mod_shift: torch.Tensor,
    eps: float = 1e-6,
) -> Optional[torch.Tensor]:
    """Fused LayerNorm(no-affine)(x) * (1 + mod_scale) + mod_shift in 1 pass (FP16 & BF16).

    Supports x of shape [B, L, D] or [B, T, H, W, D] with mod_scale/mod_shift of shape
    [B, ..., D] or [B, T, ..., D].
    """
    if (
        not RDNA2_FLASH_ATTN_AVAILABLE
        or x.device.type != "cuda"
        or x.dtype not in (torch.float16, torch.bfloat16)
        or not x.is_contiguous()
        or (x.data_ptr() & 15) != 0
    ):
        return None
    d = x.shape[-1]
    if d <= 0 or (d & 7) != 0 or d > 8192:
        return None
    if mod_scale.device != x.device or mod_shift.device != x.device:
        return None
    if mod_scale.dtype != x.dtype or mod_shift.dtype != x.dtype:
        return None
    ms = mod_scale.reshape(-1, d)
    msh = mod_shift.reshape(-1, d)
    bt = ms.shape[0]
    if msh.shape != (bt, d) or bt <= 0:
        return None
    total_rows = x.numel() // d
    if (total_rows % bt) != 0:
        return None
    l = total_rows // bt
    if l <= 0:
        return None
    if not ms.is_contiguous() or (ms.data_ptr() & 15) != 0:
        ms = ms.contiguous()
    if not msh.is_contiguous() or (msh.data_ptr() & 15) != 0:
        msh = msh.contiguous()
    if (ms.data_ptr() & 15) != 0 or (msh.data_ptr() & 15) != 0:
        return None

    out = torch.empty_like(x)
    is_bf16 = 1 if x.dtype == torch.bfloat16 else 0
    stream = torch.cuda.current_stream(x.device).cuda_stream
    with torch.cuda.device(x.device):
        rc = _LIB.rdna2_layernorm_adaln(
            x.data_ptr(), ms.data_ptr(), msh.data_ptr(), out.data_ptr(),
            bt, l, d, float(eps), is_bf16, stream,
        )
    return out if rc == 0 else None


def try_rdna2_gated_residual_add(
    x: torch.Tensor,
    gate: torch.Tensor,
    delta: torch.Tensor,
    inplace_delta: bool = False,
) -> Optional[torch.Tensor]:
    """Fused x + gate * delta for FP16 or BF16 ([B, L, D] or [B, T, H, W, D])."""
    if (
        not RDNA2_FLASH_ATTN_AVAILABLE
        or x.device.type != "cuda"
        or x.dtype not in (torch.float16, torch.bfloat16)
        or delta.device != x.device
        or delta.dtype != x.dtype
        or gate.device != x.device
        or gate.dtype != x.dtype
        or delta.shape != x.shape
        or not x.is_contiguous()
        or not delta.is_contiguous()
        or (x.data_ptr() & 15) != 0
        or (delta.data_ptr() & 15) != 0
    ):
        return None
    d = x.shape[-1]
    if d <= 0 or (d & 7) != 0:
        return None
    g = gate.reshape(-1, d)
    bt = g.shape[0]
    total_rows = x.numel() // d
    if bt <= 0 or (total_rows % bt) != 0:
        return None
    l = total_rows // bt
    if not g.is_contiguous() or (g.data_ptr() & 15) != 0:
        g = g.contiguous()
    if (g.data_ptr() & 15) != 0:
        return None

    out = delta if inplace_delta else torch.empty_like(x)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    fn = _LIB.rdna2_gated_residual_add_bf16 if x.dtype == torch.bfloat16 else _LIB.rdna2_gated_residual_add_fp16
    with torch.cuda.device(x.device):
        rc = fn(x.data_ptr(), g.data_ptr(), delta.data_ptr(), out.data_ptr(), bt, l, d, stream)
    return out if rc == 0 else None
