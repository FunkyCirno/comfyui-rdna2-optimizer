// Pure HIP Wave32 FlashAttention-2 Forward + Fused RMSNorm(+1) for AMD RDNA 2 (gfx1030/gfx1032)
// Zero AOTriton dependency, zero PyTorch C++ ABI dependency (C API via ctypes).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

__forceinline__ __device__ float fdot2(f16x2_t a, f16x2_t b, float c) {
    return __builtin_amdgcn_fdot2(a, b, c, false);
}

__forceinline__ __device__ uint32_t pack_f16x2(float a, float b) {
    auto v = __builtin_amdgcn_cvt_pkrtz(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// 1-cycle RDNA2 DPP quad-perm xor-1 / xor-2 + ds_swizzle xor-4 (zero ds_bpermute!)
__forceinline__ __device__ float dpp_xor1(float v) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xB1, 0xF, 0xF, true));
}
__forceinline__ __device__ float dpp_xor2(float v) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4E, 0xF, 0xF, true));
}
__forceinline__ __device__ float swz_xor4(float v) {
    return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x101F));
}

__forceinline__ __device__ float load_bf16_as_f32(uint16_t raw) {
    uint32_t u = static_cast<uint32_t>(raw) << 16;
    return __uint_as_float(u);
}

__forceinline__ __device__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Convert 8 packed bf16 (uint4) -> 8 packed fp16 (uint4)
__forceinline__ __device__ uint4 bf16x8_to_fp16x8(uint4 in) {
    const uint16_t* b = reinterpret_cast<const uint16_t*>(&in);
    _Float16 h[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = static_cast<_Float16>(load_bf16_as_f32(b[i]));
    }
    return *reinterpret_cast<const uint4*>(h);
}

// Convert 8 packed fp16 (uint4) -> 8 packed bf16 (uint4)
__forceinline__ __device__ uint4 fp16x8_to_bf16x8(uint4 in) {
    const _Float16* h = reinterpret_cast<const _Float16*>(&in);
    uint16_t b[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        b[i] = f32_to_bf16_rn(static_cast<float>(h[i]));
    }
    return *reinterpret_cast<const uint4*>(b);
}

// ============================================================================
// FlashAttention-2 V2 Forward Kernel (Wave32, RDNA 2 / Navi 23 tuned)
//   - WARPS=4, TM_Q=8, BN=64 -> BM=128 (4 full blocks/WGP on 128 KB LDS/WGP!)
//   - XOR-swizzled Ks[r][(c4 ^ (r & 7)) << 2]: bank-conflict-free AND uniform Q broadcast across ln=0..7!
//   - Fast online softmax: 1-cycle DPP xor1/xor2 + ds_swizzle xor4, fmaf scale, skip alpha==1, v_cvt_pkrtz.
//   - Exact power-of-2 periodic renormalization (l_i > 64 -> l_i *= 2^-6, O *= 2^-6, m_i += 6.0f).
//   - Supports head_dim D in {64, 128}, FP16 & BF16, arbitrary strides, native GQA, direct output layout.
// ============================================================================
template <int D, int WARPS, int TM_Q, int BN, bool IS_BF16>
__global__ __launch_bounds__(WARPS * 32, 2) void flash_attn_rdna2_fwd_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t* __restrict__ O,
    int B, int H_q, int H_kv, int S_q, int S_kv,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    float sm_scale_log2e) {

    constexpr int THREADS = WARPS * 32;
    constexpr int BM = WARPS * 4 * TM_Q;
    constexpr int D2 = D / 2;
    constexpr int TN_S = BN / 8;
    constexpr int TN_S2 = TN_S / 2;
    constexpr int TD2 = D2 / 8;
    constexpr int CHUNKS_PER_ROW = D / 8;

    __shared__ __align__(16) f16x2_t Ks[BN][D2];
    __shared__ __align__(16) f16x2_t Vs[BN][D2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane >> 3; // 0..3
    const int ln = lane & 7;  // 0..7

    const int q_block = blockIdx.x;
    const int bh_q = blockIdx.y;
    const int b = bh_q / H_q;
    const int h_q = bh_q % H_q;
    const int h_kv = h_q / (H_q / H_kv);

    const int q0 = q_block * BM;
    if (q0 >= S_q) return;

    const uint16_t* Q_head = Q + b * q_sb + h_q * q_sh;
    const uint16_t* K_head = K + b * k_sb + h_kv * k_sh;
    const uint16_t* V_head = V + b * v_sb + h_kv * v_sh;
    uint16_t* O_head       = O + b * o_sb + h_q * o_sh;

    const int gr_base = q0 + (warp * 4 + lm) * TM_Q;

    const uint16_t* q_ptrs[TM_Q];
    bool q_valid[TM_Q];
    #pragma unroll
    for (int i = 0; i < TM_Q; ++i) {
        const int gr = gr_base + i;
        q_valid[i] = (gr < S_q);
        q_ptrs[i] = Q_head + static_cast<int64_t>(gr < S_q ? gr : 0) * q_ss;
    }

    float m_i[TM_Q], l_i[TM_Q];
    f16x2_t O_f16[TM_Q][TD2];
    #pragma unroll
    for (int i = 0; i < TM_Q; ++i) {
        m_i[i] = -1e30f;
        l_i[i] = 0.0f;
        #pragma unroll
        for (int d = 0; d < TD2; ++d) O_f16[i][d] = {(_Float16)0.0f, (_Float16)0.0f};
    }

    for (int kv0 = 0; kv0 < S_kv; kv0 += BN) {
        #pragma unroll 1
        for (int c = tid; c < BN * CHUNKS_PER_ROW; c += THREADS) {
            const int r = c / CHUNKS_PER_ROW;
            const int c4 = c % CHUNKS_PER_ROW;
            const int d8 = c4 << 3;
            const int gr = kv0 + r;
            const bool valid = (gr < S_kv);
            uint4 vk = valid
                ? *reinterpret_cast<const uint4*>(K_head + static_cast<int64_t>(gr) * k_ss + d8)
                : make_uint4(0, 0, 0, 0);
            uint4 vv = valid
                ? *reinterpret_cast<const uint4*>(V_head + static_cast<int64_t>(gr) * v_ss + d8)
                : make_uint4(0, 0, 0, 0);
            if constexpr (IS_BF16) {
                vk = bf16x8_to_fp16x8(vk);
                vv = bf16x8_to_fp16x8(vv);
            }
            const int k_swz = (c4 ^ (r & 7)) << 2;
            *reinterpret_cast<uint4*>(&Ks[r][k_swz]) = vk;
            *reinterpret_cast<uint4*>(&Vs[r][c4 << 2]) = vv;
        }
        __syncthreads();

        // Step 1: S[TM_Q][TN_S] = Q @ K^T via v_dot2_f32_f16 (uniform Q broadcast + bank-free XOR Ks!)
        float S[TM_Q][TN_S];
        #pragma unroll
        for (int i = 0; i < TM_Q; ++i)
            #pragma unroll
            for (int j = 0; j < TN_S; ++j) S[i][j] = 0.0f;

        #pragma unroll 1
        for (int c4 = 0; c4 < CHUNKS_PER_ROW; ++c4) {
            const int d8 = c4 << 3;
            const int k_col = (c4 ^ ln) << 2;
            f16x2_t qv[TM_Q][4];
            #pragma unroll
            for (int i = 0; i < TM_Q; ++i) {
                uint4 tmp = q_valid[i]
                    ? *reinterpret_cast<const uint4*>(q_ptrs[i] + d8)
                    : make_uint4(0, 0, 0, 0);
                if constexpr (IS_BF16) {
                    tmp = bf16x8_to_fp16x8(tmp);
                }
                const f16x2_t* p = reinterpret_cast<const f16x2_t*>(&tmp);
                qv[i][0] = p[0]; qv[i][1] = p[1]; qv[i][2] = p[2]; qv[i][3] = p[3];
            }
            #pragma unroll
            for (int j = 0; j < TN_S; j += 2) {
                const uint4 t0 = *reinterpret_cast<const uint4*>(&Ks[(j + 0) * 8 + ln][k_col]);
                const uint4 t1 = *reinterpret_cast<const uint4*>(&Ks[(j + 1) * 8 + ln][k_col]);
                const f16x2_t* k0 = reinterpret_cast<const f16x2_t*>(&t0);
                const f16x2_t* k1 = reinterpret_cast<const f16x2_t*>(&t1);
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    #pragma unroll
                    for (int i = 0; i < TM_Q; ++i) {
                        S[i][j + 0] = fdot2(qv[i][kk], k0[kk], S[i][j + 0]);
                        S[i][j + 1] = fdot2(qv[i][kk], k1[kk], S[i][j + 1]);
                    }
                }
            }
        }

        if (kv0 + BN > S_kv) {
            #pragma unroll
            for (int j = 0; j < TN_S; ++j)
                if (kv0 + j * 8 + ln >= S_kv)
                    #pragma unroll
                    for (int i = 0; i < TM_Q; ++i) S[i][j] = -1e30f;
        }

        // Step 2: Fast Online Softmax (DPP + ds_swizzle + fmaf + skip alpha==1 + v_cvt_pkrtz)
        uint32_t p_pack[TM_Q][TN_S2];
        #pragma unroll
        for (int i = 0; i < TM_Q; ++i) {
            float local_max = S[i][0];
            #pragma unroll
            for (int j = 1; j < TN_S; ++j) local_max = fmaxf(local_max, S[i][j]);
            local_max = fmaxf(local_max, swz_xor4(local_max));
            local_max = fmaxf(local_max, dpp_xor2(local_max));
            local_max = fmaxf(local_max, dpp_xor1(local_max));
            const float new_max = fmaxf(m_i[i], local_max * sm_scale_log2e);
            const float neg_max = -new_max;

            if (new_max > m_i[i]) {
                const float alpha = exp2f(m_i[i] - new_max);
                m_i[i] = new_max;
                l_i[i] *= alpha;
                const f16x2_t a2 = {static_cast<_Float16>(alpha), static_cast<_Float16>(alpha)};
                #pragma unroll
                for (int d = 0; d < TD2; ++d) O_f16[i][d] *= a2;
            }

            float row_sum = 0.0f;
            #pragma unroll
            for (int jp = 0; jp < TN_S2; ++jp) {
                const float p0 = exp2f(fmaf(S[i][jp * 2 + 0], sm_scale_log2e, neg_max));
                const float p1 = exp2f(fmaf(S[i][jp * 2 + 1], sm_scale_log2e, neg_max));
                row_sum += p0 + p1;
                p_pack[i][jp] = pack_f16x2(p0, p1);
            }
            row_sum += swz_xor4(row_sum);
            row_sum += dpp_xor2(row_sum);
            row_sum += dpp_xor1(row_sum);
            l_i[i] += row_sum;
        }

        // Step 3: PV via v_pk_fma_f16 + __shfl P broadcast
        #pragma unroll 1
        for (int jp = 0; jp < TN_S2; ++jp) {
            const int j0 = jp * 2;
            const int j1 = j0 + 1;
            #pragma unroll 1
            for (int src_ln = 0; src_ln < 8; ++src_ln) {
                const int k0 = j0 * 8 + src_ln;
                const int k1 = j1 * 8 + src_ln;
                const int src_lane = (lm << 3) | src_ln;

                f16x2_t p0[TM_Q], p1[TM_Q];
                #pragma unroll
                for (int i = 0; i < TM_Q; ++i) {
                    const uint32_t raw = __shfl(p_pack[i][jp], src_lane, 32);
                    const f16x2_t pp = *reinterpret_cast<const f16x2_t*>(&raw);
                    p0[i] = {pp[0], pp[0]};
                    p1[i] = {pp[1], pp[1]};
                }

                #pragma unroll
                for (int u = 0; u < TD2 / 4; ++u) {
                    const uint4 v0 = *reinterpret_cast<const uint4*>(&Vs[k0][u * 32 + ln * 4]);
                    const f16x2_t* vp0 = reinterpret_cast<const f16x2_t*>(&v0);
                    #pragma unroll
                    for (int i = 0; i < TM_Q; ++i) {
                        O_f16[i][u*4+0] = p0[i] * vp0[0] + O_f16[i][u*4+0];
                        O_f16[i][u*4+1] = p0[i] * vp0[1] + O_f16[i][u*4+1];
                        O_f16[i][u*4+2] = p0[i] * vp0[2] + O_f16[i][u*4+2];
                        O_f16[i][u*4+3] = p0[i] * vp0[3] + O_f16[i][u*4+3];
                    }
                }
                #pragma unroll
                for (int u = 0; u < TD2 / 4; ++u) {
                    const uint4 v1 = *reinterpret_cast<const uint4*>(&Vs[k1][u * 32 + ln * 4]);
                    const f16x2_t* vp1 = reinterpret_cast<const f16x2_t*>(&v1);
                    #pragma unroll
                    for (int i = 0; i < TM_Q; ++i) {
                        O_f16[i][u*4+0] = p1[i] * vp1[0] + O_f16[i][u*4+0];
                        O_f16[i][u*4+1] = p1[i] * vp1[1] + O_f16[i][u*4+1];
                        O_f16[i][u*4+2] = p1[i] * vp1[2] + O_f16[i][u*4+2];
                        O_f16[i][u*4+3] = p1[i] * vp1[3] + O_f16[i][u*4+3];
                    }
                }
            }
        }

        // Overflow-proof periodic renormalization (exact power-of-2 shift: keeps l_i <= 128,
        // zero mantissa rounding error, and updates m_i += 6.0f so future tiles stay exact!)
        #pragma unroll
        for (int i = 0; i < TM_Q; ++i) {
            if (l_i[i] > 64.0f) {
                l_i[i] *= 0.015625f;  // 2^-6
                m_i[i] += 6.0f;       // exact log2(64)
                const f16x2_t inv2 = {static_cast<_Float16>(0.015625f), static_cast<_Float16>(0.015625f)};
                #pragma unroll
                for (int d = 0; d < TD2; ++d) O_f16[i][d] *= inv2;
            }
        }

        __syncthreads();
    }

    // Final writeback directly to strided O_head!
    #pragma unroll
    for (int i = 0; i < TM_Q; ++i) {
        const int gr = gr_base + i;
        if (gr >= S_q) continue;
        const float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;
        uint16_t* orow = O_head + static_cast<int64_t>(gr) * o_ss;
        #pragma unroll
        for (int u = 0; u < TD2 / 4; ++u) {
            f16x2_t out4[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                out4[t] = {
                    static_cast<_Float16>(static_cast<float>(O_f16[i][u*4+t][0]) * inv_l),
                    static_cast<_Float16>(static_cast<float>(O_f16[i][u*4+t][1]) * inv_l)
                };
            }
            uint4 packed = *reinterpret_cast<const uint4*>(out4);
            if constexpr (IS_BF16) {
                packed = fp16x8_to_bf16x8(packed);
            }
            *reinterpret_cast<uint4*>(orow + ((u * 32 + ln * 4) << 1)) = packed;
        }
    }
}

// ============================================================================
// Fused RMSNorm(+1) in FP16 with full FP32 accumulation (for Krea2/Kroma!)
//   out[r, d] = fp16( (fp32(x[r, d]) * rsqrt(mean(x^2) + eps)) * (1.0f + scale[d]) )
//   scale_code: 0=fp32, 1=fp16, 2=bf16
// ============================================================================
__forceinline__ __device__ float load_scale_val(const void* scale, int code, int d) {
    if (code == 0) return static_cast<const float*>(scale)[d];
    if (code == 1) return __half2float(static_cast<const __half*>(scale)[d]);
    return load_bf16_as_f32(static_cast<const uint16_t*>(scale)[d]);
}

// Fast 1-wave-per-row kernel for QKNorm (D=128, 385k rows!): 0 LDS, 0 __syncthreads!
__global__ __launch_bounds__(256) void rmsnorm_plus1_d128_fp16_kernel(
    const __half* __restrict__ x,
    const void* __restrict__ scale,
    __half* __restrict__ out,
    int64_t rows, int scale_code, float eps) {

    const int64_t row = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;

    const __half* xrow = x + row * 128;
    __half* orow = out + row * 128;

    uint2 v = *reinterpret_cast<const uint2*>(xrow + d0);
    const __half* h = reinterpret_cast<const __half*>(&v);
    float f0 = __half2float(h[0]), f1 = __half2float(h[1]);
    float f2 = __half2float(h[2]), f3 = __half2float(h[3]);
    float sum_sq = f0*f0 + f1*f1 + f2*f2 + f3*f3;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor(sum_sq, off, 32);
    }
    const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    __half oh[4];
    oh[0] = __float2half(f0 * inv_rms * (1.0f + load_scale_val(scale, scale_code, d0 + 0)));
    oh[1] = __float2half(f1 * inv_rms * (1.0f + load_scale_val(scale, scale_code, d0 + 1)));
    oh[2] = __float2half(f2 * inv_rms * (1.0f + load_scale_val(scale, scale_code, d0 + 2)));
    oh[3] = __float2half(f3 * inv_rms * (1.0f + load_scale_val(scale, scale_code, d0 + 3)));
    *reinterpret_cast<uint2*>(orow + d0) = *reinterpret_cast<const uint2*>(oh);
}

// Fast 1-pass register-cached kernel for D=6144 / D=2560 (any D % 8 == 0, D <= 8192):
// Reads x ONCE into registers (3 uint4 = 12 VGPRs for D=6144), writes out ONCE!
template <int MAX_VEC>
__global__ __launch_bounds__(256) void rmsnorm_plus1_1pass_fp16_kernel(
    const __half* __restrict__ x,
    const void* __restrict__ scale,
    __half* __restrict__ out,
    int64_t rows, int D, int scale_code, float eps) {

    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nvec = D >> 3; // number of uint4 (8 halfs) chunks

    const __half* xrow = x + row * static_cast<int64_t>(D);
    __half* orow = out + row * static_cast<int64_t>(D);

    uint4 buf[MAX_VEC];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_VEC; ++k) {
        const int idx = tid + k * 256;
        if (idx < nvec) {
            buf[k] = *reinterpret_cast<const uint4*>(xrow + idx * 8);
            const __half* h = reinterpret_cast<const __half*>(&buf[k]);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float f = __half2float(h[u]);
                sum_sq += f * f;
            }
        }
    }

    // Wave reduce + 8-wave LDS reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor(sum_sq, off, 32);
    __shared__ float wsum[8];
    if (lane == 0) wsum[warp] = sum_sq;
    __syncthreads();

    float total = (lane < 8) ? wsum[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) total += __shfl_xor(total, off, 32);
    total = __shfl(total, 0, 32);
    const float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);

    #pragma unroll
    for (int k = 0; k < MAX_VEC; ++k) {
        const int idx = tid + k * 256;
        if (idx < nvec) {
            const int d0 = idx * 8;
            const __half* h = reinterpret_cast<const __half*>(&buf[k]);
            __half oh[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float f = __half2float(h[u]) * inv_rms * (1.0f + load_scale_val(scale, scale_code, d0 + u));
                oh[u] = __float2half(f);
            }
            *reinterpret_cast<uint4*>(orow + d0) = *reinterpret_cast<const uint4*>(oh);
        }
    }
}

// ============================================================================
// Fused Krea2 Kernels: RMSNorm(+1)+AdaLN, QKNorm(+1)+RoPE, GatedResidualAdd,
// SwiGLU (silu(gate)*up), and Out*Sigmoid(gate).
// ============================================================================

template <int MAX_VEC>
__global__ __launch_bounds__(256) void rmsnorm_adaln_1pass_fp16_kernel(
    const __half* __restrict__ x,
    const void* __restrict__ norm_scale,
    const __half* __restrict__ mod_scale,
    const __half* __restrict__ mod_shift,
    __half* __restrict__ out,
    int B, int L, int D, int scale_code, float eps) {

    const int64_t row = blockIdx.x;
    const int64_t total_rows = static_cast<int64_t>(B) * L;
    if (row >= total_rows) return;
    const int b = static_cast<int>(row / L);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nvec = D >> 3;

    const __half* xrow = x + row * static_cast<int64_t>(D);
    __half* orow = out + row * static_cast<int64_t>(D);
    const __half* ms_row = mod_scale + static_cast<int64_t>(b) * D;
    const __half* msh_row = mod_shift + static_cast<int64_t>(b) * D;

    uint4 buf[MAX_VEC];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_VEC; ++k) {
        const int idx = tid + k * 256;
        if (idx < nvec) {
            buf[k] = *reinterpret_cast<const uint4*>(xrow + idx * 8);
            const __half* h = reinterpret_cast<const __half*>(&buf[k]);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float f = __half2float(h[u]);
                sum_sq += f * f;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor(sum_sq, off, 32);
    __shared__ float wsum[8];
    if (lane == 0) wsum[warp] = sum_sq;
    __syncthreads();

    float total = (lane < 8) ? wsum[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) total += __shfl_xor(total, off, 32);
    total = __shfl(total, 0, 32);
    const float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);

    #pragma unroll
    for (int k = 0; k < MAX_VEC; ++k) {
        const int idx = tid + k * 256;
        if (idx < nvec) {
            const int d0 = idx * 8;
            const __half* h = reinterpret_cast<const __half*>(&buf[k]);
            const uint4 ms_v = *reinterpret_cast<const uint4*>(ms_row + d0);
            const uint4 msh_v = *reinterpret_cast<const uint4*>(msh_row + d0);
            const __half* ms = reinterpret_cast<const __half*>(&ms_v);
            const __half* msh = reinterpret_cast<const __half*>(&msh_v);
            __half oh[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float n = __half2float(h[u]) * inv_rms * (1.0f + load_scale_val(norm_scale, scale_code, d0 + u));
                float y = (1.0f + __half2float(ms[u])) * n + __half2float(msh[u]);
                oh[u] = __float2half(y);
            }
            *reinterpret_cast<uint4*>(orow + d0) = *reinterpret_cast<const uint4*>(oh);
        }
    }
}

// Fused QKNorm(+1) + 2x2 RoPE for contiguous [B, L, H, 128] FP16.
// If out_bhld == 0: writes [B, L, H, 128] (supports in-place out == x).
// If out_bhld == 1: writes [B, H, L, 128] contiguous (eliminates 4KB L1 set aliasing in FlashAttention-2!).
template <bool OUT_BHLD>
__global__ __launch_bounds__(256) void qknorm_rope_d128_fp16_kernel(
    const __half* __restrict__ x,
    const void* __restrict__ scale,
    const float* __restrict__ freqs,
    __half* __restrict__ out,
    int B, int L, int H, int scale_code,
    int64_t f_sb, int64_t f_sl, float eps) {

    const int64_t row = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int64_t lh = static_cast<int64_t>(L) * H;
    if (row >= static_cast<int64_t>(B) * lh) return;

    const int b = static_cast<int>(row / lh);
    const int rem = static_cast<int>(row - static_cast<int64_t>(b) * lh);
    const int l = rem / H;
    const int h_idx = rem - l * H;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;

    const __half* xrow = x + row * 128;
    const int64_t out_row = OUT_BHLD
        ? ((static_cast<int64_t>(b) * H + h_idx) * L + l)
        : row;
    __half* orow = out + out_row * 128;

    const uint2 v = *reinterpret_cast<const uint2*>(xrow + d0);
    const __half* h = reinterpret_cast<const __half*>(&v);
    const float f0 = __half2float(h[0]), f1 = __half2float(h[1]);
    const float f2 = __half2float(h[2]), f3 = __half2float(h[3]);
    float sum_sq = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor(sum_sq, off, 32);
    }
    const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    const float y0 = f0 * inv_rms * (1.0f + load_scale_val(scale, scale_code, d0 + 0));
    const float y1 = f1 * inv_rms * (1.0f + load_scale_val(scale, scale_code, d0 + 1));
    const float y2 = f2 * inv_rms * (1.0f + load_scale_val(scale, scale_code, d0 + 2));
    const float y3 = f3 * inv_rms * (1.0f + load_scale_val(scale, scale_code, d0 + 3));

    const float* fp = freqs + static_cast<int64_t>(b) * f_sb + static_cast<int64_t>(l) * f_sl + lane * 8;
    const float4 m0 = *reinterpret_cast<const float4*>(fp);
    const float4 m1 = *reinterpret_cast<const float4*>(fp + 4);

    __half oh[4];
    oh[0] = __float2half(m0.x * y0 + m0.y * y1);
    oh[1] = __float2half(m0.z * y0 + m0.w * y1);
    oh[2] = __float2half(m1.x * y2 + m1.y * y3);
    oh[3] = __float2half(m1.z * y2 + m1.w * y3);
    *reinterpret_cast<uint2*>(orow + d0) = *reinterpret_cast<const uint2*>(oh);
}

// Fused gated residual add: out[b,l,d] = x[b,l,d] + gate[b,d] * delta[b,l,d] (supports out == delta).
__global__ __launch_bounds__(256) void gated_residual_add_fp16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gate,
    const __half* __restrict__ delta,
    __half* __restrict__ out,
    int B, int L, int D) {

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int dvec = D >> 3;
    const int64_t lvec = static_cast<int64_t>(L) * dvec;
    const int64_t total_vec = static_cast<int64_t>(B) * lvec;
    if (idx >= total_vec) return;

    const int b = static_cast<int>(idx / lvec);
    const int d0 = static_cast<int>(idx % dvec) * 8;

    const uint4 xv = *reinterpret_cast<const uint4*>(x + idx * 8);
    const uint4 dv = *reinterpret_cast<const uint4*>(delta + idx * 8);
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + static_cast<int64_t>(b) * D + d0);

    const __half* xh = reinterpret_cast<const __half*>(&xv);
    const __half* dh = reinterpret_cast<const __half*>(&dv);
    const __half* gh = reinterpret_cast<const __half*>(&gv);
    __half oh[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        oh[u] = __float2half(__half2float(xh[u]) + __half2float(gh[u]) * __half2float(dh[u]));
    }
    *reinterpret_cast<uint4*>(out + idx * 8) = *reinterpret_cast<const uint4*>(oh);
}

// Fused SwiGLU: out[i] = silu(gate[i]) * up[i] (supports out == gate).
__global__ __launch_bounds__(256) void swiglu_fp16_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ out,
    int64_t nvec) {

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= nvec) return;

    const uint4 gv = *reinterpret_cast<const uint4*>(gate + idx * 8);
    const uint4 uv = *reinterpret_cast<const uint4*>(up + idx * 8);
    const __half* gh = reinterpret_cast<const __half*>(&gv);
    const __half* uh = reinterpret_cast<const __half*>(&uv);
    __half oh[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const float g = __half2float(gh[u]);
        const float s = g * (1.0f / (1.0f + __expf(-g)));
        oh[u] = __float2half(s * __half2float(uh[u]));
    }
    *reinterpret_cast<uint4*>(out + idx * 8) = *reinterpret_cast<const uint4*>(oh);
}

// Fused out * sigmoid(gate) (supports out == a).
__global__ __launch_bounds__(256) void mul_sigmoid_fp16_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ gate,
    __half* __restrict__ out,
    int64_t nvec) {

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= nvec) return;

    const uint4 av = *reinterpret_cast<const uint4*>(a + idx * 8);
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + idx * 8);
    const __half* ah = reinterpret_cast<const __half*>(&av);
    const __half* gh = reinterpret_cast<const __half*>(&gv);
    __half oh[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const float g = __half2float(gh[u]);
        oh[u] = __float2half(__half2float(ah[u]) * (1.0f / (1.0f + __expf(-g))));
    }
    *reinterpret_cast<uint4*>(out + idx * 8) = *reinterpret_cast<const uint4*>(oh);
}

// ============================================================================
// Anima / Cosmos Predict2 Fused Kernels (FP16 & BF16)
//   1. layernorm_adaln_1pass_kernel: LayerNorm(no-affine) * (1 + scale) + shift in 1 pass
//   2. gated_residual_add_bf16_kernel: x + gate * delta (in-place out == delta)
// ============================================================================
template <int MAX_VEC, bool IS_BF16>
__global__ __launch_bounds__(256) void layernorm_adaln_1pass_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ mod_scale,
    const uint16_t* __restrict__ mod_shift,
    uint16_t* __restrict__ out,
    int BT, int L, int D, float eps) {

    const int64_t row = blockIdx.x;
    const int64_t total_rows = static_cast<int64_t>(BT) * L;
    if (row >= total_rows) return;
    const int bt = static_cast<int>(row / L);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nvec = D >> 3;

    const uint16_t* xrow = x + row * static_cast<int64_t>(D);
    uint16_t* orow = out + row * static_cast<int64_t>(D);
    const uint16_t* ms_row = mod_scale + static_cast<int64_t>(bt) * D;
    const uint16_t* msh_row = mod_shift + static_cast<int64_t>(bt) * D;

    uint4 buf[MAX_VEC];
    float sum = 0.0f;
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_VEC; ++k) {
        const int idx = tid + k * 256;
        if (idx < nvec) {
            buf[k] = *reinterpret_cast<const uint4*>(xrow + idx * 8);
            const uint16_t* raw = reinterpret_cast<const uint16_t*>(&buf[k]);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float f = IS_BF16 ? load_bf16_as_f32(raw[u]) : __half2float(*reinterpret_cast<const __half*>(&raw[u]));
                sum += f;
                sum_sq += f * f;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor(sum, off, 32);
        sum_sq += __shfl_xor(sum_sq, off, 32);
    }
    __shared__ float wsum[8];
    __shared__ float wsq[8];
    if (lane == 0) {
        wsum[warp] = sum;
        wsq[warp] = sum_sq;
    }
    __syncthreads();

    float t_sum = (lane < 8) ? wsum[lane] : 0.0f;
    float t_sq = (lane < 8) ? wsq[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        t_sum += __shfl_xor(t_sum, off, 32);
        t_sq += __shfl_xor(t_sq, off, 32);
    }
    t_sum = __shfl(t_sum, 0, 32);
    t_sq = __shfl(t_sq, 0, 32);

    const float inv_d = 1.0f / static_cast<float>(D);
    const float mean = t_sum * inv_d;
    const float var = fmaxf(0.0f, t_sq * inv_d - mean * mean);
    const float inv_std = rsqrtf(var + eps);

    #pragma unroll
    for (int k = 0; k < MAX_VEC; ++k) {
        const int idx = tid + k * 256;
        if (idx < nvec) {
            const int d0 = idx * 8;
            const uint16_t* raw = reinterpret_cast<const uint16_t*>(&buf[k]);
            const uint4 ms_v = *reinterpret_cast<const uint4*>(ms_row + d0);
            const uint4 msh_v = *reinterpret_cast<const uint4*>(msh_row + d0);
            const uint16_t* ms = reinterpret_cast<const uint16_t*>(&ms_v);
            const uint16_t* msh = reinterpret_cast<const uint16_t*>(&msh_v);
            uint16_t out_raw[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float xf = IS_BF16 ? load_bf16_as_f32(raw[u]) : __half2float(*reinterpret_cast<const __half*>(&raw[u]));
                float sf = IS_BF16 ? load_bf16_as_f32(ms[u]) : __half2float(*reinterpret_cast<const __half*>(&ms[u]));
                float shf = IS_BF16 ? load_bf16_as_f32(msh[u]) : __half2float(*reinterpret_cast<const __half*>(&msh[u]));
                float y = ((xf - mean) * inv_std) * (1.0f + sf) + shf;
                if (IS_BF16) {
                    out_raw[u] = f32_to_bf16_rn(y);
                } else {
                    __half yh = __float2half(y);
                    out_raw[u] = *reinterpret_cast<const uint16_t*>(&yh);
                }
            }
            *reinterpret_cast<uint4*>(orow + d0) = *reinterpret_cast<const uint4*>(out_raw);
        }
    }
}

__global__ __launch_bounds__(256) void gated_residual_add_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ delta,
    uint16_t* __restrict__ out,
    int BT, int L, int D) {

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int dvec = D >> 3;
    const int64_t lvec = static_cast<int64_t>(L) * dvec;
    const int64_t total_vec = static_cast<int64_t>(BT) * lvec;
    if (idx >= total_vec) return;

    const int bt = static_cast<int>(idx / lvec);
    const int d0 = static_cast<int>(idx % dvec) * 8;

    const uint4 xv = *reinterpret_cast<const uint4*>(x + idx * 8);
    const uint4 dv = *reinterpret_cast<const uint4*>(delta + idx * 8);
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + static_cast<int64_t>(bt) * D + d0);

    const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv);
    const uint16_t* dh = reinterpret_cast<const uint16_t*>(&dv);
    const uint16_t* gh = reinterpret_cast<const uint16_t*>(&gv);
    uint16_t oh[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        float y = load_bf16_as_f32(xh[u]) + load_bf16_as_f32(gh[u]) * load_bf16_as_f32(dh[u]);
        oh[u] = f32_to_bf16_rn(y);
    }
    *reinterpret_cast<uint4*>(out + idx * 8) = *reinterpret_cast<const uint4*>(oh);
}

extern "C" {

int rdna2_flash_attn_fwd(
    const void* q, const void* k, const void* v, void* o,
    int B, int H_q, int H_kv, int S_q, int S_kv, int D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    float sm_scale, int is_bf16, void* stream_ptr) {

    if (S_q <= 0 || S_kv <= 0 || B <= 0 || H_q <= 0 || H_kv <= 0 || (H_q % H_kv != 0)) {
        return -1;
    }
    if (D != 64 && D != 128) return -2;

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const float sm_scale_log2e = sm_scale * 1.4426950408889634f;
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(q);
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(k);
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(v);
    uint16_t* op       = reinterpret_cast<uint16_t*>(o);

    constexpr int BM = 128; // WARPS=4, TM_Q=8 -> BM=128, BN=64
    dim3 grid((S_q + BM - 1) / BM, B * H_q);
    dim3 block(128);

    if (D == 128) {
        if (!is_bf16) {
            flash_attn_rdna2_fwd_kernel<128, 4, 8, 64, false><<<grid, block, 0, stream>>>(
                qp, kp, vp, op, B, H_q, H_kv, S_q, S_kv,
                q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss, sm_scale_log2e);
        } else {
            flash_attn_rdna2_fwd_kernel<128, 4, 8, 64, true><<<grid, block, 0, stream>>>(
                qp, kp, vp, op, B, H_q, H_kv, S_q, S_kv,
                q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss, sm_scale_log2e);
        }
    } else {
        if (!is_bf16) {
            flash_attn_rdna2_fwd_kernel<64, 4, 8, 64, false><<<grid, block, 0, stream>>>(
                qp, kp, vp, op, B, H_q, H_kv, S_q, S_kv,
                q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss, sm_scale_log2e);
        } else {
            flash_attn_rdna2_fwd_kernel<64, 4, 8, 64, true><<<grid, block, 0, stream>>>(
                qp, kp, vp, op, B, H_q, H_kv, S_q, S_kv,
                q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss, sm_scale_log2e);
        }
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

int rdna2_rmsnorm_plus1_fp16(
    const void* x, const void* scale, void* out,
    int64_t rows, int D, int scale_code, float eps, void* stream_ptr) {

    if (rows <= 0 || D <= 0 || (D & 7) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const __half* xp = reinterpret_cast<const __half*>(x);
    __half* op = reinterpret_cast<__half*>(out);

    if (D == 128) {
        // 8 waves per block -> 8 rows per block
        dim3 grid((rows + 7) / 8);
        rmsnorm_plus1_d128_fp16_kernel<<<grid, 256, 0, stream>>>(xp, scale, op, rows, scale_code, eps);
    } else if (D <= 2048) {
        rmsnorm_plus1_1pass_fp16_kernel<1><<<dim3(rows), 256, 0, stream>>>(xp, scale, op, rows, D, scale_code, eps);
    } else if (D <= 4096) {
        rmsnorm_plus1_1pass_fp16_kernel<2><<<dim3(rows), 256, 0, stream>>>(xp, scale, op, rows, D, scale_code, eps);
    } else if (D <= 6144) {
        rmsnorm_plus1_1pass_fp16_kernel<3><<<dim3(rows), 256, 0, stream>>>(xp, scale, op, rows, D, scale_code, eps);
    } else if (D <= 8192) {
        rmsnorm_plus1_1pass_fp16_kernel<4><<<dim3(rows), 256, 0, stream>>>(xp, scale, op, rows, D, scale_code, eps);
    } else {
        return -2;
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

int rdna2_rmsnorm_adaln_fp16(
    const void* x, const void* norm_scale, const void* mod_scale, const void* mod_shift, void* out,
    int B, int L, int D, int scale_code, float eps, void* stream_ptr) {

    if (B <= 0 || L <= 0 || D <= 0 || (D & 7) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const __half* xp = reinterpret_cast<const __half*>(x);
    const __half* msp = reinterpret_cast<const __half*>(mod_scale);
    const __half* mshp = reinterpret_cast<const __half*>(mod_shift);
    __half* op = reinterpret_cast<__half*>(out);
    const dim3 grid(static_cast<unsigned int>(static_cast<int64_t>(B) * L));

    if (D <= 2048) {
        rmsnorm_adaln_1pass_fp16_kernel<1><<<grid, 256, 0, stream>>>(xp, norm_scale, msp, mshp, op, B, L, D, scale_code, eps);
    } else if (D <= 4096) {
        rmsnorm_adaln_1pass_fp16_kernel<2><<<grid, 256, 0, stream>>>(xp, norm_scale, msp, mshp, op, B, L, D, scale_code, eps);
    } else if (D <= 6144) {
        rmsnorm_adaln_1pass_fp16_kernel<3><<<grid, 256, 0, stream>>>(xp, norm_scale, msp, mshp, op, B, L, D, scale_code, eps);
    } else if (D <= 8192) {
        rmsnorm_adaln_1pass_fp16_kernel<4><<<grid, 256, 0, stream>>>(xp, norm_scale, msp, mshp, op, B, L, D, scale_code, eps);
    } else {
        return -2;
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

int rdna2_qknorm_rope_d128_fp16(
    const void* x, const void* scale, const void* freqs, void* out,
    int B, int L, int H, int scale_code, int out_bhld,
    int64_t f_sb, int64_t f_sl, float eps, void* stream_ptr) {

    if (B <= 0 || L <= 0 || H <= 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int64_t rows = static_cast<int64_t>(B) * L * H;
    dim3 grid(static_cast<unsigned int>((rows + 7) / 8));
    if (out_bhld) {
        qknorm_rope_d128_fp16_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x), scale, reinterpret_cast<const float*>(freqs),
            reinterpret_cast<__half*>(out), B, L, H, scale_code, f_sb, f_sl, eps);
    } else {
        qknorm_rope_d128_fp16_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x), scale, reinterpret_cast<const float*>(freqs),
            reinterpret_cast<__half*>(out), B, L, H, scale_code, f_sb, f_sl, eps);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

int rdna2_gated_residual_add_fp16(
    const void* x, const void* gate, const void* delta, void* out,
    int B, int L, int D, void* stream_ptr) {

    if (B <= 0 || L <= 0 || D <= 0 || (D & 7) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int64_t nvec = (static_cast<int64_t>(B) * L * D) >> 3;
    dim3 grid(static_cast<unsigned int>((nvec + 255) / 256));
    gated_residual_add_fp16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(gate),
        reinterpret_cast<const __half*>(delta), reinterpret_cast<__half*>(out), B, L, D);
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

int rdna2_swiglu_fp16(
    const void* gate, const void* up, void* out, int64_t numel, void* stream_ptr) {

    if (numel <= 0 || (numel & 7) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int64_t nvec = numel >> 3;
    dim3 grid(static_cast<unsigned int>((nvec + 255) / 256));
    swiglu_fp16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(gate), reinterpret_cast<const __half*>(up),
        reinterpret_cast<__half*>(out), nvec);
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

int rdna2_mul_sigmoid_fp16(
    const void* a, const void* gate, void* out, int64_t numel, void* stream_ptr) {

    if (numel <= 0 || (numel & 7) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int64_t nvec = numel >> 3;
    dim3 grid(static_cast<unsigned int>((nvec + 255) / 256));
    mul_sigmoid_fp16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(a), reinterpret_cast<const __half*>(gate),
        reinterpret_cast<__half*>(out), nvec);
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

int rdna2_layernorm_adaln(
    const void* x, const void* mod_scale, const void* mod_shift, void* out,
    int BT, int L, int D, float eps, int is_bf16, void* stream_ptr) {

    if (BT <= 0 || L <= 0 || D <= 0 || (D & 7) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x);
    const uint16_t* msp = reinterpret_cast<const uint16_t*>(mod_scale);
    const uint16_t* mshp = reinterpret_cast<const uint16_t*>(mod_shift);
    uint16_t* op = reinterpret_cast<uint16_t*>(out);
    const dim3 grid(static_cast<unsigned int>(static_cast<int64_t>(BT) * L));

    if (is_bf16) {
        if (D <= 2048)      layernorm_adaln_1pass_kernel<1, true><<<grid, 256, 0, stream>>>(xp, msp, mshp, op, BT, L, D, eps);
        else if (D <= 4096) layernorm_adaln_1pass_kernel<2, true><<<grid, 256, 0, stream>>>(xp, msp, mshp, op, BT, L, D, eps);
        else if (D <= 6144) layernorm_adaln_1pass_kernel<3, true><<<grid, 256, 0, stream>>>(xp, msp, mshp, op, BT, L, D, eps);
        else if (D <= 8192) layernorm_adaln_1pass_kernel<4, true><<<grid, 256, 0, stream>>>(xp, msp, mshp, op, BT, L, D, eps);
        else return -2;
    } else {
        if (D <= 2048)      layernorm_adaln_1pass_kernel<1, false><<<grid, 256, 0, stream>>>(xp, msp, mshp, op, BT, L, D, eps);
        else if (D <= 4096) layernorm_adaln_1pass_kernel<2, false><<<grid, 256, 0, stream>>>(xp, msp, mshp, op, BT, L, D, eps);
        else if (D <= 6144) layernorm_adaln_1pass_kernel<3, false><<<grid, 256, 0, stream>>>(xp, msp, mshp, op, BT, L, D, eps);
        else if (D <= 8192) layernorm_adaln_1pass_kernel<4, false><<<grid, 256, 0, stream>>>(xp, msp, mshp, op, BT, L, D, eps);
        else return -2;
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

int rdna2_gated_residual_add_bf16(
    const void* x, const void* gate, const void* delta, void* out,
    int BT, int L, int D, void* stream_ptr) {

    if (BT <= 0 || L <= 0 || D <= 0 || (D & 7) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int64_t nvec = (static_cast<int64_t>(BT) * L * D) >> 3;
    dim3 grid(static_cast<unsigned int>((nvec + 255) / 256));
    gated_residual_add_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(gate),
        reinterpret_cast<const uint16_t*>(delta), reinterpret_cast<uint16_t*>(out), BT, L, D);
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

}  // extern "C"
