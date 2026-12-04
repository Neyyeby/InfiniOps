#ifndef INFINI_OPS_CUDA_PAGED_DECODE_ATTN_INT8_KERNEL_CUH_
#define INFINI_OPS_CUDA_PAGED_DECODE_ATTN_INT8_KERNEL_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace infini::ops {
namespace paged_decode_attn_int8_detail {

template <typename TData>
__device__ __forceinline__ float ToFloat(TData x);

template <>
__device__ __forceinline__ float ToFloat<half>(half x) {
  return __half2float(x);
}

template <>
__device__ __forceinline__ float ToFloat<__nv_bfloat16>(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

template <typename TData>
__device__ __forceinline__ TData FromFloat(float x);

template <>
__device__ __forceinline__ half FromFloat<half>(float x) {
  return __float2half(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 FromFloat<__nv_bfloat16>(float x) {
  return __float2bfloat16(x);
}

__device__ __forceinline__ float WarpReduceSum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float WarpAllReduceSum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float WarpAllReduceMax(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
  }
  return val;
}

__device__ __forceinline__ void CpAsyncCaSharedGlobal16(void* dst_shared,
                                                        const void* src_global) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const unsigned int smem_addr =
      static_cast<unsigned int>(__cvta_generic_to_shared(dst_shared));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr),
               "l"(src_global));
#else
  *reinterpret_cast<int4*>(dst_shared) =
      *reinterpret_cast<const int4*>(src_global);
#endif
}

__device__ __forceinline__ void CpAsyncCommit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int kWaitGroup>
__device__ __forceinline__ void CpAsyncWaitGroup() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kWaitGroup));
#endif
}

// Bit-for-bit exact int8x4 -> (half2, half2) conversion with ZERO I2F ops.
// Uses XOR(0x80) to bias signed [-128,127] -> unsigned [0,255], PRMT to form
// FP16(1024 + u), and single-instruction sub.f16x2 by 1152.0 (1024 + 128).
__device__ __forceinline__ void Int8x4ToHalf2x2(uint32_t i8x4,
                                                uint32_t& h2_lo,
                                                uint32_t& h2_hi) {
  const uint32_t u = i8x4 ^ 0x80808080u;
  constexpr uint32_t kExp = 0x64646464u;
  constexpr uint32_t kBias = 0x64806480u;
  uint32_t p_lo, p_hi;
  asm("prmt.b32 %0, %1, %2, 0x4140;\n" : "=r"(p_lo) : "r"(u), "r"(kExp));
  asm("prmt.b32 %0, %1, %2, 0x4342;\n" : "=r"(p_hi) : "r"(u), "r"(kExp));
  asm("sub.f16x2 %0, %1, %2;\n" : "=r"(h2_lo) : "r"(p_lo), "r"(kBias));
  asm("sub.f16x2 %0, %1, %2;\n" : "=r"(h2_hi) : "r"(p_hi), "r"(kBias));
}

__device__ __forceinline__ uint32_t PackHalf2FromFloats(float a, float b) {
  const __half2 h2 = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void MmaM16N8K16F16F32(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
    float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1),
        "f"(c2), "f"(c3));
#else
  d0 = c0;
  d1 = c1;
  d2 = c2;
  d3 = c3;
#endif
}

}  // namespace paged_decode_attn_int8_detail

// ============================================================================
// v1: Correctness-first scalar single-warp kernel (retained as impl=1 for
//     side-by-side v1 vs v2 vs BF16 FlashAttention profiling & benchmarking)
// ============================================================================
template <typename TData, int kHeadDim>
__global__ void PagedDecodeAttnInt8V1Kernel(
    TData* __restrict__ out, const TData* __restrict__ q,
    const int8_t* __restrict__ k_cache, const int8_t* __restrict__ v_cache,
    const half* __restrict__ k_scales, const half* __restrict__ v_scales,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens, std::size_t num_q_heads,
    std::size_t num_kv_heads, float scale, std::size_t block_size,
    std::ptrdiff_t q_batch_stride, std::ptrdiff_t q_head_stride,
    std::ptrdiff_t out_batch_stride, std::ptrdiff_t out_head_stride,
    std::ptrdiff_t k_cache_block_stride, std::ptrdiff_t k_cache_slot_stride,
    std::ptrdiff_t k_cache_head_stride, std::ptrdiff_t v_cache_block_stride,
    std::ptrdiff_t v_cache_slot_stride, std::ptrdiff_t v_cache_head_stride,
    std::ptrdiff_t k_scales_block_stride, std::ptrdiff_t k_scales_slot_stride,
    std::ptrdiff_t k_scales_head_stride, std::ptrdiff_t v_scales_block_stride,
    std::ptrdiff_t v_scales_slot_stride, std::ptrdiff_t v_scales_head_stride,
    std::ptrdiff_t block_table_batch_stride) {
  static_assert(kHeadDim == 64 || kHeadDim == 128,
                "PagedDecodeAttnInt8V1Kernel supports head_dim 64 and 128");
  constexpr int kWarpSize = 32;
  constexpr int kDimsPerThread = kHeadDim / kWarpSize;

  const std::size_t q_head_idx = static_cast<std::size_t>(blockIdx.x);
  const std::size_t batch_idx = static_cast<std::size_t>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);

  TData* out_ptr =
      out + batch_idx * out_batch_stride + q_head_idx * out_head_stride;

  const int seq_len = context_lens[batch_idx];
  if (seq_len <= 0) {
#pragma unroll
    for (int i = 0; i < kDimsPerThread; ++i) {
      out_ptr[lane * kDimsPerThread + i] =
          paged_decode_attn_int8_detail::FromFloat<TData>(0.0f);
    }
    return;
  }

  const std::size_t gqa_group_size = num_q_heads / num_kv_heads;
  const std::size_t kv_head_idx = q_head_idx / gqa_group_size;

  const TData* q_ptr =
      q + batch_idx * q_batch_stride + q_head_idx * q_head_stride;
  const int32_t* block_table =
      block_tables + batch_idx * block_table_batch_stride;

  float q_reg[kDimsPerThread];
  float acc[kDimsPerThread];
#pragma unroll
  for (int i = 0; i < kDimsPerThread; ++i) {
    q_reg[i] = paged_decode_attn_int8_detail::ToFloat(
        q_ptr[lane * kDimsPerThread + i]);
    acc[i] = 0.0f;
  }

  float m = -INFINITY;
  float l = 0.0f;
  const int pbs = static_cast<int>(block_size);

  for (int logical_block = 0, t_base = 0; t_base < seq_len;
       ++logical_block, t_base += pbs) {
    int phys_block = 0;
    if (lane == 0) {
      phys_block = block_table[logical_block];
    }
    phys_block = __shfl_sync(0xffffffffu, phys_block, 0);
    if (phys_block < 0) {
      break;
    }

    const int8_t* k_blk = k_cache +
                          static_cast<std::ptrdiff_t>(phys_block) *
                              k_cache_block_stride +
                          kv_head_idx * k_cache_head_stride;
    const int8_t* v_blk = v_cache +
                          static_cast<std::ptrdiff_t>(phys_block) *
                              v_cache_block_stride +
                          kv_head_idx * v_cache_head_stride;
    const half* ks_blk = k_scales +
                         static_cast<std::ptrdiff_t>(phys_block) *
                             k_scales_block_stride +
                         kv_head_idx * k_scales_head_stride;
    const half* vs_blk = v_scales +
                         static_cast<std::ptrdiff_t>(phys_block) *
                             v_scales_block_stride +
                         kv_head_idx * v_scales_head_stride;

    const int token_end = min(pbs, seq_len - t_base);
    for (int off = 0; off < token_end; ++off) {
      const int8_t* k_tok = k_blk + off * k_cache_slot_stride;
      const int8_t* v_tok = v_blk + off * v_cache_slot_stride;

      float qk = 0.0f;
#pragma unroll
      for (int i = 0; i < kDimsPerThread; ++i) {
        const float kf = static_cast<float>(k_tok[lane * kDimsPerThread + i]);
        qk += q_reg[i] * kf;
      }
      qk = paged_decode_attn_int8_detail::WarpReduceSum(qk);

      float alpha = 1.0f;
      float w_v = 0.0f;
      if (lane == 0) {
        const float k_scale = __half2float(ks_blk[off * k_scales_slot_stride]);
        const float v_scale = __half2float(vs_blk[off * v_scales_slot_stride]);
        const float score = qk * (scale * k_scale);
        const float m_new = fmaxf(m, score);
        alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float beta = expf(score - m_new);
        l = l * alpha + beta;
        m = m_new;
        w_v = beta * v_scale;
      }
      alpha = __shfl_sync(0xffffffffu, alpha, 0);
      w_v = __shfl_sync(0xffffffffu, w_v, 0);

#pragma unroll
      for (int i = 0; i < kDimsPerThread; ++i) {
        const float vf = static_cast<float>(v_tok[lane * kDimsPerThread + i]);
        acc[i] = acc[i] * alpha + w_v * vf;
      }
    }
  }

  float inv_l = 0.0f;
  if (lane == 0) {
    inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  }
  inv_l = __shfl_sync(0xffffffffu, inv_l, 0);

#pragma unroll
  for (int i = 0; i < kDimsPerThread; ++i) {
    out_ptr[lane * kDimsPerThread + i] =
        paged_decode_attn_int8_detail::FromFloat<TData>(acc[i] * inv_l);
  }
}

// ============================================================================
// v2: High-Performance Tensor-Core Fused INT8 Paged Decode Attention
//     - 128-bit int4 async HBM -> SMEM loads via Ampere cp.async K/V ping-pong
//       pipeline (zero HBM temp dequant buffers, ~20 KB SMEM for hd=128)
//     - Bit-exact register INT8 -> FP16 dequantization via XOR + PRMT + HSUB2
//       (zero I2F converter stalls!)
//     - Ampere Tensor Core mma.sync.m16n8k16 for BOTH Q*K^T and P*V:
//       packs up to 16 GQA query heads into M=16 simultaneously, eliminating
//       redundant HBM KV traffic AND warp-shuffle dot-product overhead!
//     - 4 warps/CTA split the 64-token tile in parallel (16 tokens/warp),
//       exact base-2 SFU exp2f Online Softmax, plus Split-K / FlashDecoding
//       two-stage reduction (100% CUDA Graph safe, zero Host-Device sync).
// ============================================================================
template <typename TData, int kHeadDim>
__global__ void __launch_bounds__(128, 4) PagedDecodeAttnInt8V2SplitKernel(
    TData* __restrict__ out, float* __restrict__ partial_acc,
    float* __restrict__ partial_m, float* __restrict__ partial_l,
    const TData* __restrict__ q, const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache, const half* __restrict__ k_scales,
    const half* __restrict__ v_scales, const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens, std::size_t num_q_heads,
    std::size_t num_kv_heads, int num_q_tiles, float scale,
    std::size_t block_size, int block_size_shift, int block_size_mask,
    int num_splits, std::ptrdiff_t q_batch_stride,
    std::ptrdiff_t q_head_stride, std::ptrdiff_t out_batch_stride,
    std::ptrdiff_t out_head_stride, std::ptrdiff_t k_cache_block_stride,
    std::ptrdiff_t k_cache_slot_stride, std::ptrdiff_t k_cache_head_stride,
    std::ptrdiff_t v_cache_block_stride, std::ptrdiff_t v_cache_slot_stride,
    std::ptrdiff_t v_cache_head_stride, std::ptrdiff_t k_scales_block_stride,
    std::ptrdiff_t k_scales_slot_stride, std::ptrdiff_t k_scales_head_stride,
    std::ptrdiff_t v_scales_block_stride, std::ptrdiff_t v_scales_slot_stride,
    std::ptrdiff_t v_scales_head_stride,
    std::ptrdiff_t block_table_batch_stride) {
  static_assert(kHeadDim == 64 || kHeadDim == 128,
                "PagedDecodeAttnInt8V2SplitKernel supports head_dim 64/128");
  constexpr int kNumWarps = 4;
  constexpr int kWarpSize = 32;
  constexpr int kThreads = kNumWarps * kWarpSize;  // 128
  constexpr int kTokensPerWarp = 16;
  constexpr int kTileN = kNumWarps * kTokensPerWarp;  // 64 tokens per tile
  constexpr int kSmemStride = kHeadDim + 16;          // 16B aligned + 0 bank conflicts
  constexpr int kChunksPerTok = kHeadDim / 16;        // 4 (hd=64) or 8 (hd=128)
  constexpr int kTotalChunks = kTileN * kChunksPerTok;
  constexpr int kKSteps = kHeadDim / 16;  // 4 or 8
  constexpr int kDBlks = kHeadDim / 8;    // 8 or 16
  constexpr float kLog2e = 1.4426950408889634074f;

  const int block_x = static_cast<int>(blockIdx.x);
  const std::size_t kv_head_idx = static_cast<std::size_t>(block_x / num_q_tiles);
  const int q_tile_idx = block_x % num_q_tiles;
  const std::size_t batch_idx = static_cast<std::size_t>(blockIdx.y);
  const int split_idx = static_cast<int>(blockIdx.z);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7 (MMA row group)
  const int t = lane & 3;   // 0..3 (MMA col pair)

  const std::size_t gqa_group = num_q_heads / num_kv_heads;
  const std::size_t q_head_base =
      kv_head_idx * gqa_group + static_cast<std::size_t>(q_tile_idx * 16);
  const std::size_t q_head_end =
      min(kv_head_idx * gqa_group + gqa_group, q_head_base + 16);
  const int q_heads_in_tile = static_cast<int>(q_head_end - q_head_base);

  const int seq_len = context_lens[batch_idx];
  const int pbs = static_cast<int>(block_size);

  // Partition [0, seq_len) into kTileN-aligned splits so short sequences stay
  // on split 0 and inactive splits exit uniformly with zero HBM traffic.
  int split_start = 0;
  int split_end = 0;
  if (seq_len > 0) {
    int tokens_per_split = (seq_len + num_splits - 1) / num_splits;
    tokens_per_split = ((tokens_per_split + kTileN - 1) / kTileN) * kTileN;
    split_start = split_idx * tokens_per_split;
    split_end = min(seq_len, split_start + tokens_per_split);
  }

  // Uniform early exit when this split has no tokens.
  if (split_start >= split_end) {
    if (num_splits > 1) {
      if (tid < q_heads_in_tile) {
        const std::size_t qh = q_head_base + static_cast<std::size_t>(tid);
        const std::size_t meta_idx =
            (batch_idx * num_q_heads + qh) *
                static_cast<std::size_t>(num_splits) +
            static_cast<std::size_t>(split_idx);
        partial_m[meta_idx] = -INFINITY;
        partial_l[meta_idx] = 0.0f;
      }
    } else {
      for (int idx = tid; idx < q_heads_in_tile * kHeadDim; idx += kThreads) {
        const int r = idx / kHeadDim;
        const int d = idx % kHeadDim;
        const std::size_t qh = q_head_base + static_cast<std::size_t>(r);
        out[batch_idx * out_batch_stride + qh * out_head_stride + d] =
            paged_decode_attn_int8_detail::FromFloat<TData>(0.0f);
      }
    }
    return;
  }

  // Shared memory layout:
  //   - smem.kv:    kv[0] = K tile, kv[1] = V tile (18 KB for hd=128, 10 KB for hd=64)
  //   - smem.warp_o: epilogue 4-warp combine buffer (reuses kv storage)
  //   - s_q_fp16:   persistent normalized Q tile (4 KB for hd=128 -> frees 32 regs/thread
  //                 so hd=128 stays <=128 regs/thread and achieves 4 CTAs/SM = 1 wave!)
  union SharedPayload {
    alignas(16) int8_t kv[2][kTileN][kSmemStride];
    alignas(16) float warp_o[kNumWarps][8][kHeadDim];
  };
  __shared__ SharedPayload smem;
  __shared__ alignas(16) uint16_t s_q_fp16[16][kHeadDim];
  __shared__ float s_q_scale[16];
  __shared__ float s_ks[2][kTileN];
  __shared__ float s_vs[2][kTileN];
  __shared__ float s_warp_m[kNumWarps][16];
  __shared__ float s_warp_l[kNumWarps][16];

  // --------------------------------------------------------------------------
  // Prologue: Load & normalize Q[0..q_heads_in_tile-1, 0..D-1] into FP16 SMEM
  //           (per-row unit norm avoids any BF16->FP16 overflow/underflow).
  // --------------------------------------------------------------------------
  const float scale_log2e = scale * kLog2e;
  for (int r = warp_id; r < 16; r += kNumWarps) {
    if (r < q_heads_in_tile) {
      const std::size_t qh = q_head_base + static_cast<std::size_t>(r);
      const TData* q_ptr =
          q + batch_idx * q_batch_stride + qh * q_head_stride;
      float q_tmp[kHeadDim / 32];
      float local_max = 0.0f;
#pragma unroll
      for (int i = 0; i < kHeadDim / 32; ++i) {
        const float v =
            paged_decode_attn_int8_detail::ToFloat(q_ptr[lane + i * 32]);
        q_tmp[i] = v;
        local_max = fmaxf(local_max, fabsf(v));
      }
      const float row_max =
          paged_decode_attn_int8_detail::WarpAllReduceMax(local_max);
      const float q_norm = fmaxf(row_max, 1e-6f);
      const float inv_q_norm = 1.0f / q_norm;
#pragma unroll
      for (int i = 0; i < kHeadDim / 32; ++i) {
        s_q_fp16[r][lane + i * 32] =
            __half_as_ushort(__float2half(q_tmp[i] * inv_q_norm));
      }
      if (lane == 0) {
        s_q_scale[r] = q_norm * scale_log2e;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kHeadDim / 32; ++i) {
        s_q_fp16[r][lane + i * 32] = 0u;
      }
      if (lane == 0) {
        s_q_scale[r] = 0.0f;
      }
    }
  }
  __syncthreads();

  const float q_s0 = s_q_scale[g];
  const float q_s1 = s_q_scale[g + 8];

  // Running per-warp Online Softmax state for MMA rows g and g+8.
  float m0 = -INFINITY;
  float l0 = 0.0f;
  float m1 = -INFINITY;
  float l1 = 0.0f;
  float o_acc[kDBlks][4];
#pragma unroll
  for (int db = 0; db < kDBlks; ++db) {
    o_acc[db][0] = 0.0f;
    o_acc[db][1] = 0.0f;
    o_acc[db][2] = 0.0f;
    o_acc[db][3] = 0.0f;
  }

  const int32_t* block_table =
      block_tables + batch_idx * block_table_batch_stride;
  const int8_t* k_head_base = k_cache + kv_head_idx * k_cache_head_stride;
  const int8_t* v_head_base = v_cache + kv_head_idx * v_cache_head_stride;
  const half* ks_head_base = k_scales + kv_head_idx * k_scales_head_stride;
  const half* vs_head_base = v_scales + kv_head_idx * v_scales_head_stride;

  auto issue_load_k = [&](int tile_start, int tile_len, int mb) {
#pragma unroll
    for (int c = tid; c < kTotalChunks; c += kThreads) {
      const int tok_in_tile = c / kChunksPerTok;
      const int chunk_in_tok = c % kChunksPerTok;
      if (tok_in_tile < tile_len) {
        const int tok_idx = tile_start + tok_in_tile;
        const int lb = (block_size_shift >= 0) ? (tok_idx >> block_size_shift)
                                               : (tok_idx / pbs);
        const int bo = (block_size_shift >= 0) ? (tok_idx & block_size_mask)
                                               : (tok_idx - lb * pbs);
        const int pb = block_table[lb];
        if (pb >= 0) {
          const std::ptrdiff_t k_off =
              static_cast<std::ptrdiff_t>(pb) * k_cache_block_stride +
              static_cast<std::ptrdiff_t>(bo) * k_cache_slot_stride +
              chunk_in_tok * 16;
          paged_decode_attn_int8_detail::CpAsyncCaSharedGlobal16(
              &smem.kv[0][tok_in_tile][chunk_in_tok * 16], k_head_base + k_off);
          if (chunk_in_tok == 0) {
            s_ks[mb][tok_in_tile] = __half2float(
                ks_head_base[static_cast<std::ptrdiff_t>(pb) *
                                 k_scales_block_stride +
                             static_cast<std::ptrdiff_t>(bo) *
                                 k_scales_slot_stride]);
          }
        } else if (chunk_in_tok == 0) {
          s_ks[mb][tok_in_tile] = -1.0f;
        }
      } else if (chunk_in_tok == 0) {
        s_ks[mb][tok_in_tile] = -1.0f;
      }
    }
  };

  auto issue_load_v = [&](int tile_start, int tile_len, int mb) {
#pragma unroll
    for (int c = tid; c < kTotalChunks; c += kThreads) {
      const int tok_in_tile = c / kChunksPerTok;
      const int chunk_in_tok = c % kChunksPerTok;
      if (tok_in_tile < tile_len) {
        const int tok_idx = tile_start + tok_in_tile;
        const int lb = (block_size_shift >= 0) ? (tok_idx >> block_size_shift)
                                               : (tok_idx / pbs);
        const int bo = (block_size_shift >= 0) ? (tok_idx & block_size_mask)
                                               : (tok_idx - lb * pbs);
        const int pb = block_table[lb];
        if (pb >= 0) {
          const std::ptrdiff_t v_off =
              static_cast<std::ptrdiff_t>(pb) * v_cache_block_stride +
              static_cast<std::ptrdiff_t>(bo) * v_cache_slot_stride +
              chunk_in_tok * 16;
          paged_decode_attn_int8_detail::CpAsyncCaSharedGlobal16(
              &smem.kv[1][tok_in_tile][chunk_in_tok * 16], v_head_base + v_off);
          if (chunk_in_tok == 0) {
            s_vs[mb][tok_in_tile] = __half2float(
                vs_head_base[static_cast<std::ptrdiff_t>(pb) *
                                 v_scales_block_stride +
                             static_cast<std::ptrdiff_t>(bo) *
                                 v_scales_slot_stride]);
          }
        } else if (chunk_in_tok == 0) {
          s_vs[mb][tok_in_tile] = 0.0f;
        }
      } else if (chunk_in_tok == 0) {
        s_vs[mb][tok_in_tile] = 0.0f;
      }
    }
  };

  const int total_split_tokens = split_end - split_start;
  const int num_tiles = (total_split_tokens + kTileN - 1) / kTileN;
  const int w_tok_base = warp_id * kTokensPerWarp;

  // Prefetch K for tile 0 into smem.kv[0].
  issue_load_k(split_start, min(kTileN, total_split_tokens), 0);
  paged_decode_attn_int8_detail::CpAsyncCommit();

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int mb = tile & 1;
    const int mb_nxt = mb ^ 1;
    const int tile_start = split_start + tile * kTileN;
    const int tile_len = min(kTileN, split_end - tile_start);

    // Overlap loading V[tile] into smem.kv[1] while computing Q * K[tile]^T.
    issue_load_v(tile_start, tile_len, mb);
    paged_decode_attn_int8_detail::CpAsyncCommit();
    paged_decode_attn_int8_detail::CpAsyncWaitGroup<1>();
    __syncthreads();

    const bool warp_has_tokens = (w_tok_base < tile_len);
    uint32_t p_frag[4] = {0u, 0u, 0u, 0u};
    float v_smax = 0.0f;

    if (warp_has_tokens) {
      // 1) Tensor Core Q * K^T: two m16n8k16 tiles cover 16 tokens x up to 16 Q heads.
      float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const int tok_row0 = w_tok_base + g;
      const int tok_row1 = w_tok_base + 8 + g;

#pragma unroll
      for (int ks = 0; ks < kKSteps; ++ks) {
        const int k0 = ks * 16;
        const uint32_t qa0 =
            *reinterpret_cast<const uint32_t*>(&s_q_fp16[g][k0 + 2 * t]);
        const uint32_t qa1 =
            *reinterpret_cast<const uint32_t*>(&s_q_fp16[g + 8][k0 + 2 * t]);
        const uint32_t qa2 =
            *reinterpret_cast<const uint32_t*>(&s_q_fp16[g][k0 + 2 * t + 8]);
        const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(
            &s_q_fp16[g + 8][k0 + 2 * t + 8]);

        // Token block 0 (tokens w_tok_base + 0..7)
        const uint16_t k0_lo = *reinterpret_cast<const uint16_t*>(
            &smem.kv[0][tok_row0][k0 + 2 * t]);
        const uint16_t k0_hi = *reinterpret_cast<const uint16_t*>(
            &smem.kv[0][tok_row0][k0 + 2 * t + 8]);
        const uint32_t k0_i8 =
            static_cast<uint32_t>(k0_lo) | (static_cast<uint32_t>(k0_hi) << 16);
        uint32_t kb0, kb1;
        paged_decode_attn_int8_detail::Int8x4ToHalf2x2(k0_i8, kb0, kb1);
        paged_decode_attn_int8_detail::MmaM16N8K16F16F32(
            s0[0], s0[1], s0[2], s0[3], qa0, qa1, qa2, qa3, kb0, kb1, s0[0],
            s0[1], s0[2], s0[3]);

        // Token block 1 (tokens w_tok_base + 8..15)
        const uint16_t k1_lo = *reinterpret_cast<const uint16_t*>(
            &smem.kv[0][tok_row1][k0 + 2 * t]);
        const uint16_t k1_hi = *reinterpret_cast<const uint16_t*>(
            &smem.kv[0][tok_row1][k0 + 2 * t + 8]);
        const uint32_t k1_i8 =
            static_cast<uint32_t>(k1_lo) | (static_cast<uint32_t>(k1_hi) << 16);
        uint32_t kb2, kb3;
        paged_decode_attn_int8_detail::Int8x4ToHalf2x2(k1_i8, kb2, kb3);
        paged_decode_attn_int8_detail::MmaM16N8K16F16F32(
            s1[0], s1[1], s1[2], s1[3], qa0, qa1, qa2, qa3, kb2, kb3, s1[0],
            s1[1], s1[2], s1[3]);
      }

      // 2) Apply per-token K scale & Q row scale, mask invalid tokens, Online Softmax.
      const float ks0 = s_ks[mb][w_tok_base + 2 * t];
      const float ks1 = s_ks[mb][w_tok_base + 2 * t + 1];
      const float ks2 = s_ks[mb][w_tok_base + 8 + 2 * t];
      const float ks3 = s_ks[mb][w_tok_base + 8 + 2 * t + 1];

      const float r0_0 = (ks0 > 0.0f) ? (s0[0] * (q_s0 * ks0)) : -INFINITY;
      const float r0_1 = (ks1 > 0.0f) ? (s0[1] * (q_s0 * ks1)) : -INFINITY;
      const float r0_2 = (ks2 > 0.0f) ? (s1[0] * (q_s0 * ks2)) : -INFINITY;
      const float r0_3 = (ks3 > 0.0f) ? (s1[1] * (q_s0 * ks3)) : -INFINITY;

      const float r1_0 = (ks0 > 0.0f) ? (s0[2] * (q_s1 * ks0)) : -INFINITY;
      const float r1_1 = (ks1 > 0.0f) ? (s0[3] * (q_s1 * ks1)) : -INFINITY;
      const float r1_2 = (ks2 > 0.0f) ? (s1[2] * (q_s1 * ks2)) : -INFINITY;
      const float r1_3 = (ks3 > 0.0f) ? (s1[3] * (q_s1 * ks3)) : -INFINITY;

      // 4-lane row max (only 2 shfls!)
      float m_tile0 = fmaxf(fmaxf(r0_0, r0_1), fmaxf(r0_2, r0_3));
      m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
      m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));

      float m_tile1 = fmaxf(fmaxf(r1_0, r1_1), fmaxf(r1_2, r1_3));
      m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
      m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

      const float m_new0 = fmaxf(m0, m_tile0);
      const float alpha0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m_new0);
      const float p0_0 = (r0_0 > -INFINITY) ? exp2f(r0_0 - m_new0) : 0.0f;
      const float p0_1 = (r0_1 > -INFINITY) ? exp2f(r0_1 - m_new0) : 0.0f;
      const float p0_2 = (r0_2 > -INFINITY) ? exp2f(r0_2 - m_new0) : 0.0f;
      const float p0_3 = (r0_3 > -INFINITY) ? exp2f(r0_3 - m_new0) : 0.0f;
      float l_tile0 = (p0_0 + p0_1) + (p0_2 + p0_3);
      l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
      l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
      l0 = l0 * alpha0 + l_tile0;
      m0 = m_new0;

      const float m_new1 = fmaxf(m1, m_tile1);
      const float alpha1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m_new1);
      const float p1_0 = (r1_0 > -INFINITY) ? exp2f(r1_0 - m_new1) : 0.0f;
      const float p1_1 = (r1_1 > -INFINITY) ? exp2f(r1_1 - m_new1) : 0.0f;
      const float p1_2 = (r1_2 > -INFINITY) ? exp2f(r1_2 - m_new1) : 0.0f;
      const float p1_3 = (r1_3 > -INFINITY) ? exp2f(r1_3 - m_new1) : 0.0f;
      float l_tile1 = (p1_0 + p1_1) + (p1_2 + p1_3);
      l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
      l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
      l1 = l1 * alpha1 + l_tile1;
      m1 = m_new1;

#pragma unroll
      for (int db = 0; db < kDBlks; ++db) {
        o_acc[db][0] *= alpha0;
        o_acc[db][1] *= alpha0;
        o_acc[db][2] *= alpha1;
        o_acc[db][3] *= alpha1;
      }

      // Normalize per-token V scales by tile max to prevent FP16 underflow/overflow
      // when packing P * v_scale into the MMA A-fragment.
      const float vs0 = s_vs[mb][w_tok_base + 2 * t];
      const float vs1 = s_vs[mb][w_tok_base + 2 * t + 1];
      const float vs2 = s_vs[mb][w_tok_base + 8 + 2 * t];
      const float vs3 = s_vs[mb][w_tok_base + 8 + 2 * t + 1];
      v_smax = fmaxf(fmaxf(vs0, vs1), fmaxf(vs2, vs3));
      v_smax = fmaxf(v_smax, __shfl_xor_sync(0xffffffffu, v_smax, 1));
      v_smax = fmaxf(v_smax, __shfl_xor_sync(0xffffffffu, v_smax, 2));
      const float inv_vsmax = (v_smax > 0.0f) ? (1.0f / v_smax) : 0.0f;
      const float vn0 = vs0 * inv_vsmax;
      const float vn1 = vs1 * inv_vsmax;
      const float vn2 = vs2 * inv_vsmax;
      const float vn3 = vs3 * inv_vsmax;

      p_frag[0] = paged_decode_attn_int8_detail::PackHalf2FromFloats(
          p0_0 * vn0, p0_1 * vn1);
      p_frag[1] = paged_decode_attn_int8_detail::PackHalf2FromFloats(
          p1_0 * vn0, p1_1 * vn1);
      p_frag[2] = paged_decode_attn_int8_detail::PackHalf2FromFloats(
          p0_2 * vn2, p0_3 * vn3);
      p_frag[3] = paged_decode_attn_int8_detail::PackHalf2FromFloats(
          p1_2 * vn2, p1_3 * vn3);
    }

    // Done reading smem.kv[0] (K[tile]); prefetch K[tile+1] while computing P * V[tile]!
    __syncthreads();
    if (tile + 1 < num_tiles) {
      const int next_start = tile_start + kTileN;
      const int next_len = min(kTileN, split_end - next_start);
      issue_load_k(next_start, next_len, mb_nxt);
      paged_decode_attn_int8_detail::CpAsyncCommit();
      paged_decode_attn_int8_detail::CpAsyncWaitGroup<1>();
    } else {
      paged_decode_attn_int8_detail::CpAsyncWaitGroup<0>();
    }
    __syncthreads();

    if (warp_has_tokens && v_smax > 0.0f) {
      // 3) Tensor Core P * V: m16n8k16 across d_blk = 0..D/8-1 (zero bank conflicts!).
      const int vr0 = w_tok_base + 2 * t;
      const int vr1 = vr0 + 1;
      const int vr2 = w_tok_base + 8 + 2 * t;
      const int vr3 = vr2 + 1;

#pragma unroll
      for (int db = 0; db < kDBlks; ++db) {
        const int d_col = db * 8 + g;
        const uint32_t b0 =
            static_cast<uint8_t>(smem.kv[1][vr0][d_col]);
        const uint32_t b1 =
            static_cast<uint8_t>(smem.kv[1][vr1][d_col]);
        const uint32_t b2 =
            static_cast<uint8_t>(smem.kv[1][vr2][d_col]);
        const uint32_t b3 =
            static_cast<uint8_t>(smem.kv[1][vr3][d_col]);
        const uint32_t v_i8 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        uint32_t vb0, vb1;
        paged_decode_attn_int8_detail::Int8x4ToHalf2x2(v_i8, vb0, vb1);

        float ot0, ot1, ot2, ot3;
        paged_decode_attn_int8_detail::MmaM16N8K16F16F32(
            ot0, ot1, ot2, ot3, p_frag[0], p_frag[1], p_frag[2], p_frag[3],
            vb0, vb1, 0.0f, 0.0f, 0.0f, 0.0f);
        o_acc[db][0] += ot0 * v_smax;
        o_acc[db][1] += ot1 * v_smax;
        o_acc[db][2] += ot2 * v_smax;
        o_acc[db][3] += ot3 * v_smax;
      }
    }

    // Done reading smem.kv[1] (V[tile]) before next iteration overwrites it.
    __syncthreads();
  }

  // --------------------------------------------------------------------------
  // Epilogue: Combine the 4 warps' partial (m, l, o_acc) in SMEM, then emit
  //           either Split-K partial buffers or final normalized output.
  // --------------------------------------------------------------------------
  if (t == 0) {
    s_warp_m[warp_id][g] = m0;
    s_warp_l[warp_id][g] = l0;
    s_warp_m[warp_id][g + 8] = m1;
    s_warp_l[warp_id][g + 8] = l1;
  }

  const int num_row_passes = (q_heads_in_tile > 8) ? 2 : 1;
  for (int row_pass = 0; row_pass < num_row_passes; ++row_pass) {
    const int row_offset = row_pass * 8;
    const int rows_this_pass = min(8, q_heads_in_tile - row_offset);

#pragma unroll
    for (int db = 0; db < kDBlks; ++db) {
      const int d_col = db * 8 + 2 * t;
      smem.warp_o[warp_id][g][d_col] =
          (row_pass == 0) ? o_acc[db][0] : o_acc[db][2];
      smem.warp_o[warp_id][g][d_col + 1] =
          (row_pass == 0) ? o_acc[db][1] : o_acc[db][3];
    }
    __syncthreads();

    // 16 threads per row (128 threads / 8 rows) reduce all 4 warps across D.
    const int row_in_pass = tid >> 4;  // 0..7
    const int col_lane = tid & 15;     // 0..15
    if (row_in_pass < rows_this_pass) {
      const int r = row_offset + row_in_pass;
      const std::size_t qh = q_head_base + static_cast<std::size_t>(r);

      float mw[kNumWarps], lw[kNumWarps], sw[kNumWarps];
      float m_cta = -INFINITY;
#pragma unroll
      for (int w = 0; w < kNumWarps; ++w) {
        mw[w] = s_warp_m[w][r];
        lw[w] = s_warp_l[w][r];
        m_cta = fmaxf(m_cta, mw[w]);
      }
      float l_cta = 0.0f;
#pragma unroll
      for (int w = 0; w < kNumWarps; ++w) {
        sw[w] = (lw[w] > 0.0f && mw[w] > -INFINITY) ? exp2f(mw[w] - m_cta)
                                                    : 0.0f;
        l_cta += lw[w] * sw[w];
      }

      if (num_splits > 1) {
        const std::size_t meta_idx =
            (batch_idx * num_q_heads + qh) *
                static_cast<std::size_t>(num_splits) +
            static_cast<std::size_t>(split_idx);
        if (col_lane == 0) {
          partial_m[meta_idx] = m_cta;
          partial_l[meta_idx] = l_cta;
        }
        float* p_out =
            partial_acc + meta_idx * static_cast<std::size_t>(kHeadDim);
#pragma unroll
        for (int d = col_lane; d < kHeadDim; d += 16) {
          p_out[d] = sw[0] * smem.warp_o[0][row_in_pass][d] +
                     sw[1] * smem.warp_o[1][row_in_pass][d] +
                     sw[2] * smem.warp_o[2][row_in_pass][d] +
                     sw[3] * smem.warp_o[3][row_in_pass][d];
        }
      } else {
        const float inv_l = (l_cta > 0.0f) ? (1.0f / l_cta) : 0.0f;
        TData* out_ptr =
            out + batch_idx * out_batch_stride + qh * out_head_stride;
#pragma unroll
        for (int d = col_lane; d < kHeadDim; d += 16) {
          const float val = sw[0] * smem.warp_o[0][row_in_pass][d] +
                            sw[1] * smem.warp_o[1][row_in_pass][d] +
                            sw[2] * smem.warp_o[2][row_in_pass][d] +
                            sw[3] * smem.warp_o[3][row_in_pass][d];
          out_ptr[d] =
              paged_decode_attn_int8_detail::FromFloat<TData>(val * inv_l);
        }
      }
    }

    if (row_pass + 1 < num_row_passes) {
      __syncthreads();
    }
  }
}

// Stage 2 Split-K Combine Kernel: exact log-sum-exp reduction across num_splits <= 32.
// Grid:  (num_q_heads, batch_size)
// Block: 32 threads (1 warp per (batch_idx, q_head_idx))
template <typename TData, int kHeadDim>
__global__ void PagedDecodeAttnInt8V2CombineKernel(
    TData* __restrict__ out, const float* __restrict__ partial_acc,
    const float* __restrict__ partial_m, const float* __restrict__ partial_l,
    std::size_t num_q_heads, int num_splits, std::ptrdiff_t out_batch_stride,
    std::ptrdiff_t out_head_stride) {
  constexpr int kWarpSize = 32;
  constexpr int kDimsPerThread = kHeadDim / kWarpSize;

  const std::size_t q_head_idx = static_cast<std::size_t>(blockIdx.x);
  const std::size_t batch_idx = static_cast<std::size_t>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);

  const std::size_t meta_base = (batch_idx * num_q_heads + q_head_idx) *
                                static_cast<std::size_t>(num_splits);

  const float my_m = (lane < num_splits) ? partial_m[meta_base + lane] : -INFINITY;
  const float my_l = (lane < num_splits) ? partial_l[meta_base + lane] : 0.0f;

  const float m_global = paged_decode_attn_int8_detail::WarpAllReduceMax(my_m);
  const float my_scale =
      (lane < num_splits && my_l > 0.0f) ? exp2f(my_m - m_global) : 0.0f;
  const float l_global =
      paged_decode_attn_int8_detail::WarpAllReduceSum(my_l * my_scale);

  TData* out_ptr =
      out + batch_idx * out_batch_stride + q_head_idx * out_head_stride;

  if (l_global <= 0.0f) {
#pragma unroll
    for (int i = 0; i < kDimsPerThread; ++i) {
      out_ptr[lane * kDimsPerThread + i] =
          paged_decode_attn_int8_detail::FromFloat<TData>(0.0f);
    }
    return;
  }

  float acc[kDimsPerThread];
#pragma unroll
  for (int i = 0; i < kDimsPerThread; ++i) {
    acc[i] = 0.0f;
  }

  for (int s = 0; s < num_splits; ++s) {
    const float s_scale = __shfl_sync(0xffffffffu, my_scale, s);
    if (s_scale == 0.0f) {
      continue;
    }
    const float* p_in =
        partial_acc +
        (meta_base + static_cast<std::size_t>(s)) *
            static_cast<std::size_t>(kHeadDim);
#pragma unroll
    for (int i = 0; i < kDimsPerThread; ++i) {
      acc[i] += s_scale * p_in[lane * kDimsPerThread + i];
    }
  }

  const float inv_l = 1.0f / l_global;
#pragma unroll
  for (int i = 0; i < kDimsPerThread; ++i) {
    out_ptr[lane * kDimsPerThread + i] =
        paged_decode_attn_int8_detail::FromFloat<TData>(acc[i] * inv_l);
  }
}

}  // namespace infini::ops

#endif
