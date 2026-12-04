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

}  // namespace paged_decode_attn_int8_detail

// v1 correctness-first fused INT8 Paged Decode Attention kernel.
// Grid:  (num_q_heads, batch_size)
// Block: 32 threads (1 warp per (batch_idx, q_head_idx))
// Performs on-the-fly int8 -> fp32 dequantization in registers with Online
// Softmax; never allocates or writes FP16/BF16 KV buffers in HBM.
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

  // Load query slice into FP32 registers and initialize Online Softmax state.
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

      // On-the-fly integer dot product in FP32 registers; factor scalar k_scale
      // outside the inner loop: dot(q, k_i8 * k_scale) * scale.
      float qk = 0.0f;
#pragma unroll
      for (int i = 0; i < kDimsPerThread; ++i) {
        const float kf =
            static_cast<float>(k_tok[lane * kDimsPerThread + i]);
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
        const float vf =
            static_cast<float>(v_tok[lane * kDimsPerThread + i]);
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

}  // namespace infini::ops

#endif
