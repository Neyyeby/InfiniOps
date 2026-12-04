#ifndef INFINI_OPS_CUDA_RESHAPE_AND_CACHE_INT8_KERNEL_CUH_
#define INFINI_OPS_CUDA_RESHAPE_AND_CACHE_INT8_KERNEL_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace infini::ops {
namespace reshape_and_cache_int8_detail {

constexpr float kMinScale = 1e-6f;
constexpr float kInvInt8Max = 1.0f / 127.0f;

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
__device__ __forceinline__ float2 LoadPairAsFloat2(const TData* ptr);

template <>
__device__ __forceinline__ float2 LoadPairAsFloat2<half>(const half* ptr) {
  return __half22float2(*reinterpret_cast<const half2*>(ptr));
}

template <>
__device__ __forceinline__ float2
LoadPairAsFloat2<__nv_bfloat16>(const __nv_bfloat16* ptr) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ptr));
}

__device__ __forceinline__ float WarpAllReduceMax(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
  }
  return val;
}

__device__ __forceinline__ int8_t QuantizeElem(float val, float scale) {
  const float scaled = val / scale;
  const float rounded = rintf(scaled);
  const float clamped = fminf(fmaxf(rounded, -127.0f), 127.0f);
  return static_cast<int8_t>(static_cast<int>(clamped));
}

template <typename TData, int kHeadDim>
__device__ __forceinline__ void QuantizeAndStoreHead(const TData* __restrict__ src,
                                                     int8_t* __restrict__ dst,
                                                     half* __restrict__ scale_dst,
                                                     std::size_t head_dim,
                                                     int lane) {
  if constexpr (kHeadDim == 64) {
    const int d = lane * 2;
    float2 v;
    if ((reinterpret_cast<std::uintptr_t>(src + d) & 3u) == 0u) {
      v = LoadPairAsFloat2<TData>(src + d);
    } else {
      v.x = ToFloat(src[d]);
      v.y = ToFloat(src[d + 1]);
    }
    const float local_max = fmaxf(fabsf(v.x), fabsf(v.y));
    const float absmax = WarpAllReduceMax(local_max);
    const float scale = fmaxf(absmax * kInvInt8Max, kMinScale);

    const int8_t q0 = QuantizeElem(v.x, scale);
    const int8_t q1 = QuantizeElem(v.y, scale);
    if ((reinterpret_cast<std::uintptr_t>(dst + d) & 1u) == 0u) {
      char2 packed = make_char2(q0, q1);
      *reinterpret_cast<char2*>(dst + d) = packed;
    } else {
      dst[d] = q0;
      dst[d + 1] = q1;
    }
    if (lane == 0) {
      *scale_dst = __float2half(scale);
    }
  } else if constexpr (kHeadDim == 128) {
    const int d = lane * 4;
    float2 v0, v1;
    if ((reinterpret_cast<std::uintptr_t>(src + d) & 7u) == 0u) {
      const uint2 raw = *reinterpret_cast<const uint2*>(src + d);
      if constexpr (std::is_same_v<TData, half>) {
        v0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        v1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      } else {
        v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
      }
    } else {
      v0.x = ToFloat(src[d + 0]);
      v0.y = ToFloat(src[d + 1]);
      v1.x = ToFloat(src[d + 2]);
      v1.y = ToFloat(src[d + 3]);
    }
    const float local_max = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)),
                                  fmaxf(fabsf(v1.x), fabsf(v1.y)));
    const float absmax = WarpAllReduceMax(local_max);
    const float scale = fmaxf(absmax * kInvInt8Max, kMinScale);

    const int8_t q0 = QuantizeElem(v0.x, scale);
    const int8_t q1 = QuantizeElem(v0.y, scale);
    const int8_t q2 = QuantizeElem(v1.x, scale);
    const int8_t q3 = QuantizeElem(v1.y, scale);
    if ((reinterpret_cast<std::uintptr_t>(dst + d) & 3u) == 0u) {
      char4 packed = make_char4(q0, q1, q2, q3);
      *reinterpret_cast<char4*>(dst + d) = packed;
    } else {
      dst[d + 0] = q0;
      dst[d + 1] = q1;
      dst[d + 2] = q2;
      dst[d + 3] = q3;
    }
    if (lane == 0) {
      *scale_dst = __float2half(scale);
    }
  } else {
    float local_max = 0.0f;
    for (std::size_t d = static_cast<std::size_t>(lane); d < head_dim; d += 32) {
      local_max = fmaxf(local_max, fabsf(ToFloat(src[d])));
    }
    const float absmax = WarpAllReduceMax(local_max);
    const float scale = fmaxf(absmax * kInvInt8Max, kMinScale);
    for (std::size_t d = static_cast<std::size_t>(lane); d < head_dim; d += 32) {
      dst[d] = QuantizeElem(ToFloat(src[d]), scale);
    }
    if (lane == 0) {
      *scale_dst = __float2half(scale);
    }
  }
}

}  // namespace reshape_and_cache_int8_detail

// Grid:  (num_tokens, num_kv_heads)
// Block: 64 threads = 2 warps (warp 0 processes Key, warp 1 processes Value)
template <typename TData, int kHeadDim>
__global__ void ReshapeAndCacheInt8Kernel(
    int8_t* __restrict__ k_cache, int8_t* __restrict__ v_cache,
    half* __restrict__ k_scales, half* __restrict__ v_scales,
    const TData* __restrict__ k, const TData* __restrict__ v,
    const int64_t* __restrict__ slot_mapping, std::size_t head_dim,
    std::size_t cache_block_size, std::ptrdiff_t k_src_token_stride,
    std::ptrdiff_t v_src_token_stride, std::ptrdiff_t k_src_head_stride,
    std::ptrdiff_t v_src_head_stride, std::ptrdiff_t k_cache_block_stride,
    std::ptrdiff_t v_cache_block_stride, std::ptrdiff_t k_cache_slot_stride,
    std::ptrdiff_t v_cache_slot_stride, std::ptrdiff_t k_cache_head_stride,
    std::ptrdiff_t v_cache_head_stride, std::ptrdiff_t k_scales_block_stride,
    std::ptrdiff_t v_scales_block_stride, std::ptrdiff_t k_scales_slot_stride,
    std::ptrdiff_t v_scales_slot_stride, std::ptrdiff_t k_scales_head_stride,
    std::ptrdiff_t v_scales_head_stride) {
  const auto token_idx = static_cast<std::size_t>(blockIdx.x);
  const auto head_idx = static_cast<std::size_t>(blockIdx.y);

  const int64_t slot = slot_mapping[token_idx];
  if (slot < 0) {
    return;
  }

  const std::size_t physical_block =
      static_cast<std::size_t>(slot) / cache_block_size;
  const std::size_t block_offset =
      static_cast<std::size_t>(slot) % cache_block_size;

  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);

  if (warp_id == 0) {
    const TData* k_src =
        k + token_idx * k_src_token_stride + head_idx * k_src_head_stride;
    int8_t* k_dst = k_cache + physical_block * k_cache_block_stride +
                    block_offset * k_cache_slot_stride +
                    head_idx * k_cache_head_stride;
    half* k_scale_dst = k_scales + physical_block * k_scales_block_stride +
                        block_offset * k_scales_slot_stride +
                        head_idx * k_scales_head_stride;
    reshape_and_cache_int8_detail::QuantizeAndStoreHead<TData, kHeadDim>(
        k_src, k_dst, k_scale_dst, head_dim, lane);
  } else if (warp_id == 1) {
    const TData* v_src =
        v + token_idx * v_src_token_stride + head_idx * v_src_head_stride;
    int8_t* v_dst = v_cache + physical_block * v_cache_block_stride +
                    block_offset * v_cache_slot_stride +
                    head_idx * v_cache_head_stride;
    half* v_scale_dst = v_scales + physical_block * v_scales_block_stride +
                        block_offset * v_scales_slot_stride +
                        head_idx * v_scales_head_stride;
    reshape_and_cache_int8_detail::QuantizeAndStoreHead<TData, kHeadDim>(
        v_src, v_dst, v_scale_dst, head_dim, lane);
  }
}

}  // namespace infini::ops

#endif
