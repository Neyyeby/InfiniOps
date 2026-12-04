#ifndef INFINI_OPS_CUDA_RESHAPE_AND_CACHE_INT8_KERNEL_H_
#define INFINI_OPS_CUDA_RESHAPE_AND_CACHE_INT8_KERNEL_H_

#include <cstddef>
#include <cstdint>

#include "base/reshape_and_cache_int8.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/reshape_and_cache_int8/kernel.cuh"

namespace infini::ops {

template <typename Backend>
class CudaReshapeAndCacheInt8 : public ReshapeAndCacheInt8 {
 public:
  using ReshapeAndCacheInt8::ReshapeAndCacheInt8;

  void operator()(const Tensor key, const Tensor value,
                  const Tensor slot_mapping, Tensor key_cache,
                  Tensor value_cache, Tensor key_scales,
                  Tensor value_scales) const override {
    if (num_tokens_ == 0) {
      return;
    }

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    // 2 warps per block: warp 0 handles Key, warp 1 handles Value.
    constexpr int kThreadsPerBlock = 64;
    dim3 grid(static_cast<unsigned>(num_tokens_),
              static_cast<unsigned>(num_kv_heads_));

    const int64_t specialized_dim =
        (head_dim_ == 64 || head_dim_ == 128) ? static_cast<int64_t>(head_dim_)
                                              : 0;

    DispatchFunc<ReducedFloatTypes, List<64, 128, 0>>(
        {static_cast<int64_t>(dtype_), specialized_dim},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kHeadDim = ListGet<1>(list_tag);

          ReshapeAndCacheInt8Kernel<T, kHeadDim>
              <<<grid, kThreadsPerBlock, 0, cuda_stream>>>(
                  reinterpret_cast<int8_t*>(key_cache.data()),
                  reinterpret_cast<int8_t*>(value_cache.data()),
                  reinterpret_cast<half*>(key_scales.data()),
                  reinterpret_cast<half*>(value_scales.data()),
                  reinterpret_cast<const T*>(key.data()),
                  reinterpret_cast<const T*>(value.data()),
                  reinterpret_cast<const int64_t*>(slot_mapping.data()),
                  head_dim_, block_size_, key_token_stride_,
                  value_token_stride_, key_head_stride_, value_head_stride_,
                  key_cache_block_stride_, value_cache_block_stride_,
                  key_cache_slot_stride_, value_cache_slot_stride_,
                  key_cache_head_stride_, value_cache_head_stride_,
                  key_scales_block_stride_, value_scales_block_stride_,
                  key_scales_slot_stride_, value_scales_slot_stride_,
                  key_scales_head_stride_, value_scales_head_stride_);
        },
        "CudaReshapeAndCacheInt8::operator()");
  }
};

}  // namespace infini::ops

#endif
