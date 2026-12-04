#ifndef INFINI_OPS_CUDA_PAGED_DECODE_ATTN_INT8_KERNEL_H_
#define INFINI_OPS_CUDA_PAGED_DECODE_ATTN_INT8_KERNEL_H_

#include <cstdint>

#include "base/paged_decode_attn_int8.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/paged_decode_attn_int8/kernel.cuh"

namespace infini::ops {

template <typename Backend>
class CudaPagedDecodeAttnInt8V1 : public PagedDecodeAttnInt8 {
 public:
  using PagedDecodeAttnInt8::PagedDecodeAttnInt8;

  void operator()(const Tensor query, const Tensor key_cache,
                  const Tensor value_cache, const Tensor key_scales,
                  const Tensor value_scales, const Tensor block_tables,
                  const Tensor context_lens, const double scale,
                  Tensor output) const override {
    if (batch_size_ == 0) {
      return;
    }

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    dim3 grid(static_cast<unsigned>(num_q_heads_),
              static_cast<unsigned>(batch_size_));
    constexpr int kThreads = 32;
    const float scale_f = static_cast<float>(scale);

    DispatchFunc<ReducedFloatTypes, List<64, 128>>(
        {static_cast<int64_t>(dtype_), static_cast<int64_t>(head_dim_)},
        [&](auto list_tag) {
          using TData = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kHeadDim = ListGet<1>(list_tag);

          PagedDecodeAttnInt8V1Kernel<TData, kHeadDim>
              <<<grid, kThreads, 0, cuda_stream>>>(
                  reinterpret_cast<TData*>(output.data()),
                  reinterpret_cast<const TData*>(query.data()),
                  reinterpret_cast<const int8_t*>(key_cache.data()),
                  reinterpret_cast<const int8_t*>(value_cache.data()),
                  reinterpret_cast<const half*>(key_scales.data()),
                  reinterpret_cast<const half*>(value_scales.data()),
                  reinterpret_cast<const int32_t*>(block_tables.data()),
                  reinterpret_cast<const int32_t*>(context_lens.data()),
                  num_q_heads_, num_kv_heads_, scale_f, block_size_,
                  q_batch_stride_, q_head_stride_, out_batch_stride_,
                  out_head_stride_, k_cache_block_stride_, k_cache_slot_stride_,
                  k_cache_head_stride_, v_cache_block_stride_,
                  v_cache_slot_stride_, v_cache_head_stride_,
                  k_scales_block_stride_, k_scales_slot_stride_,
                  k_scales_head_stride_, v_scales_block_stride_,
                  v_scales_slot_stride_, v_scales_head_stride_,
                  block_table_batch_stride_);
        },
        "CudaPagedDecodeAttnInt8V1::operator()");
  }
};

}  // namespace infini::ops

#endif
