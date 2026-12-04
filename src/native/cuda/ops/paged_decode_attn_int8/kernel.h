#ifndef INFINI_OPS_CUDA_PAGED_DECODE_ATTN_INT8_KERNEL_H_
#define INFINI_OPS_CUDA_PAGED_DECODE_ATTN_INT8_KERNEL_H_

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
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

template <typename Backend>
class CudaPagedDecodeAttnInt8V2 : public PagedDecodeAttnInt8 {
 public:
  static constexpr int kMaxSplits = 32;

  CudaPagedDecodeAttnInt8V2(const Tensor query, const Tensor key_cache,
                            const Tensor value_cache, const Tensor key_scales,
                            const Tensor value_scales,
                            const Tensor block_tables,
                            const Tensor context_lens, const double scale,
                            Tensor output)
      : PagedDecodeAttnInt8(query, key_cache, value_cache, key_scales,
                            value_scales, block_tables, context_lens, scale,
                            output) {
    const std::size_t gqa_group = num_q_heads_ / num_kv_heads_;
    num_q_tiles_ = static_cast<int>((gqa_group + 15) / 16);

    if (block_size_ > 0 && (block_size_ & (block_size_ - 1)) == 0) {
      int shift = 0;
      std::size_t tmp = block_size_;
      while (tmp > 1) {
        tmp >>= 1;
        ++shift;
      }
      block_size_shift_ = shift;
      block_size_mask_ = static_cast<int>(block_size_ - 1);
    } else {
      block_size_shift_ = -1;
      block_size_mask_ = 0;
    }

    int sms = 16;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                           query.device().index());
    if (sms <= 0) sms = 16;

    const std::size_t work_ctas =
        batch_size_ * num_kv_heads_ * static_cast<std::size_t>(num_q_tiles_);
    const std::size_t max_tokens = max_num_blocks_per_seq_ * block_size_;
    if (work_ctas == 0 || max_tokens <= 128) {
      num_splits_ = 1;
    } else {
      const int target_ctas = sms * 4;
      const int desired =
          (target_ctas + static_cast<int>(work_ctas) - 1) /
          static_cast<int>(work_ctas);
      const int max_useful =
          std::max(1, static_cast<int>((max_tokens + 63) / 64));
      num_splits_ = std::max(1, std::min({desired, max_useful, kMaxSplits}));
    }

    // Request max SMEM carveout (100 KB on sm_86 / 164 KB on sm_80) once at
    // construction time (outside CUDA Graph capture) so 4 CTAs/SM (96.5 KB for
    // hd=128) stay resident without wave tail quantization.
    static const bool kCarveoutConfigured = []() {
      cudaFuncSetAttribute(
          PagedDecodeAttnInt8V2SplitKernel<half, 64>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      cudaFuncSetAttribute(
          PagedDecodeAttnInt8V2SplitKernel<__nv_bfloat16, 64>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      cudaFuncSetAttribute(
          PagedDecodeAttnInt8V2SplitKernel<half, 128>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      cudaFuncSetAttribute(
          PagedDecodeAttnInt8V2SplitKernel<__nv_bfloat16, 128>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      return true;
    }();
    (void)kCarveoutConfigured;
  }

  std::size_t workspace_size_in_bytes() const override {
    if (num_splits_ <= 1 || batch_size_ == 0) {
      return 0;
    }
    const std::size_t n_slots = batch_size_ * num_q_heads_ *
                                static_cast<std::size_t>(num_splits_);
    // Layout: [partial_acc (n_slots * head_dim)] [partial_m (n_slots)] [partial_l (n_slots)]
    return n_slots * (head_dim_ + 2) * sizeof(float);
  }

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
    const float scale_f = static_cast<float>(scale);

    const std::size_t needed_bytes = workspace_size_in_bytes();
    const bool use_split_k =
        (num_splits_ > 1) && (workspace_ != nullptr) &&
        (workspace_size_in_bytes_ >= needed_bytes);
    const int active_splits = use_split_k ? num_splits_ : 1;

    float* partial_acc = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;
    if (use_split_k) {
      const std::size_t n_slots = batch_size_ * num_q_heads_ *
                                  static_cast<std::size_t>(active_splits);
      partial_acc = static_cast<float*>(workspace_);
      partial_m = partial_acc + n_slots * head_dim_;
      partial_l = partial_m + n_slots;
    }

    dim3 grid_stage1(
        static_cast<unsigned>(num_kv_heads_ *
                              static_cast<std::size_t>(num_q_tiles_)),
        static_cast<unsigned>(batch_size_),
        static_cast<unsigned>(active_splits));
    dim3 grid_stage2(static_cast<unsigned>(num_q_heads_),
                     static_cast<unsigned>(batch_size_));

    DispatchFunc<ReducedFloatTypes, List<64, 128>>(
        {static_cast<int64_t>(dtype_), static_cast<int64_t>(head_dim_)},
        [&](auto list_tag) {
          using TData = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kHeadDim = ListGet<1>(list_tag);

          PagedDecodeAttnInt8V2SplitKernel<TData, kHeadDim>
              <<<grid_stage1, 128, 0, cuda_stream>>>(
                  reinterpret_cast<TData*>(output.data()), partial_acc,
                  partial_m, partial_l,
                  reinterpret_cast<const TData*>(query.data()),
                  reinterpret_cast<const int8_t*>(key_cache.data()),
                  reinterpret_cast<const int8_t*>(value_cache.data()),
                  reinterpret_cast<const half*>(key_scales.data()),
                  reinterpret_cast<const half*>(value_scales.data()),
                  reinterpret_cast<const int32_t*>(block_tables.data()),
                  reinterpret_cast<const int32_t*>(context_lens.data()),
                  num_q_heads_, num_kv_heads_, num_q_tiles_, scale_f,
                  block_size_, block_size_shift_, block_size_mask_,
                  active_splits, q_batch_stride_, q_head_stride_,
                  out_batch_stride_, out_head_stride_, k_cache_block_stride_,
                  k_cache_slot_stride_, k_cache_head_stride_,
                  v_cache_block_stride_, v_cache_slot_stride_,
                  v_cache_head_stride_, k_scales_block_stride_,
                  k_scales_slot_stride_, k_scales_head_stride_,
                  v_scales_block_stride_, v_scales_slot_stride_,
                  v_scales_head_stride_, block_table_batch_stride_);

          if (use_split_k) {
            PagedDecodeAttnInt8V2CombineKernel<TData, kHeadDim>
                <<<grid_stage2, 32, 0, cuda_stream>>>(
                    reinterpret_cast<TData*>(output.data()), partial_acc,
                    partial_m, partial_l, num_q_heads_, active_splits,
                    out_batch_stride_, out_head_stride_);
          }
        },
        "CudaPagedDecodeAttnInt8V2::operator()");
  }

 private:
  int num_q_tiles_{1};
  int num_splits_{1};
  int block_size_shift_{-1};
  int block_size_mask_{0};
};

}  // namespace infini::ops

#endif
