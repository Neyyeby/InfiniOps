#ifndef INFINI_OPS_NVIDIA_PAGED_DECODE_ATTN_INT8_KERNEL_H_
#define INFINI_OPS_NVIDIA_PAGED_DECODE_ATTN_INT8_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/paged_decode_attn_int8/kernel.h"

namespace infini::ops {

// Implementation 0 (default): v2 high-performance vectorized cp.async + GQA +
// Split-K / FlashDecoding kernel.
template <>
class Operator<PagedDecodeAttnInt8, Device::Type::kNvidia, 0>
    : public CudaPagedDecodeAttnInt8V2<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaPagedDecodeAttnInt8V2<
      Runtime<Device::Type::kNvidia>>::CudaPagedDecodeAttnInt8V2;

  bool capture_safe() const override { return true; }
};

// Implementation 1: v1 scalar single-warp baseline kernel (retained for
// reproducible v1 vs v2 profiling and ablation).
template <>
class Operator<PagedDecodeAttnInt8, Device::Type::kNvidia, 1>
    : public CudaPagedDecodeAttnInt8V1<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaPagedDecodeAttnInt8V1<
      Runtime<Device::Type::kNvidia>>::CudaPagedDecodeAttnInt8V1;

  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
