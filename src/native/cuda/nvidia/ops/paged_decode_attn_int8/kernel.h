#ifndef INFINI_OPS_NVIDIA_PAGED_DECODE_ATTN_INT8_KERNEL_H_
#define INFINI_OPS_NVIDIA_PAGED_DECODE_ATTN_INT8_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/paged_decode_attn_int8/kernel.h"

namespace infini::ops {

template <>
class Operator<PagedDecodeAttnInt8, Device::Type::kNvidia>
    : public CudaPagedDecodeAttnInt8V1<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaPagedDecodeAttnInt8V1<
      Runtime<Device::Type::kNvidia>>::CudaPagedDecodeAttnInt8V1;

  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
