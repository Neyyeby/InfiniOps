#ifndef INFINI_OPS_NVIDIA_RESHAPE_AND_CACHE_INT8_KERNEL_H_
#define INFINI_OPS_NVIDIA_RESHAPE_AND_CACHE_INT8_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/reshape_and_cache_int8/kernel.h"

namespace infini::ops {

template <>
class Operator<ReshapeAndCacheInt8, Device::Type::kNvidia>
    : public CudaReshapeAndCacheInt8<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaReshapeAndCacheInt8<
      Runtime<Device::Type::kNvidia>>::CudaReshapeAndCacheInt8;

  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
