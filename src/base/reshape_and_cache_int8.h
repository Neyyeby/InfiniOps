#ifndef INFINI_OPS_BASE_RESHAPE_AND_CACHE_INT8_H_
#define INFINI_OPS_BASE_RESHAPE_AND_CACHE_INT8_H_

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Online per-token / per-head symmetric INT8 KV cache quantization and
// paged cache scatter.
class ReshapeAndCacheInt8 : public Operator<ReshapeAndCacheInt8> {
 public:
  static bool supports(const Tensor& key, const Tensor& value,
                       const Tensor& slot_mapping, const Tensor& key_cache,
                       const Tensor& value_cache, const Tensor& key_scales,
                       const Tensor& value_scales) {
    if (key.ndim() != 3 || value.ndim() != 3 || slot_mapping.ndim() != 1 ||
        key_cache.ndim() != 4 || value_cache.ndim() != 4 ||
        key_scales.ndim() != 3 || value_scales.ndim() != 3) {
      return false;
    }
    const bool valid_dtype =
        key.dtype() == value.dtype() &&
        (key.dtype() == DataType::kFloat16 ||
         key.dtype() == DataType::kBFloat16) &&
        slot_mapping.dtype() == DataType::kInt64 &&
        key_cache.dtype() == DataType::kInt8 &&
        value_cache.dtype() == DataType::kInt8 &&
        key_scales.dtype() == DataType::kFloat16 &&
        value_scales.dtype() == DataType::kFloat16;
    if (!valid_dtype) {
      return false;
    }
    const bool same_device = key.device() == value.device() &&
                             key.device() == slot_mapping.device() &&
                             key.device() == key_cache.device() &&
                             key.device() == value_cache.device() &&
                             key.device() == key_scales.device() &&
                             key.device() == value_scales.device();
    if (!same_device) {
      return false;
    }
    const std::size_t num_tokens = slot_mapping.size(0);
    const std::size_t num_kv_heads = key.size(1);
    const std::size_t head_dim = key.size(2);
    const std::size_t num_blocks = key_cache.size(0);
    const std::size_t block_size = key_cache.size(1);
    return slot_mapping.stride(0) == 1 && num_tokens <= key.size(0) &&
           num_tokens <= value.size(0) && num_kv_heads > 0 && head_dim > 0 &&
           value.size(1) == num_kv_heads && value.size(2) == head_dim &&
           num_blocks > 0 && block_size > 0 &&
           key_cache.shape() == value_cache.shape() &&
           key_cache.size(2) == num_kv_heads && key_cache.size(3) == head_dim &&
           key_scales.shape() == value_scales.shape() &&
           key_scales.size(0) == num_blocks &&
           key_scales.size(1) == block_size &&
           key_scales.size(2) == num_kv_heads && key.stride(2) == 1 &&
           value.stride(2) == 1 && key_cache.stride(3) == 1 &&
           value_cache.stride(3) == 1 && key_scales.IsContiguous() &&
           value_scales.IsContiguous() && !key_cache.HasBroadcastDim() &&
           !value_cache.HasBroadcastDim() && !key_scales.HasBroadcastDim() &&
           !value_scales.HasBroadcastDim();
  }

  ReshapeAndCacheInt8(const Tensor key, const Tensor value,
                      const Tensor slot_mapping, Tensor key_cache,
                      Tensor value_cache, Tensor key_scales,
                      Tensor value_scales)
      : dtype_{key.dtype()},
        num_tokens_{slot_mapping.size(0)},
        num_kv_heads_{key.size(1)},
        head_dim_{key.size(2)},
        block_size_{key_cache.size(1)},
        key_token_stride_{key.stride(0)},
        value_token_stride_{value.stride(0)},
        key_head_stride_{key.stride(1)},
        value_head_stride_{value.stride(1)},
        key_cache_block_stride_{key_cache.stride(0)},
        value_cache_block_stride_{value_cache.stride(0)},
        key_cache_slot_stride_{key_cache.stride(1)},
        value_cache_slot_stride_{value_cache.stride(1)},
        key_cache_head_stride_{key_cache.stride(2)},
        value_cache_head_stride_{value_cache.stride(2)},
        key_scales_block_stride_{key_scales.stride(0)},
        value_scales_block_stride_{value_scales.stride(0)},
        key_scales_slot_stride_{key_scales.stride(1)},
        value_scales_slot_stride_{value_scales.stride(1)},
        key_scales_head_stride_{key_scales.stride(2)},
        value_scales_head_stride_{value_scales.stride(2)} {
    assert(supports(key, value, slot_mapping, key_cache, value_cache,
                    key_scales, value_scales) &&
           "`ReshapeAndCacheInt8` invalid tensor metadata or dtypes");
  }

  virtual void operator()(const Tensor key, const Tensor value,
                          const Tensor slot_mapping, Tensor key_cache,
                          Tensor value_cache, Tensor key_scales,
                          Tensor value_scales) const = 0;

 protected:
  DataType dtype_;

  std::size_t num_tokens_{0};
  std::size_t num_kv_heads_{0};
  std::size_t head_dim_{0};
  std::size_t block_size_{0};

  Tensor::Stride key_token_stride_{0};
  Tensor::Stride value_token_stride_{0};
  Tensor::Stride key_head_stride_{0};
  Tensor::Stride value_head_stride_{0};

  Tensor::Stride key_cache_block_stride_{0};
  Tensor::Stride value_cache_block_stride_{0};
  Tensor::Stride key_cache_slot_stride_{0};
  Tensor::Stride value_cache_slot_stride_{0};
  Tensor::Stride key_cache_head_stride_{0};
  Tensor::Stride value_cache_head_stride_{0};

  Tensor::Stride key_scales_block_stride_{0};
  Tensor::Stride value_scales_block_stride_{0};
  Tensor::Stride key_scales_slot_stride_{0};
  Tensor::Stride value_scales_slot_stride_{0};
  Tensor::Stride key_scales_head_stride_{0};
  Tensor::Stride value_scales_head_stride_{0};
};

}  // namespace infini::ops

#endif
