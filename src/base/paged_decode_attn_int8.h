#ifndef INFINI_OPS_BASE_PAGED_DECODE_ATTN_INT8_H_
#define INFINI_OPS_BASE_PAGED_DECODE_ATTN_INT8_H_

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Fused on-the-fly INT8 dequantization + Online Softmax Paged Decode Attention.
// Never materializes FP16/BF16 KV buffers in HBM.
class PagedDecodeAttnInt8 : public Operator<PagedDecodeAttnInt8> {
 public:
  static bool supports(const Tensor& query, const Tensor& key_cache,
                       const Tensor& value_cache, const Tensor& key_scales,
                       const Tensor& value_scales, const Tensor& block_tables,
                       const Tensor& context_lens, double scale,
                       const Tensor& output) {
    if (query.ndim() != 3 || output.ndim() != 3 || key_cache.ndim() != 4 ||
        value_cache.ndim() != 4 || key_scales.ndim() != 3 ||
        value_scales.ndim() != 3 || block_tables.ndim() != 2 ||
        context_lens.ndim() != 1) {
      return false;
    }
    const bool valid_dtype =
        (query.dtype() == DataType::kFloat16 ||
         query.dtype() == DataType::kBFloat16) &&
        output.dtype() == query.dtype() &&
        key_cache.dtype() == DataType::kInt8 &&
        value_cache.dtype() == DataType::kInt8 &&
        key_scales.dtype() == DataType::kFloat16 &&
        value_scales.dtype() == DataType::kFloat16 &&
        block_tables.dtype() == DataType::kInt32 &&
        context_lens.dtype() == DataType::kInt32;
    if (!valid_dtype || !std::isfinite(scale)) {
      return false;
    }
    const bool same_device = query.device() == key_cache.device() &&
                             query.device() == value_cache.device() &&
                             query.device() == key_scales.device() &&
                             query.device() == value_scales.device() &&
                             query.device() == block_tables.device() &&
                             query.device() == context_lens.device() &&
                             query.device() == output.device();
    if (!same_device) {
      return false;
    }
    const std::size_t batch_size = query.size(0);
    const std::size_t num_q_heads = query.size(1);
    const std::size_t head_dim = query.size(2);
    const std::size_t num_blocks = key_cache.size(0);
    const std::size_t block_size = key_cache.size(1);
    const std::size_t num_kv_heads = key_cache.size(2);
    return output.shape() == query.shape() &&
           key_cache.shape() == value_cache.shape() &&
           key_scales.shape() == value_scales.shape() &&
           (head_dim == 64 || head_dim == 128) && num_q_heads > 0 &&
           num_kv_heads > 0 && (num_q_heads % num_kv_heads == 0) &&
           num_blocks > 0 && block_size > 0 &&
           key_cache.size(3) == head_dim &&
           key_scales.size(0) == num_blocks &&
           key_scales.size(1) == block_size &&
           key_scales.size(2) == num_kv_heads &&
           block_tables.size(0) == batch_size &&
           context_lens.size(0) == batch_size && query.stride(2) == 1 &&
           output.stride(2) == 1 && key_cache.stride(3) == 1 &&
           value_cache.stride(3) == 1 && key_scales.IsContiguous() &&
           value_scales.IsContiguous() && block_tables.IsContiguous() &&
           context_lens.IsContiguous() && !output.HasBroadcastDim();
  }

  PagedDecodeAttnInt8(const Tensor query, const Tensor key_cache,
                      const Tensor value_cache, const Tensor key_scales,
                      const Tensor value_scales, const Tensor block_tables,
                      const Tensor context_lens, const double scale,
                      Tensor output)
      : dtype_{query.dtype()},
        scale_{static_cast<float>(scale)},
        batch_size_{query.size(0)},
        num_q_heads_{query.size(1)},
        num_kv_heads_{key_cache.size(2)},
        head_dim_{query.size(2)},
        block_size_{key_cache.size(1)},
        max_num_blocks_per_seq_{block_tables.size(1)},
        q_batch_stride_{query.stride(0)},
        q_head_stride_{query.stride(1)},
        out_batch_stride_{output.stride(0)},
        out_head_stride_{output.stride(1)},
        k_cache_block_stride_{key_cache.stride(0)},
        k_cache_slot_stride_{key_cache.stride(1)},
        k_cache_head_stride_{key_cache.stride(2)},
        v_cache_block_stride_{value_cache.stride(0)},
        v_cache_slot_stride_{value_cache.stride(1)},
        v_cache_head_stride_{value_cache.stride(2)},
        k_scales_block_stride_{key_scales.stride(0)},
        k_scales_slot_stride_{key_scales.stride(1)},
        k_scales_head_stride_{key_scales.stride(2)},
        v_scales_block_stride_{value_scales.stride(0)},
        v_scales_slot_stride_{value_scales.stride(1)},
        v_scales_head_stride_{value_scales.stride(2)},
        block_table_batch_stride_{block_tables.stride(0)} {
    assert(supports(query, key_cache, value_cache, key_scales, value_scales,
                    block_tables, context_lens, scale, output) &&
           "`PagedDecodeAttnInt8` invalid tensor metadata or dtypes");
  }

  virtual void operator()(const Tensor query, const Tensor key_cache,
                          const Tensor value_cache, const Tensor key_scales,
                          const Tensor value_scales, const Tensor block_tables,
                          const Tensor context_lens, const double scale,
                          Tensor output) const = 0;

 protected:
  DataType dtype_;
  float scale_{1.0f};

  std::size_t batch_size_{0};
  std::size_t num_q_heads_{0};
  std::size_t num_kv_heads_{0};
  std::size_t head_dim_{0};
  std::size_t block_size_{0};
  std::size_t max_num_blocks_per_seq_{0};

  Tensor::Stride q_batch_stride_{0};
  Tensor::Stride q_head_stride_{0};
  Tensor::Stride out_batch_stride_{0};
  Tensor::Stride out_head_stride_{0};

  Tensor::Stride k_cache_block_stride_{0};
  Tensor::Stride k_cache_slot_stride_{0};
  Tensor::Stride k_cache_head_stride_{0};
  Tensor::Stride v_cache_block_stride_{0};
  Tensor::Stride v_cache_slot_stride_{0};
  Tensor::Stride v_cache_head_stride_{0};

  Tensor::Stride k_scales_block_stride_{0};
  Tensor::Stride k_scales_slot_stride_{0};
  Tensor::Stride k_scales_head_stride_{0};
  Tensor::Stride v_scales_block_stride_{0};
  Tensor::Stride v_scales_slot_stride_{0};
  Tensor::Stride v_scales_head_stride_{0};

  Tensor::Stride block_table_batch_stride_{0};
};

}  // namespace infini::ops

#endif
