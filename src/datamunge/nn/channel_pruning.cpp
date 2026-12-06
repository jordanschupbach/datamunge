/// @file channel_pruning.cpp
/// @brief Record gathers after native convolution channel selection.

#include "datamunge/nn/channel_pruning.hpp"

#include <datamunge/nn/channel_pruning.h>

#include <datamunge/base/bridge.hpp>

namespace datamunge::nn {

/// @brief Private adapters for channel selection.
namespace {

/// @brief Borrow a CPU tensor view for native ranking.
datamunge_nn_PruneInput pruning_view(const Tensor& input) {
  if (!input.defined() || input.device().backend != compute::Backend::CPU)
    return {};
  const auto& storage = *input.impl()->storage;
  return {
      storage.bytes.host_data(),
      {input.shape().data(),
       input.strides().data(),
       input.shape().size(),
       input.offset(),
       storage.nbytes,
       static_cast<datamunge_nn_DType>(input.dtype())}};
}

} // namespace

PrunedConvChannels prune_conv_channels(
    const Tensor& first,
    const Tensor& bias,
    const Tensor& second,
    std::int64_t  keep) {
  std::int32_t* indices = nullptr;
  base::check(datamunge_nn_prune_conv_channels(
      pruning_view(first), pruning_view(bias), pruning_view(second), keep, &indices));
  const base::CBuffer<std::int32_t> owner(indices);
  Tensor                            kept = empty({keep}, DType::Int32);
  std::copy_n(indices, keep, kept.data_ptr<std::int32_t>());
  return {gather(first, kept, 3), gather(bias, kept), gather(second, kept, 2), kept};
}

} // namespace datamunge::nn
