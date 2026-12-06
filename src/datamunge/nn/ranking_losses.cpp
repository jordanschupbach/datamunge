/// @file ranking_losses.cpp
/// @brief Adapt the native ranking algorithms and formulas to Tensor inputs.

#include "datamunge/nn/ranking_losses.hpp"

#include <datamunge/nn/ranking_losses.h>

#include "ops_impl.hpp"

namespace datamunge::nn {

/// @brief Private ranking layout adapters.
namespace {

/// @brief Borrow shape and dtype, preserving an undefined input code.
datamunge_nn_FormulaLayout layout(const Tensor& tensor) {
  if (!tensor.defined())
    return {{nullptr, 0}, -1};
  return {{tensor.shape().data(), tensor.shape().size()}, static_cast<int>(tensor.dtype())};
}

/// @brief Borrow raw CPU storage while retaining geometry for device diagnostics.
datamunge_nn_RankingMatrix matrix(const Tensor& tensor) {
  if (!tensor.defined())
    return {};
  const auto& storage = *tensor.impl()->storage;
  const bool  host    = tensor.device().backend == compute::Backend::CPU;
  return {
      host ? storage.bytes.host_data() : nullptr,
      {tensor.shape().data(),
       tensor.strides().data(),
       tensor.shape().size(),
       tensor.offset(),
       storage.nbytes,
       static_cast<datamunge_nn_DType>(tensor.dtype())},
      host};
}

} // namespace

namespace ranking_detail {

void validate(const Tensor& scores, const Tensor& grades) {
  base::check(datamunge_nn_ranking_validate(layout(scores), layout(grades)));
}

std::vector<std::size_t> order(std::span<const double> values) {
  std::vector<std::int64_t> native(values.size());
  base::check(datamunge_nn_ranking_order(values.data(), values.size(), native.data()));
  return {native.begin(), native.end()};
}

double dcg(
    std::span<const double>      gain,
    std::span<const std::size_t> ranked,
    std::span<const double>      discount) {
  return datamunge_nn_ranking_dcg(gain.data(), ranked.data(), discount.data(), ranked.size());
}

} // namespace ranking_detail

std::pair<double, Tensor> ranking_weights(const Tensor& scores, const Tensor& grades, bool lambda) {
  double  mean   = 0;
  double* values = nullptr;
  base::check(datamunge_nn_ranking_weights(matrix(scores), matrix(grades), lambda, &mean, &values));
  const base::CBuffer<double> owner(values);
  const auto                  docs    = scores.size(1);
  auto                        weights = empty({scores.size(0), docs, docs}, DType::Float64);
  std::copy_n(values, weights.numel(), weights.data_ptr<double>());
  return {mean, weights.to(scores.dtype()).to(scores.context())};
}

Tensor pairwise_ranking_loss(const Tensor& scores, const Tensor& weights) {
  const Tensor             inputs[] = {scores, weights};
  detail::FormulaWorkspace work(inputs);
  const auto               backend = work.backend();
  return work.finish(datamunge_nn_pairwise_ranking_loss(&backend));
}

Tensor listnet_loss(const Tensor& scores, const Tensor& grades) {
  const Tensor             inputs[] = {scores, grades};
  detail::FormulaWorkspace work(inputs);
  const auto               backend = work.backend();
  return work.finish(datamunge_nn_listnet_loss(&backend));
}

} // namespace datamunge::nn
