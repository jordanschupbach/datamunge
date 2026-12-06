/// @file feature_schema.cpp
/// @brief Adapt the native constant-feature rule to Tensor storage and autograd.

#include "datamunge/nn/feature_schema.hpp"

#include <datamunge/nn/feature_schema.h>

#include <datamunge/base/bridge.hpp>

namespace datamunge::nn {

/// @brief Private Tensor layout adapter for the constant feature.
namespace {

/// @brief Borrow the input geometry, retaining rank zero for an undefined input.
datamunge_nn_TensorLayout matrix_layout(const Tensor& x) {
  if (!x.defined())
    return {};
  return {
      x.shape().data(),
      x.strides().data(),
      x.shape().size(),
      x.offset(),
      x.impl()->storage->nbytes,
      static_cast<datamunge_nn_DType>(x.dtype())};
}

} // namespace

ConstantFeature::ConstantFeature(std::int64_t column, double value) {
  datamunge_nn_ConstantFeature validated;
  base::check(datamunge_nn_constant_feature_init(column, value, &validated));
  column_ = validated.column;
  value_  = validated.value;
}

std::vector<std::int64_t> ConstantFeature::valid_rows(const Tensor& x) const {
  const datamunge_nn_ConstantFeature feature{column_, value_};
  const auto                         layout = matrix_layout(x);
  if (x.defined() && x.device().backend != compute::Backend::CPU) {
    datamunge_nn_FeatureProjection plan;
    base::check(datamunge_nn_constant_feature_plan(feature, layout, &plan));
  }
  const auto*   data  = x.defined() ? x.impl()->storage->bytes.host_data() : nullptr;
  std::int64_t* rows  = nullptr;
  std::size_t   count = 0;
  base::check(datamunge_nn_constant_feature_rows(feature, data, layout, &rows, &count));
  const base::CBuffer<std::int64_t> owner(rows);
  if (!count)
    return {};
  return {rows, rows + count};
}

Tensor ConstantFeature::project(const Tensor& x) const {
  datamunge_nn_FeatureProjection plan{};
  base::check(datamunge_nn_constant_feature_plan({column_, value_}, matrix_layout(x), &plan));
  std::vector<Tensor> columns;
  columns.reserve(plan.count);
  for (std::size_t i = 0; i < plan.count; ++i) {
    const auto& slice  = plan.slices[i];
    auto        source = slice_axis(x, 1, slice.begin, slice.end);
    columns.push_back(slice.constant ? full_like(source, value_) : std::move(source));
  }
  return concat(columns, 1);
}

} // namespace datamunge::nn
