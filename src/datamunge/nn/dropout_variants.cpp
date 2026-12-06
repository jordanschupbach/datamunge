/// @file dropout_variants.cpp
/// @brief Tensor allocation, broadcasting and autograd adapters for native dropout plans.

#include <array>
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/dropout_variants.hpp>
#include <datamunge/nn/ops.hpp>

namespace datamunge::nn {
/// @brief Adapts native expressions to the differentiable tensor operations.
namespace {

/// @brief Sample the resolved mask. The existing samplers own the generator and allocation bridge.
Tensor sample(const Tensor& x, const datamunge_nn_DropoutPlan& plan, Generator& generator) {
  const auto  dtype = to_floating(x.dtype());
  const auto& shape = x.shape();
  if (plan.distribution == DATAMUNGE_NN_NORMAL)
    return normal(shape, plan.first, plan.second, generator, dtype);
  if (plan.sharing == DATAMUNGE_NN_DROPOUT_ALL_AXES)
    return bernoulli(shape, plan.first, generator, dtype);
  Shape mask_shape(shape.size());
  base::check(
      datamunge_nn_dropout_mask_shape(&plan, shape.data(), shape.size(), mask_shape.data()));
  return bernoulli(mask_shape, plan.first, generator, dtype);
}

/// @brief Execute one native step, preserving its original autograd operation.
Tensor execute(datamunge_nn_BinaryOp operation, const Tensor& left, const Tensor& right) {
  switch (operation) {
    case DATAMUNGE_NN_ADD:
      return add(left, right);
    case DATAMUNGE_NN_SUBTRACT:
      return sub(left, right);
    case DATAMUNGE_NN_DIVIDE:
      return div(left, right);
    default:
      return mul(left, right);
  }
}

/// @brief Validate one call and adapt its ordered operations to the existing tensor graph.
template<datamunge_nn_DropoutVariant Variant>
Tensor apply(const Tensor& x, double rate, bool training, Generator& generator) {
  const auto rank = x.defined() ? x.dim() : -1;
  if (datamunge_nn_dropout_bypassed(Variant, rate, training, rank))
    return x;
  datamunge_nn_DropoutPlan plan;
  const auto               status = datamunge_nn_dropout_plan(Variant, rate, training, rank, &plan);
  if (status != DATAMUNGE_OK)
    base::check(status);
  std::array<Tensor, DATAMUNGE_NN_DROPOUT_SCALAR> values{x, sample(x, plan, generator)};
  for (std::size_t i = 0; i < plan.size; ++i) {
    const auto   step = plan.steps[i];
    const Tensor left =
        step.left < DATAMUNGE_NN_DROPOUT_SCALAR
            ? values[step.left]
            : scalar_like(
                  plan.scalars[step.left - DATAMUNGE_NN_DROPOUT_SCALAR], values[step.right]);
    const Tensor right =
        step.right < DATAMUNGE_NN_DROPOUT_SCALAR
            ? values[step.right]
            : scalar_like(
                  plan.scalars[step.right - DATAMUNGE_NN_DROPOUT_SCALAR], values[step.left]);
    values[DATAMUNGE_NN_DROPOUT_FIRST_RESULT + i] = execute(step.operation, left, right);
  }
  return values[DATAMUNGE_NN_DROPOUT_FIRST_RESULT + plan.size - 1];
}
} // namespace

Tensor gaussian_dropout(const Tensor& x, double rate, bool training, Generator& gen) {
  return apply<DATAMUNGE_NN_GAUSSIAN_DROPOUT>(x, rate, training, gen);
}

Tensor alpha_dropout(const Tensor& x, double rate, bool training, Generator& gen) {
  return apply<DATAMUNGE_NN_ALPHA_DROPOUT>(x, rate, training, gen);
}

Tensor spatial_dropout(const Tensor& x, double rate, bool training, Generator& gen) {
  return apply<DATAMUNGE_NN_SPATIAL_DROPOUT>(x, rate, training, gen);
}

Tensor drop_path(const Tensor& x, double rate, bool training, Generator& gen) {
  return apply<DATAMUNGE_NN_DROP_PATH>(x, rate, training, gen);
}

} // namespace datamunge::nn
