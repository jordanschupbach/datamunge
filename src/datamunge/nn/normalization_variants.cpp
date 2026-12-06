/// @file normalization_variants.cpp
/// @brief Tensor and parameter-store adapters to native normalization formulas.

#include "datamunge/nn/normalization_variants.hpp"

#include <datamunge/nn/normalization_variants.h>

#include <array>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <utility>

namespace datamunge::nn {

namespace detail {

/// @brief Average over the sorted and validated axes prepared by the native formula.
Tensor mean_normalized(const Tensor& x, const Axes& axes, bool keepdims);

}  // namespace detail

/// @brief Tensor primitives and workspace private to the normalization adapters.
namespace {

/// @brief Provide the requested operations while preserving Tensor recording and dispatch.
struct NormalizationWorkspace {
  std::array<Tensor, DATAMUNGE_NN_NV_SLOTS> slots{};        ///< Formula operands and results.
  const Axes*                               axes = nullptr; ///< Caller-selected normalization axes.
  Axes               leading{};       ///< Cached leading axes for weight standardization.
  ParameterStore*    store = nullptr; ///< Store for learned normalization parameters.
  const std::string* name  = nullptr; ///< Parameter name prefix for the store.

  /// @brief Evaluate a native primitive against the existing Tensor and parameter-store API.
  Tensor evaluate(const datamunge_nn_NormalizationStep& step) {
    const Tensor& a = slots[step.a];
    const Tensor& b = slots[step.b];
    switch (step.op) {
      case DATAMUNGE_NN_NV_FLOAT:
        return cast(a, to_floating(a.dtype()));
      case DATAMUNGE_NN_NV_MEAN:
        return mean(a, *axes, true);
      case DATAMUNGE_NN_NV_MEAN_ALL:
        return mean(a);
      case DATAMUNGE_NN_NV_MEAN_LEADING:
        if (leading.empty()) {
          const auto rank = slots[DATAMUNGE_NN_NV_INPUT].shape().size();
          leading.resize(rank - 1);
          base::check(datamunge_nn_weight_standardize_axes(rank, leading.data()));
        }
        return detail::mean_normalized(a, leading, true);
      case DATAMUNGE_NN_NV_SUM_LAST:
        return sum(a, {-1}, true);
      case DATAMUNGE_NN_NV_SQUARED_DIFF:
        return squared_difference(a, b);
      case DATAMUNGE_NN_NV_ADD_SCALAR:
        return add(a, step.number);
      case DATAMUNGE_NN_NV_ADD:
        return add(a, b);
      case DATAMUNGE_NN_NV_SUB:
        return sub(a, b);
      case DATAMUNGE_NN_NV_MUL:
        return mul(a, b);
      case DATAMUNGE_NN_NV_DIV:
        return div(a, b);
      case DATAMUNGE_NN_NV_DIV_SCALAR:
        return div(a, step.number);
      case DATAMUNGE_NN_NV_SQRT:
        return sqrt(a);
      case DATAMUNGE_NN_NV_RSQRT:
        return rsqrt(a);
      case DATAMUNGE_NN_NV_TANH:
        return tanh(a);
      case DATAMUNGE_NN_NV_OUTER:
        return outer(a, b);
      case DATAMUNGE_NN_NV_EYE:
        return eye(step.extent, a.dtype());
      case DATAMUNGE_NN_NV_ONES:
        return ones({step.extent}, a.dtype());
      case DATAMUNGE_NN_NV_GAIN:
        return store->get(*name + "/g", {step.extent}, init::constant(step.number));
      case DATAMUNGE_NN_NV_ALPHA:
        return store->get(*name + "/alpha", {step.extent}, init::constant(step.number));
      case DATAMUNGE_NN_NV_GAMMA:
        return store->get(*name + "/gamma", {step.extent}, init::ones());
      case DATAMUNGE_NN_NV_BETA:
        return store->get(*name + "/beta", {step.extent}, init::zeros());
    }
    throw std::logic_error("normalization: unexpected primitive");
  }

  /// @brief Return exceptions as statuses while the C formula advances through the workspace.
  static datamunge_status apply(void* user, const datamunge_nn_NormalizationStep* step) {
    return base::guard([&] {
      auto& workspace            = *static_cast<NormalizationWorkspace*>(user);
      workspace.slots[step->dst] = workspace.evaluate(*step);
    });
  }
};

/// @brief Run the native formula and transfer its result to the Tensor caller.
Tensor run_variant(
    datamunge_nn_NormalizationVariant kind,
    const Tensor&                     x,
    double                            number,
    const Axes*                       axes   = nullptr,
    bool                              center = true,
    ParameterStore*                   store  = nullptr,
    const std::string*                name   = nullptr) {
  datamunge_nn_ShapeSpan input{};
  if (kind != DATAMUNGE_NN_NORMALIZE) {
    const Shape& shape = x.shape();
    input              = {shape.data(), shape.size()};
  }
  NormalizationWorkspace work{.slots = {x}, .axes = axes, .store = store, .name = name};
  base::check(datamunge_nn_normalization_formula(
      kind, input, axes ? axes->size() : 0, center, number, NormalizationWorkspace::apply, &work));
  return std::move(work.slots[DATAMUNGE_NN_NV_RESULT]);
}

} // namespace

Tensor normalize(const Tensor& x, const Axes& axes, bool center, double eps) {
  return run_variant(DATAMUNGE_NN_NORMALIZE, x, eps, &axes, center);
}

Tensor layer_norm_jacobian(const Tensor& x, double eps) {
  return run_variant(DATAMUNGE_NN_LAYER_JACOBIAN, x, eps);
}

Tensor rms_norm_jacobian(const Tensor& x, double eps) {
  return run_variant(DATAMUNGE_NN_RMS_JACOBIAN, x, eps);
}

Tensor scale_norm(ParameterStore& store, const std::string& name, const Tensor& x, double eps) {
  return run_variant(DATAMUNGE_NN_SCALE_NORM, x, eps, nullptr, false, &store, &name);
}

Tensor
dynamic_tanh(ParameterStore& store, const std::string& name, const Tensor& x, double alpha0) {
  return run_variant(DATAMUNGE_NN_DYNAMIC_TANH, x, alpha0, nullptr, false, &store, &name);
}

Tensor weight_standardize(const Tensor& w, double eps) {
  return run_variant(DATAMUNGE_NN_WEIGHT_STANDARDIZE, w, eps);
}

} // namespace datamunge::nn
