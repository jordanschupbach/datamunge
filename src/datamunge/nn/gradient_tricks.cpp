/// @file gradient_tricks.cpp
/// @brief Tensor, generator, and autograd-node adapters for the native gradient rules.
#include "datamunge/nn/gradient_tricks.hpp"

#include <array>
#include <stdexcept>
#include <utility>

#include "datamunge/base/bridge.hpp"
#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/ops.hpp"
#include "gradient_tricks_impl.h"

namespace datamunge::nn {

/// @brief Helpers private to the tensor adapter.
namespace {

/// @brief Workspace for one phase, with an optional borrowed generator.
struct Workspace {
  std::array<Tensor, DATAMUNGE_NN_GRADIENT_SLOTS> slots; ///< Input and temporary tensors.
  Generator* generator;                                  ///< Borrowed RNG for stochastic rounding.

  /// @brief Perform an individual tensor or random primitive.
  Tensor evaluate(const datamunge_nn_GradientStep& step) const {
    const auto& a = slots[step.first];
    const auto& b = slots[step.second];
    switch (step.op) {
      case DATAMUNGE_NN_GRAD_OP_STOP:
        return stop_gradient(a);
      case DATAMUNGE_NN_GRAD_OP_DETACH:
        return a.detach();
      case DATAMUNGE_NN_GRAD_OP_FLOOR:
        return floor(a);
      case DATAMUNGE_NN_GRAD_OP_ROUND:
        return round(a);
      case DATAMUNGE_NN_GRAD_OP_CLONE:
        return a.clone();
      case DATAMUNGE_NN_GRAD_OP_UNIFORM:
        return uniform(a.shape(), 0.0, 1.0, *generator, a.dtype());
      case DATAMUNGE_NN_GRAD_OP_LESS:
        return less(a, b);
      case DATAMUNGE_NN_GRAD_OP_CAST_LIKE:
        return cast(a, b.dtype());
      case DATAMUNGE_NN_GRAD_OP_ADD:
        return a + b;
      case DATAMUNGE_NN_GRAD_OP_SUBTRACT:
        return a - b;
      case DATAMUNGE_NN_GRAD_OP_MULTIPLY:
        return mul(a, b);
      case DATAMUNGE_NN_GRAD_OP_DIVIDE:
        return a / step.low;
      case DATAMUNGE_NN_GRAD_OP_MULTIPLY_BY:
        return a * step.low;
      case DATAMUNGE_NN_GRAD_OP_CLIP:
        return clip(a, step.low, step.high);
      case DATAMUNGE_NN_GRAD_OP_GE:
        return greater_equal(a, step.low);
      case DATAMUNGE_NN_GRAD_OP_LE:
        return less_equal(a, step.low);
    }
    throw std::logic_error("gradient trick: unrecognized tensor primitive");
  }
};

/// @brief Prepare a validated native gradient plan and preserve its diagnostic.
datamunge_nn_GradientPlan prepare(
    datamunge_nn_GradientTrick   kind,
    datamunge_nn_GradientOptions options = {}) {
  datamunge_nn_GradientPlan plan;
  base::check(datamunge_nn_gradient_plan_inline(kind, options, &plan));
  return plan;
}

/// @brief Execute a phase in a fresh workspace and transfer the result tensor.
Tensor run(
    const datamunge_nn_GradientPlan& plan,
    bool                             backward,
    const Tensor&                    a,
    const Tensor&                    b         = {},
    Generator*                       generator = nullptr) {
  Workspace                          workspace{{a, b}, generator};
  const datamunge_nn_GradientBackend backend = {
      .user = &workspace,
      .shape =
          [](void* user, std::size_t slot, const std::int64_t** dims, std::size_t* rank) {
            return base::guard([&] {
              const auto& axes = static_cast<const Workspace*>(user)->slots[slot].shape();
              *dims            = axes.data();
              *rank            = axes.size();
            });
          },
      .apply =
          [](void* user, const datamunge_nn_GradientStep* step) {
            return base::guard([&] {
              auto& state             = *static_cast<Workspace*>(user);
              state.slots[step->dest] = state.evaluate(*step);
            });
          },
      .discard = [](void*       user,
                    std::size_t slot) { static_cast<Workspace*>(user)->slots[slot] = Tensor{}; }};
  std::size_t result;
  base::check(datamunge_nn_gradient_run_inline(&plan, backward, &backend, &result));
  return std::move(workspace.slots[result]);
}

/// @brief Register a native rule's forward and backward phases as an autograd node.
Tensor custom(const Tensor& x, datamunge_nn_GradientPlan plan) {
  if (x.defined() && !x.requires_grad()) {
    NoGradGuard guard;
    return run(plan, false, x.detach());
  }
  return apply_function(
             plan.name,
             {x},
             [&plan](const std::vector<Tensor>& in) {
               return std::vector<Tensor>{run(plan, false, in[0])};
             },
             [plan](
                 const std::vector<Tensor>& in,
                 const std::vector<Tensor>&,
                 const std::vector<Tensor>& g) {
               return std::vector<Tensor>{run(plan, true, in[0], g[0])};
             })
      .at(0);
}

} // namespace

Tensor straight_through(const Tensor& x, const Tensor& value) {
  const auto& input_shape = x.shape();
  const auto& value_shape = value.shape();
  base::check(datamunge_nn_gradient_same_shape(
      input_shape.data(), input_shape.size(), value_shape.data(), value_shape.size()));
  return DATAMUNGE_NN_GRADIENT_STRAIGHT_VALUE(add, stop_gradient, sub, x, value);
}

Tensor round_ste(const Tensor& x) {
  // The rounding rule has no parameters. Reuse its recording callbacks.
  static const auto plan = prepare(DATAMUNGE_NN_GRAD_ROUND);
  if (x.defined() && !x.requires_grad())
    return custom(x, plan);
  static const Function function(
      plan.name,
      [](const std::vector<Tensor>& in) { return std::vector<Tensor>{run(plan, false, in[0])}; },
      [](const std::vector<Tensor>& in, const std::vector<Tensor>&, const std::vector<Tensor>& g) {
        return std::vector<Tensor>{run(plan, true, in[0], g[0])};
      });
  return function(x);
}

Tensor stochastic_round_ste(const Tensor& x, Generator& gen) {
  return run(prepare(DATAMUNGE_NN_GRAD_STOCHASTIC), false, x, {}, &gen);
}

Tensor fake_quantize(const Tensor& x, double step, std::int64_t qmin, std::int64_t qmax) {
  return custom(x, prepare(DATAMUNGE_NN_GRAD_QUANTIZE, {step, 0, 0, qmin, qmax}));
}

Tensor gradient_reversal(const Tensor& x, double lambda) {
  return custom(x, prepare(DATAMUNGE_NN_GRAD_REVERSE, {lambda, 0, 0, 0, 0}));
}

Tensor scale_gradient(const Tensor& x, double factor) {
  return custom(x, prepare(DATAMUNGE_NN_GRAD_SCALE, {factor, 0, 0, 0, 0}));
}

Tensor clip_gradient(const Tensor& x, double low, double high) {
  return custom(x, prepare(DATAMUNGE_NN_GRAD_CLIP, {0, low, high, 0, 0}));
}

} // namespace datamunge::nn
