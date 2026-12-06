/// @file losses.cpp
/// @brief C++ tensor workspace and primitive adapters for the native loss formulas.
#include "datamunge/nn/losses.hpp"

#include <array>
#include <stdexcept>
#include <utility>

#include "datamunge/base/bridge.hpp"
#include "datamunge/nn/ops.hpp"

namespace datamunge::nn {

static_assert(static_cast<int>(Reduction::None) == DATAMUNGE_NN_REDUCTION_NONE);
static_assert(static_cast<int>(Reduction::Mean) == DATAMUNGE_NN_REDUCTION_MEAN);
static_assert(static_cast<int>(Reduction::Sum) == DATAMUNGE_NN_REDUCTION_SUM);

/// @brief Tensor backend private to this translation unit.
namespace {

/// @brief Borrow the input tensors and own all temporary results of one call.
struct LossWorkspace {
  std::array<const Tensor*, 4>                    inputs; ///< Borrowed arguments by slot.
  std::array<Tensor, DATAMUNGE_NN_LOSS_SLOTS - 4> temps;  ///< Caller-owned computed slots.

  /// @brief Read a tensor without copying its handle.
  const Tensor& read(std::size_t slot) const {
    return slot < inputs.size() ? *inputs[slot] : temps[slot - inputs.size()];
  }

  /// @brief Dispatch exactly one native-scheduled tensor primitive.
  Tensor apply(datamunge_nn_LossStep step) const {
    const Tensor& a = read(step.a);
    switch (step.op) {
      case DATAMUNGE_NN_LOSS_OP_ADD:
        return add(a, read(step.b));
      case DATAMUNGE_NN_LOSS_OP_SUBTRACT:
        return sub(a, read(step.b));
      case DATAMUNGE_NN_LOSS_OP_MULTIPLY:
        return mul(a, read(step.b));
      case DATAMUNGE_NN_LOSS_OP_DIVIDE:
        return div(a, read(step.b));
      case DATAMUNGE_NN_LOSS_OP_ADD_NUMBER:
        return add(a, step.number);
      case DATAMUNGE_NN_LOSS_OP_SUB_NUMBER:
        return sub(a, step.number);
      case DATAMUNGE_NN_LOSS_OP_NUMBER_SUB:
        return sub(step.number, a);
      case DATAMUNGE_NN_LOSS_OP_SCALE:
        return mul(a, step.number);
      case DATAMUNGE_NN_LOSS_OP_CAST_LIKE:
        return cast(a, to_floating(read(step.b).dtype()));
      case DATAMUNGE_NN_LOSS_OP_ONE_HOT:
        return one_hot(a, step.integer, 1.0, 0.0, to_floating(read(step.b).dtype()));
      case DATAMUNGE_NN_LOSS_OP_LOG_SOFTMAX:
        return log_softmax(a, step.integer);
      case DATAMUNGE_NN_LOSS_OP_SUM_AXIS:
        return sum(a, {step.integer});
      case DATAMUNGE_NN_LOSS_OP_SUM:
        return sum(a);
      case DATAMUNGE_NN_LOSS_OP_MEAN:
        return mean(a);
      case DATAMUNGE_NN_LOSS_OP_NEGATE:
        return neg(a);
      case DATAMUNGE_NN_LOSS_OP_NONNEGATIVE:
        return greater_equal(a, 0.0);
      case DATAMUNGE_NN_LOSS_OP_WHERE:
        return where(a, read(step.b), read(step.c));
      case DATAMUNGE_NN_LOSS_OP_EXP:
        return exp(a);
      case DATAMUNGE_NN_LOSS_OP_LOG1P:
        return log1p(a);
      case DATAMUNGE_NN_LOSS_OP_ABS:
        return abs(a);
      case DATAMUNGE_NN_LOSS_OP_MINIMUM:
        return minimum(a, scalar_like(step.number, a));
      case DATAMUNGE_NN_LOSS_OP_SQUARE:
        return square(a);
      case DATAMUNGE_NN_LOSS_OP_SQUARE_DIFF:
        return squared_difference(a, read(step.b));
      case DATAMUNGE_NN_LOSS_OP_RELU:
        return relu(a);
    }
    throw std::logic_error("loss: unrecognized tensor primitive");
  }
};

/// @brief Evaluate a formula and move its output from the stack workspace.
Tensor evaluate(
    datamunge_nn_Loss            kind,
    Reduction                    reduction,
    std::array<const Tensor*, 4> inputs,
    double                       parameter = 0,
    std::int64_t                 axis      = -1) {
  LossWorkspace                  workspace{inputs, {}};
  const datamunge_nn_LossBackend backend = {
      .user = &workspace,
      .shape =
          [](void* user, std::size_t slot, const std::int64_t** dims, std::size_t* rank) {
            return base::guard([&] {
              const auto& shape = static_cast<const LossWorkspace*>(user)->read(slot).shape();
              *dims             = shape.data();
              *rank             = shape.size();
            });
          },
      .apply =
          [](void* user, std::size_t dest, datamunge_nn_LossStep step) {
            return base::guard([&] {
              auto& state                             = *static_cast<LossWorkspace*>(user);
              state.temps[dest - state.inputs.size()] = state.apply(step);
            });
          },
      .discard =
          [](void* user, std::size_t slot) {
            auto& state                             = *static_cast<LossWorkspace*>(user);
            state.temps[slot - state.inputs.size()] = Tensor{};
          }};

  std::size_t result;
  base::check(
      datamunge_nn_loss(kind, &backend, static_cast<int>(reduction), parameter, axis, &result));
  if (result < inputs.size())
    return *inputs[result];
  return std::move(workspace.temps[result - inputs.size()]);
}

} // namespace

Tensor reduce(const Tensor& loss, Reduction reduction) {
  return evaluate(DATAMUNGE_NN_LOSS_REDUCE, reduction, {&loss});
}

Tensor softmax_cross_entropy(
    const Tensor& logits,
    const Tensor& targets,
    Reduction     reduction,
    double        label_smoothing,
    std::int64_t  axis) {
  return evaluate(DATAMUNGE_NN_LOSS_SOFTMAX, reduction, {&logits, &targets}, label_smoothing, axis);
}

Tensor sparse_softmax_cross_entropy(
    const Tensor& logits,
    const Tensor& labels,
    Reduction     reduction,
    double        label_smoothing) {
  return evaluate(DATAMUNGE_NN_LOSS_SPARSE, reduction, {&logits, &labels}, label_smoothing);
}

Tensor sigmoid_cross_entropy(const Tensor& logits, const Tensor& labels, Reduction reduction) {
  return evaluate(DATAMUNGE_NN_LOSS_SIGMOID, reduction, {&logits, &labels});
}

/// @brief Compute squared errors with the requested reduction.
Tensor mse(const Tensor& prediction, const Tensor& target, Reduction reduction) {
  return evaluate(DATAMUNGE_NN_LOSS_MSE, reduction, {&prediction, &target});
}

/// @brief Compute absolute errors with the requested reduction.
Tensor mae(const Tensor& prediction, const Tensor& target, Reduction reduction) {
  return evaluate(DATAMUNGE_NN_LOSS_MAE, reduction, {&prediction, &target});
}

Tensor huber(const Tensor& error, double delta) {
  return evaluate(DATAMUNGE_NN_LOSS_HUBER, Reduction::None, {&error}, delta);
}

/// @brief Apply Huber to the prediction error and reduce the resulting tensor.
Tensor
huber_loss(const Tensor& prediction, const Tensor& target, double delta, Reduction reduction) {
  return evaluate(DATAMUNGE_NN_LOSS_HUBER_PAIR, reduction, {&prediction, &target}, delta);
}

Tensor kl_gaussian(
    const Tensor& mu_q,
    const Tensor& logvar_q,
    const Tensor& mu_p,
    const Tensor& logvar_p) {
  return evaluate(
      DATAMUNGE_NN_LOSS_KL_GAUSSIAN, Reduction::None, {&mu_q, &logvar_q, &mu_p, &logvar_p});
}

Tensor kl_standard_normal(const Tensor& mu, const Tensor& logvar) {
  return evaluate(DATAMUNGE_NN_LOSS_KL_STANDARD, Reduction::None, {&mu, &logvar});
}

Tensor hinge(const Tensor& scores, const Tensor& labels, Reduction reduction) {
  return evaluate(DATAMUNGE_NN_LOSS_HINGE, reduction, {&scores, &labels});
}

} // namespace datamunge::nn
