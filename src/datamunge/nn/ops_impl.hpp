#pragma once

/// @file ops_impl.hpp
/// @brief Bridge native tensor formulas to Tensor primitive recording.

#include <datamunge/nn/ops.h>

#include <array>
#include <datamunge/base/bridge.hpp>
#include <span>

#include "datamunge/nn/ops.hpp"

namespace datamunge::nn::detail {

/// @brief Borrow the input tensors and own the writable slots of a native formula.
class FormulaWorkspace {
 public:
  /// @brief Borrow inputs for the duration of the native call.
  explicit FormulaWorkspace(std::span<const Tensor> inputs) : inputs_(inputs) {}

  /// @brief Expose synchronous primitives to the native formula.
  datamunge_nn_FormulaBackend backend() { return {this, layout, apply}; }

  /// @brief Move the recorded result after checking the native status.
  Tensor finish(datamunge_status status) {
    base::check(status);
    return std::move(slots_[DATAMUNGE_NN_FORMULA_RESULT]);
  }

  /// @brief Read a scratch slot or a borrowed input by its formula index.
  const Tensor& operand(std::size_t slot) const {
    if (slot < slots_.size())
      return slots_[slot];
    return inputs_[slot - slots_.size()];
  }

  /// @brief Store a result from a primitive supplied by a specialized backend.
  void store(std::size_t slot, Tensor value) { slots_[slot] = std::move(value); }

 private:
  std::span<const Tensor>                        inputs_; ///< Borrowed input sequence.
  std::array<Tensor, DATAMUNGE_NN_FORMULA_INPUT> slots_;  ///< Writable result and scratch slots.

  /// @brief Report layout or an undefined input without consulting its device.
  static datamunge_status layout(void* raw, std::size_t input, datamunge_nn_FormulaLayout* out) {
    return base::guard([&] {
      const auto& tensor = static_cast<FormulaWorkspace*>(raw)->operand(input);
      *out               = {{nullptr, 0}, -1};
      if (tensor.defined())
        *out = {{tensor.shape().data(), tensor.shape().size()}, static_cast<int>(tensor.dtype())};
    });
  }

  /// @brief Execute one native step through the existing device and autograd dispatch.
  static datamunge_status apply(void* raw, const datamunge_nn_FormulaStep* step) {
    return base::guard([&] {
      auto&       self   = *static_cast<FormulaWorkspace*>(raw);
      auto&       output = self.slots_[step->dest];
      const auto& a      = self.operand(step->lhs);
      const auto& b      = self.operand(step->rhs);
      switch (step->op) {
        case DATAMUNGE_NN_FORMULA_ADD:
          output = add(a, b);
          break;
        case DATAMUNGE_NN_FORMULA_SUBTRACT:
          output = sub(a, b);
          break;
        case DATAMUNGE_NN_FORMULA_SUB_SCALAR:
          output = sub(a, step->scalar);
          break;
        case DATAMUNGE_NN_FORMULA_SCALE_LEFT:
          output = step->scalar * a;
          break;
        case DATAMUNGE_NN_FORMULA_SCALE_RIGHT:
          output = mul(a, step->scalar);
          break;
        case DATAMUNGE_NN_FORMULA_MATMUL:
          output = matmul(a, b);
          break;
        case DATAMUNGE_NN_FORMULA_SQUARE:
          output = square(a);
          break;
        case DATAMUNGE_NN_FORMULA_SUM_LAST_KEEP:
          output = sum(a, {-1}, true);
          break;
        case DATAMUNGE_NN_FORMULA_CLIP_UNIT:
          output = clip(a, 0.0, 1.0);
          break;
        case DATAMUNGE_NN_FORMULA_ZEROS_LIKE:
          output = zeros_like(a);
          break;
        case DATAMUNGE_NN_FORMULA_FULL_LIKE:
          output = full_like(a, step->scalar);
          break;
        case DATAMUNGE_NN_FORMULA_MATMUL_NT:
          output = matmul(a, b, false, true);
          break;
        case DATAMUNGE_NN_FORMULA_TANH:
          output = tanh(a);
          break;
        case DATAMUNGE_NN_FORMULA_EXPAND_LAST:
          output = expand_dims(a, -1);
          break;
        case DATAMUNGE_NN_FORMULA_MULTIPLY:
          output = mul(a, b);
          break;
        case DATAMUNGE_NN_FORMULA_SOFTPLUS:
          output = softplus(a);
          break;
        case DATAMUNGE_NN_FORMULA_MAXIMUM:
          output = maximum(a, b);
          break;
        case DATAMUNGE_NN_FORMULA_MEAN:
          output = mean(a);
          break;
        case DATAMUNGE_NN_FORMULA_EXPAND_AXIS_ONE:
          output = expand_dims(a, 1);
          break;
        case DATAMUNGE_NN_FORMULA_NEGATE:
          output = neg(a);
          break;
        case DATAMUNGE_NN_FORMULA_DETACH:
          output = a.detach();
          break;
        case DATAMUNGE_NN_FORMULA_SUM_LAST:
          output = sum(a, {-1});
          break;
        case DATAMUNGE_NN_FORMULA_SUM_LAST_TWO:
          output = sum(a, {-2, -1});
          break;
        case DATAMUNGE_NN_FORMULA_SOFTMAX:
          output = softmax(a);
          break;
        case DATAMUNGE_NN_FORMULA_LOG_SOFTMAX:
          output = log_softmax(a);
          break;
      }
    });
  }
};

} // namespace datamunge::nn::detail
