/// @file attention_variants.cpp
/// @brief Bridge native attention variants to recorded Tensor primitives.

#include "datamunge/nn/attention_variants.hpp"

#include <array>
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/ops.hpp>
#include <datamunge/nn/params.hpp>

#include "attention_variants_impl.h"

namespace datamunge::nn {

/// @brief Private Tensor adapter for attention variants.
namespace {

/// @brief Borrow a Tensor's shape or report an undefined operand to the native validator.
datamunge_nn_ShapeSpan operand_shape(const Tensor& tensor) {
  if (!tensor.defined())
    return {nullptr, SIZE_MAX};
  return {tensor.shape().data(), tensor.shape().size()};
}

/// @brief Preserve the recorded slice used by the original tensor operations.
Tensor narrow(const Tensor& tensor, std::int64_t axis, std::int64_t start, std::int64_t count) {
  const auto rank  = tensor.dim();
  const auto index = static_cast<std::size_t>(axis < 0 ? axis + rank : axis);
  Shape      begin(tensor.shape().size(), 0), size = tensor.shape();
  begin[index] = start;
  size[index]  = count;
  return slice(tensor, begin, size);
}

/// @brief Own temporary Tensor handles and the state needed to draw projection blocks.
struct VariantWorkspace {
  std::array<Tensor, DATAMUNGE_NN_VARIANT_SLOTS> slots{}; ///< Primitive operands and results.
  std::vector<Tensor>                            blocks;  ///< Completed random projection blocks.
  Generator* generator = nullptr;        ///< Borrowed random stream for projection blocks.
  DType      dtype     = DType::Float32; ///< Dtype for projection draws.

  /// @brief Evaluate one native primitive using the Tensor recording API.
  void execute(const datamunge_nn_VariantStep& step) {
    auto&       out = slots[step.dest];
    const auto& a   = slots[step.lhs];
    const auto& b   = slots[step.rhs];
    switch (step.op) {
      case DATAMUNGE_NN_VARIANT_SWAP:
        out = swapaxes(a, step.axis, step.start);
        break;
      case DATAMUNGE_NN_VARIANT_MATMUL:
        out = matmul(a, b);
        break;
      case DATAMUNGE_NN_VARIANT_SUM_KEEP:
        out = sum(a, {step.axis}, true);
        break;
      case DATAMUNGE_NN_VARIANT_SUM:
        out = sum(a, {step.axis});
        break;
      case DATAMUNGE_NN_VARIANT_MUL:
        out = mul(a, b);
        break;
      case DATAMUNGE_NN_VARIANT_DIV:
        out = div(a, b);
        break;
      case DATAMUNGE_NN_VARIANT_SUB:
        out = sub(a, b);
        break;
      case DATAMUNGE_NN_VARIANT_ADD_SCALAR:
        out = add(a, step.number);
        break;
      case DATAMUNGE_NN_VARIANT_SCALE:
        out = mul(a, step.number);
        break;
      case DATAMUNGE_NN_VARIANT_EXPAND:
        out = expand_dims(a, step.axis);
        break;
      case DATAMUNGE_NN_VARIANT_SQUEEZE:
        out = squeeze(a, {step.axis});
        break;
      case DATAMUNGE_NN_VARIANT_CUMSUM:
        out = cumsum(a, step.axis);
        break;
      case DATAMUNGE_NN_VARIANT_NARROW:
        out = narrow(a, step.axis, step.start, step.count);
        break;
      case DATAMUNGE_NN_VARIANT_ELU:
        out = elu(a);
        break;
      case DATAMUNGE_NN_VARIANT_SQUARE:
        out = square(a);
        break;
      case DATAMUNGE_NN_VARIANT_SQRT:
        out = sqrt(a);
        break;
      case DATAMUNGE_NN_VARIANT_EXP:
        out = exp(a);
        break;
      case DATAMUNGE_NN_VARIANT_LOG:
        out = log(a);
        break;
      case DATAMUNGE_NN_VARIANT_NEG:
        out = neg(a);
        break;
      case DATAMUNGE_NN_VARIANT_GREATER:
        out = greater(a, step.number);
        break;
      case DATAMUNGE_NN_VARIANT_WHERE:
        out = where(a, b, step.number);
        break;
      case DATAMUNGE_NN_VARIANT_ORTHOGONAL:
        out = init::orthogonal()({step.count, step.count}, dtype, *generator);
        break;
      case DATAMUNGE_NN_VARIANT_NORMAL:
        out = normal({step.count, step.count}, 0.0, 1.0, *generator, dtype);
        break;
      case DATAMUNGE_NN_VARIANT_SAVE_BLOCK:
        blocks.push_back(a);
        break;
      case DATAMUNGE_NN_VARIANT_JOIN_BLOCKS:
        out = concat(blocks, 0);
        break;
    }
  }

  /// @brief Run a step and translate Tensor errors to C statuses.
  static datamunge_status apply(void* user, const datamunge_nn_VariantStep* step) {
    return base::guard([&] { static_cast<VariantWorkspace*>(user)->execute(*step); });
  }

  /// @brief Borrow this workspace for a synchronous formula.
  datamunge_nn_VariantBackend backend() { return {this, apply}; }

  /// @brief Move the recorded result back to the caller after successful evaluation.
  Tensor result(datamunge_status status) {
    base::check(status);
    return std::move(slots[DATAMUNGE_NN_VARIANT_OUT]);
  }
};

} // namespace

Tensor kernel_attention(
    const Tensor& phi_q,
    const Tensor& phi_k,
    const Tensor& v,
    bool          causal,
    double        eps) {
  VariantWorkspace work{{phi_q, phi_k, v}, {}};
  const auto       backend = work.backend();
  return work.result(datamunge_nn_kernel_attention(
      &backend, operand_shape(phi_q), operand_shape(phi_k), operand_shape(v), causal, eps));
}

Tensor elu_feature_map(const Tensor& x) {
  VariantWorkspace work{{x}, {}};
  const auto       backend = work.backend();
  return work.result(datamunge_nn_elu_feature_map(&backend));
}

Tensor positive_random_features(const Tensor& x, const Tensor& w, double scale) {
  VariantWorkspace work{{x, w}, {}};
  const auto       backend = work.backend();
  return work.result(
      datamunge_nn_positive_random_features(&backend, operand_shape(x), operand_shape(w), scale));
}

Tensor orthogonal_gaussian_projection(std::int64_t m, std::int64_t d, Generator& gen, DType dtype) {
  VariantWorkspace work{{}, {}, &gen, dtype};
  const auto       backend = work.backend();
  return work.result(datamunge_nn_orthogonal_gaussian_projection(&backend, m, d));
}

Tensor local_keep_mask(std::int64_t Tq, std::int64_t Tk, std::int64_t window, bool causal) {
  std::int64_t width;
  base::check(datamunge_nn_local_mask_parameters(Tq, Tk, window, &width));
  auto output = empty({Tq, Tk}, DType::Bool);
  base::check(datamunge_nn_local_keep_mask(
      Tq, Tk, window, causal, Tq && Tk ? output.data_ptr<bool>() : nullptr));
  return output;
}

Tensor attention_entropy(const Tensor& weights) {
  VariantWorkspace work{{weights}, {}};
  const auto       backend = work.backend();
  return work.result(datamunge_nn_attention_entropy(&backend));
}

} // namespace datamunge::nn
