/// @file rbf.cpp
/// @brief Tensor and autograd adapter for the native Gaussian feature computation.
#include <array>
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/ops.hpp>
#include <datamunge/nn/rbf.hpp>
#include <stdexcept>
#include <utility>

/// @brief Canonical differentiable tensor computations.
namespace datamunge::nn {

/// @brief Helpers private to the tensor adapter.
namespace {

/// @brief Borrow shape and representation metadata without calling methods on undefined tensors.
datamunge_nn_RbfInput metadata(const Tensor& tensor) {
  if (!tensor.defined())
    return {};
  const auto& shape = tensor.shape();
  return {shape.data(), shape.size(), int(tensor.dtype()), int(tensor.device().backend)};
}

/// @brief Tensor values in the native workspace, owned for the duration of the call.
using Workspace = std::array<Tensor, DATAMUNGE_NN_RBF_SLOTS>;

/// @brief Execute one tensor primitive with its existing autograd semantics.
Tensor evaluate(const Workspace& slots, const datamunge_nn_RbfStep& step) {
  const auto& x = slots[step.input];
  switch (step.op) {
    case DATAMUNGE_NN_RBF_RESHAPE:
      return x.reshape({step.shape[0], step.shape[1], step.shape[2]});
    case DATAMUNGE_NN_RBF_SUBTRACT:
      return x - slots[step.other];
    case DATAMUNGE_NN_RBF_DIVIDE:
      return x / step.scalar;
    case DATAMUNGE_NN_RBF_SQUARE:
      return square(x);
    case DATAMUNGE_NN_RBF_SUM_LAST:
      return sum(x, {2});
    case DATAMUNGE_NN_RBF_SCALE:
      return x * step.scalar;
    case DATAMUNGE_NN_RBF_EXP:
      return exp(x);
  }
  throw std::logic_error("rbf_features: unrecognized tensor primitive");
}

} // namespace

Tensor
rbf_features(const Tensor& input, const Tensor& centers, double width, std::size_t max_elements) {
  Workspace                     slots{input, centers};
  const datamunge_nn_RbfBackend backend = {
      .user = &slots,
      .finite =
          [](void* user, std::size_t slot, bool* out) {
            return base::guard([&] {
              const auto& state = *static_cast<const Workspace*>(user);
              *out              = all(is_finite(state[slot])).item<bool>();
            });
          },
      .apply =
          [](void* user, const datamunge_nn_RbfStep* step) {
            return base::guard([&] {
              auto& state       = *static_cast<Workspace*>(user);
              state[step->dest] = evaluate(state, *step);
            });
          },
      .discard = [](void*       user,
                    std::size_t slot) { (*static_cast<Workspace*>(user))[slot] = Tensor{}; }};
  std::size_t result;
  base::check(datamunge_nn_rbf_features(
      metadata(input), metadata(centers), width, max_elements, &backend, &result));
  return std::move(slots[result]);
}

} // namespace datamunge::nn
