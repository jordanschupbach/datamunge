/// @file attention_rollout.cpp
/// @brief Adapt native residual attention rollout to recorded Tensor operations.

#include "datamunge/nn/attention_rollout.hpp"

#include <datamunge/nn/attention_rollout.h>

#include <array>
#include <datamunge/base/bridge.hpp>

namespace datamunge::nn {

/// @brief Private Tensor adapter for rollout.
namespace {

/// @brief Borrow layers and retain the native formula's intermediate and final tensors.
struct RolloutWorkspace {
  const std::vector<Tensor>& layers; ///< Borrowed input sequence.
  AttentionRollout           result; ///< Retained transitions and cumulative maps.
  std::array<Tensor, DATAMUNGE_NN_ROLLOUT_SLOTS> slots; ///< Primitive operands and results.

  /// @brief Load a layer and expose its layout for native validation.
  static datamunge_status
  load(void* user, std::size_t layer, datamunge_nn_AttentionLayout* layout) {
    return base::guard([&] {
      auto& self   = *static_cast<RolloutWorkspace*>(user);
      auto& tensor = self.slots[DATAMUNGE_NN_ROLLOUT_LAYER];
      tensor       = self.layers[layer];
      *layout      = {};
      if (tensor.defined())
        *layout = {
            {tensor.shape().data(), tensor.shape().size()}, static_cast<int>(tensor.dtype())};
    });
  }

  /// @brief Create the shared residual identity.
  static datamunge_status identity(void* user, std::int64_t tokens, int dtype) {
    return base::guard([&] {
      static_cast<RolloutWorkspace*>(user)->slots[DATAMUNGE_NN_ROLLOUT_IDENTITY] =
          eye(tokens, static_cast<DType>(dtype));
    });
  }

  /// @brief Map each primitive to its normal Tensor operation and recording path.
  static datamunge_status apply(
      void*                    user,
      datamunge_nn_RolloutOp   op,
      datamunge_nn_RolloutSlot dest,
      datamunge_nn_RolloutSlot lhs,
      datamunge_nn_RolloutSlot rhs) {
    return base::guard([&] {
      auto&       slots = static_cast<RolloutWorkspace*>(user)->slots;
      const auto& a     = slots[lhs];
      const auto& b     = slots[rhs];
      switch (op) {
        case DATAMUNGE_NN_ROLLOUT_MEAN_HEADS:
          slots[dest] = mean(a, {1});
          break;
        case DATAMUNGE_NN_ROLLOUT_ADD:
          slots[dest] = add(a, b);
          break;
        case DATAMUNGE_NN_ROLLOUT_SUM_KEEP_LAST:
          slots[dest] = sum(a, {-1}, true);
          break;
        case DATAMUNGE_NN_ROLLOUT_DIV:
          slots[dest] = div(a, b);
          break;
        case DATAMUNGE_NN_ROLLOUT_MATMUL:
          slots[dest] = matmul(a, b);
          break;
        case DATAMUNGE_NN_ROLLOUT_COPY:
          slots[dest] = a;
          break;
      }
    });
  }

  /// @brief Retain the current layer's transition and cumulative map.
  static datamunge_status save(void* user, std::size_t) {
    return base::guard([&] {
      auto& self = *static_cast<RolloutWorkspace*>(user);
      self.result.transitions.push_back(self.slots[DATAMUNGE_NN_ROLLOUT_TRANSITION]);
      self.result.cumulative.push_back(self.slots[DATAMUNGE_NN_ROLLOUT_PRODUCT]);
    });
  }
};

} // namespace

AttentionRollout attention_rollout(const std::vector<Tensor>& layers) {
  RolloutWorkspace                  workspace{layers, {}, {}};
  const datamunge_nn_RolloutBackend backend{
      &workspace,
      RolloutWorkspace::load,
      RolloutWorkspace::identity,
      RolloutWorkspace::apply,
      RolloutWorkspace::save};
  base::check(datamunge_nn_attention_rollout(&backend, layers.size()));
  return std::move(workspace.result);
}

} // namespace datamunge::nn
