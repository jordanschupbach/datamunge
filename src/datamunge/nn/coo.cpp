/// @file coo.cpp
/// @brief Adapt the native COO formula to the existing Tensor operations.

#include "datamunge/nn/coo.hpp"

#include <datamunge/nn/coo.h>

#include <datamunge/base/bridge.hpp>

namespace datamunge::nn {

/// @brief Private adapters for sparse Tensor primitives.
namespace {

/// @brief Borrow the shape and dtype without accessing undefined storage.
datamunge_nn_FormulaLayout layout(const Tensor& tensor) {
  if (!tensor.defined())
    return {{nullptr, 0}, -1};
  return {{tensor.shape().data(), tensor.shape().size()}, static_cast<int>(tensor.dtype())};
}

/// @brief Borrow the coordinate layout, and pass storage only for CPU views.
datamunge_nn_CooProblem problem(
    const Tensor&               coordinates,
    const Tensor&               weights,
    std::array<std::int64_t, 2> dimensions,
    const Tensor&               features,
    bool                        transpose) {
  datamunge_nn_CooProblem view{};
  if (coordinates.defined()) {
    const auto& storage      = *coordinates.impl()->storage;
    view.coordinates_defined = true;
    view.coordinates_cpu     = coordinates.device().backend == compute::Backend::CPU;
    view.coordinates         = view.coordinates_cpu ? storage.bytes.host_data() : nullptr;
    view.coordinate_layout   = {
        coordinates.shape().data(),
        coordinates.strides().data(),
        coordinates.shape().size(),
        coordinates.offset(),
        storage.nbytes,
        static_cast<datamunge_nn_DType>(coordinates.dtype())};
  }
  view.weights   = layout(weights);
  view.features  = layout(features);
  view.rows      = dimensions[0];
  view.columns   = dimensions[1];
  view.transpose = transpose;
  return view;
}

/// @brief Hold COO inputs and results of the recorded primitives.
struct Workspace {
  const Tensor& coordinates; ///< Original index pairs.
  const Tensor& weights;     ///< Entry values.
  const Tensor& features;    ///< Dense source features.
  Tensor        source;      ///< Source indices.
  Tensor        receiver;    ///< Receiver indices.
  Tensor        messages;    ///< Gathered and then weighted features.
  Tensor        scale;       ///< Broadcastable weight column.
  Tensor        result;      ///< Initialized and then accumulated output.

  /// @brief Execute one native primitive through the Tensor API.
  static datamunge_status
  apply(void* user, datamunge_nn_CooOp op, std::int64_t first, std::int64_t second) {
    return base::guard([&] {
      auto& w = *static_cast<Workspace*>(user);
      switch (op) {
        case DATAMUNGE_NN_COO_SELECT_SOURCE:
          w.source = select(w.coordinates, 1, first);
          break;
        case DATAMUNGE_NN_COO_SELECT_RECEIVER:
          w.receiver = select(w.coordinates, 1, first);
          break;
        case DATAMUNGE_NN_COO_GATHER:
          w.messages = gather(w.features, w.source);
          break;
        case DATAMUNGE_NN_COO_EXPAND_WEIGHTS:
          w.scale = expand_dims(w.weights, 1);
          break;
        case DATAMUNGE_NN_COO_SCALE_MESSAGES:
          w.messages = mul(w.messages, w.scale);
          break;
        case DATAMUNGE_NN_COO_ZEROS:
          w.result = zeros({first, second}, w.features.dtype(), w.features.context());
          break;
        case DATAMUNGE_NN_COO_ACCUMULATE:
          w.result = index_add(w.result, 0, w.receiver, w.messages);
          break;
      }
    });
  }
};

} // namespace

Tensor coo_matmul(
    const Tensor&               coordinates,
    const Tensor&               weights,
    std::array<std::int64_t, 2> dimensions,
    const Tensor&               features,
    bool                        transpose) {
  const auto input = problem(coordinates, weights, dimensions, features, transpose);
  Workspace  workspace{coordinates, weights, features, {}, {}, {}, {}, {}};
  const datamunge_nn_CooBackend backend{&workspace, Workspace::apply};
  base::check(datamunge_nn_coo_matmul(&input, &backend));
  return std::move(workspace.result);
}

} // namespace datamunge::nn
