/// @file segmentation_losses.cpp
/// @brief Connect native segmentation recipes and distances to Tensor storage and recording.

#include "datamunge/nn/segmentation_losses.hpp"

#include <datamunge/nn/segmentation_losses.h>

#include <array>
#include <datamunge/base/bridge.hpp>

namespace datamunge::nn::models {

/// @brief Private adapters for Tensor operations and CPU distance inputs.
namespace {

/// @brief Own temporary Tensor slots during a native segmentation objective.
struct Workspace {
  std::array<Tensor, DATAMUNGE_NN_SEGMENTATION_SLOTS>
      slots; ///< Input handles and primitive results.

  /// @brief Borrow the synchronous callbacks.
  datamunge_nn_SegmentationBackend backend() { return {this, layout, apply, read_scalar}; }

  /// @brief Return a recorded result or propagate a native diagnostic.
  Tensor finish(datamunge_status status) {
    base::check(status);
    return std::move(slots[DATAMUNGE_NN_SEGMENTATION_RESULT]);
  }

  /// @brief Borrow dimensions without dereferencing undefined tensors.
  static datamunge_status layout(void* raw, std::size_t slot, datamunge_nn_FormulaLayout* out) {
    return base::guard([&] {
      const auto& tensor = static_cast<Workspace*>(raw)->slots[slot];
      *out               = {{nullptr, 0}, -1};
      if (tensor.defined())
        *out = {{tensor.shape().data(), tensor.shape().size()}, static_cast<int>(tensor.dtype())};
    });
  }

  /// @brief Read the scalar used by shape validation and class-presence branches.
  static datamunge_status read_scalar(void* raw, std::size_t slot, double* out) {
    return base::guard([&] { *out = static_cast<Workspace*>(raw)->slots[slot].item(); });
  }

  /// @brief Execute one Tensor primitive without passing exceptions through C.
  static datamunge_status apply(void* raw, const datamunge_nn_SegmentationStep* step) {
    return base::guard([&] { static_cast<Workspace*>(raw)->execute(*step); });
  }

  /// @brief Preserve the original tensor operators and their gradient recording.
  void execute(const datamunge_nn_SegmentationStep& step) {
    auto&       out = slots[step.dest];
    const auto& a   = slots[step.a];
    const auto& b   = slots[step.b];
    switch (step.op) {
      case DATAMUNGE_NN_SEGMENTATION_FLATTEN:
        out = a.reshape({-1});
        break;
      case DATAMUNGE_NN_SEGMENTATION_COLUMN:
        out = slice_axis(a.reshape({-1, step.extent}), 1, step.index, step.index + 1).reshape({-1});
        break;
      case DATAMUNGE_NN_SEGMENTATION_GE_NUMBER:
        out = greater_equal(a, step.number);
        break;
      case DATAMUNGE_NN_SEGMENTATION_LE_NUMBER:
        out = less_equal(a, step.number);
        break;
      case DATAMUNGE_NN_SEGMENTATION_LT_NUMBER:
        out = less(a, step.number);
        break;
      case DATAMUNGE_NN_SEGMENTATION_EQ_NUMBER:
        out = equal(a, step.number);
        break;
      case DATAMUNGE_NN_SEGMENTATION_AND:
        out = logical_and(a, b);
        break;
      case DATAMUNGE_NN_SEGMENTATION_ALL:
        out = all(a);
        break;
      case DATAMUNGE_NN_SEGMENTATION_CAST_LIKE:
        out = a.to(b.dtype());
        break;
      case DATAMUNGE_NN_SEGMENTATION_FLOAT_SORT_INPUT:
        out = a.detach().to(DType::Float32);
        break;
      case DATAMUNGE_NN_SEGMENTATION_ADD:
        out = add(a, b);
        break;
      case DATAMUNGE_NN_SEGMENTATION_SUBTRACT:
        out = sub(a, b);
        break;
      case DATAMUNGE_NN_SEGMENTATION_MULTIPLY:
        out = mul(a, b);
        break;
      case DATAMUNGE_NN_SEGMENTATION_DIVIDE:
        out = div(a, b);
        break;
      case DATAMUNGE_NN_SEGMENTATION_ADD_NUMBER:
        out = add(a, step.number);
        break;
      case DATAMUNGE_NN_SEGMENTATION_NUMBER_SUB:
        out = sub(step.number, a);
        break;
      case DATAMUNGE_NN_SEGMENTATION_SCALE_LEFT:
        out = step.number * a;
        break;
      case DATAMUNGE_NN_SEGMENTATION_SCALE_RIGHT:
        out = mul(a, step.number);
        break;
      case DATAMUNGE_NN_SEGMENTATION_DIVIDE_NUMBER:
        out = div(a, step.number);
        break;
      case DATAMUNGE_NN_SEGMENTATION_SUM:
        out = sum(a);
        break;
      case DATAMUNGE_NN_SEGMENTATION_MEAN:
        out = mean(a);
        break;
      case DATAMUNGE_NN_SEGMENTATION_ABS:
        out = abs(a);
        break;
      case DATAMUNGE_NN_SEGMENTATION_SORT_DESC:
        out = argsort(a, true);
        break;
      case DATAMUNGE_NN_SEGMENTATION_GATHER:
        out = gather(a, b);
        break;
      case DATAMUNGE_NN_SEGMENTATION_CUMSUM:
        out = cumsum(a, 0);
        break;
      case DATAMUNGE_NN_SEGMENTATION_FULL:
        out = full({}, step.number, a.dtype());
        break;
      case DATAMUNGE_NN_SEGMENTATION_MAXIMUM:
        out = maximum(a, b);
        break;
      case DATAMUNGE_NN_SEGMENTATION_ZEROS_ONE:
        out = zeros({1}, a.dtype());
        break;
      case DATAMUNGE_NN_SEGMENTATION_PREFIX:
        out = slice_axis(a, 0, 0, step.extent);
        break;
      case DATAMUNGE_NN_SEGMENTATION_CONCAT:
        out = concat({a, b}, 0);
        break;
      case DATAMUNGE_NN_SEGMENTATION_DETACH:
        out = a.detach();
        break;
    }
  }
};

/// @brief Borrow signed geometry and host storage for detached native transforms.
datamunge_nn_SegmentationView distance_view(const Tensor& tensor) {
  if (!tensor.defined()) {
    datamunge_nn_SegmentationView view{};
    view.layout.rank = SIZE_MAX;
    return view;
  }
  const bool  host    = tensor.device().backend == compute::Backend::CPU;
  const auto& storage = *tensor.impl()->storage;
  return {
      host ? storage.bytes.host_data() : nullptr,
      {tensor.shape().data(),
       tensor.strides().data(),
       tensor.shape().size(),
       tensor.offset(),
       storage.nbytes,
       static_cast<datamunge_nn_DType>(tensor.dtype())},
      host};
}

/// @brief Take ownership of a native allocation and copy it to a packed Tensor.
template<class T>
Tensor distance_tensor(T* values, const Shape& shape) {
  const base::CBuffer<T> storage(values);
  if (!values)
    return zeros(shape, dtype_of<T>::value);
  auto output = empty(shape, dtype_of<T>::value);
  std::copy_n(values, output.numel(), output.template data_ptr<T>());
  return output;
}

} // namespace

namespace segmentation_loss_detail {

void Validate(const Tensor& p, const Tensor& y, int classes) {
  Workspace  work{{p, y}};
  const auto backend = work.backend();
  base::check(datamunge_nn_segmentation_validate(&backend, classes));
}

Tensor Column(const Tensor& p, int classes, int c) {
  Workspace  work{{p}};
  const auto backend = work.backend();
  return work.finish(datamunge_nn_segmentation_column(&backend, classes, c));
}

} // namespace segmentation_loss_detail

Tensor SoftTverskyLoss(
    const Tensor& probabilities,
    const Tensor& labels,
    int           classes,
    double        alpha,
    double        beta,
    int           first_class,
    double        epsilon) {
  Workspace  work{{probabilities, labels}};
  const auto backend = work.backend();
  return work.finish(
      datamunge_nn_soft_tversky_loss(&backend, classes, alpha, beta, first_class, epsilon));
}

Tensor SoftDiceLoss(
    const Tensor& probabilities,
    const Tensor& labels,
    int           classes,
    int           first_class,
    double        epsilon) {
  Workspace  work{{probabilities, labels}};
  const auto backend = work.backend();
  return work.finish(datamunge_nn_soft_dice_loss(&backend, classes, first_class, epsilon));
}

Tensor
LovaszSoftmaxLoss(const Tensor& probabilities, const Tensor& labels, int classes, int first_class) {
  Workspace  work{{probabilities, labels}};
  const auto backend = work.backend();
  return work.finish(datamunge_nn_lovasz_softmax_loss(&backend, classes, first_class));
}

Tensor BoundaryLoss(const Tensor& foreground_probabilities, const Tensor& signed_distances) {
  Workspace  work{{foreground_probabilities, signed_distances}};
  const auto backend = work.backend();
  return work.finish(datamunge_nn_boundary_loss(&backend));
}

Tensor SquaredDistance1D(const Tensor& cost) {
  double* values = nullptr;
  base::check(datamunge_nn_segmentation_squared_distance_1d(distance_view(cost), &values));
  return distance_tensor(values, cost.shape());
}

Tensor SquaredDistance2D(const Tensor& seeds) {
  double* values = nullptr;
  base::check(datamunge_nn_segmentation_squared_distance_2d(distance_view(seeds), &values));
  return distance_tensor(values, seeds.shape());
}

Tensor SignedBoundaryDistances(const Tensor& labels, int classes) {
  float* values = nullptr;
  base::check(
      datamunge_nn_segmentation_signed_boundary_distances(distance_view(labels), classes, &values));
  const base::CBuffer<float> storage(values);
  auto                       output =
      empty({labels.size(0), labels.size(1), labels.size(2), classes - 1}, DType::Float32);
  std::copy_n(values, output.numel(), output.data_ptr<float>());
  return output;
}

} // namespace datamunge::nn::models
