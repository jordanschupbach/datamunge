/// @file metrics.cpp
/// @brief C++ count-row ownership, tensor packing and shape adapters for native classification metrics.
#include "datamunge/nn/metrics.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/metrics.h>

#include <stdexcept>

#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/ops.hpp"
#include "metrics_impl.h"

namespace datamunge::nn {

namespace {

using CountRows = std::vector<std::vector<std::uint64_t>>;

/// @brief Borrow a C++ count row for the duration of a readonly native operation.
const std::uint64_t* read_row(const void* context, std::size_t i) noexcept {
  return (*static_cast<const CountRows*>(context))[i].data();
}

/// @brief Borrow a C++ count row for a native update.
std::uint64_t* write_row(void* context, std::size_t i) noexcept {
  return (*static_cast<CountRows*>(context))[i].data();
}

/// @brief Create a readonly view without copying the owned count rows.
datamunge_nn_ConfusionMatrixView view(const CountRows& counts) {
  return {&counts, counts.size(), read_row};
}

/// @brief Create a writable view without copying the owned count rows.
datamunge_nn_ConfusionMatrixBuffer buffer(CountRows& counts) {
  return {&counts, counts.size(), write_row};
}

/// @brief Pack CPU input, preserving the diagnostic for the former to_vector entry point.
Tensor packed(const Tensor& tensor) {
  if (tensor.device().backend != compute::Backend::CPU)
    throw std::logic_error("to_vector: transfer GPU tensors to an explicit CPU context first");
  return tensor.contiguous();
}

/// @brief Check integer tensor dtype before packing labels.
Tensor packed_labels(const Tensor& tensor, const char* operation) {
  if (!is_integral(tensor.dtype()))
    throw std::invalid_argument(std::string(operation) + ": expected an int32 or int64 tensor, got " +
                                dtype_name(tensor.dtype()));
  return packed(tensor);
}

/// @brief Borrow the packed logical range at its tensor storage offset.
const uint8_t* packed_values(const Tensor& tensor) {
  const auto* data = tensor.impl()->storage->bytes.host_data();
  return data ? data + tensor.offset() * dtype_size(tensor.dtype()) : nullptr;
}

/// @brief Map the storage type to its native counterpart.
datamunge_nn_DType dtype(const Tensor& tensor) {
  return static_cast<datamunge_nn_DType>(tensor.dtype());
}

/// @brief Convert the native POD to the public C++ result type.
ClassMetrics wrap_metrics(datamunge_nn_ClassMetrics native) {
  return {native.precision, native.recall, native.f1, native.iou, native.support};
}

}  // namespace

ConfusionMatrix::ConfusionMatrix(std::size_t classes)
    : cells_(classes, std::vector<std::uint64_t>(classes)) {
  if (!classes) throw std::invalid_argument("ConfusionMatrix: need at least one class");
}

void ConfusionMatrix::add(std::size_t truth, std::size_t prediction) {
  if (!datamunge_nn_confusion_add_inline(buffer(cells_), truth, prediction))
    throw std::out_of_range("ConfusionMatrix: class label out of range");
}

void ConfusionMatrix::add(const Tensor& truth, const Tensor& prediction) {
  const auto t = packed_labels(truth, "ConfusionMatrix::add");
  const auto p = packed_labels(prediction, "ConfusionMatrix::add");
  if (t.numel() != p.numel())
    throw std::invalid_argument("ConfusionMatrix::add: truth and prediction sizes differ");
  base::check(datamunge_nn_ConfusionMatrix_add_labels(
      buffer(cells_), packed_values(t), dtype(t), packed_values(p), dtype(p), static_cast<std::size_t>(t.numel())));
}

ConfusionMatrix ConfusionMatrix::from_counts(const Tensor& counts) {
  if (!counts.defined() || counts.dim() != 2 || counts.size(0) < 1 ||
      counts.size(0) != counts.size(1) || !is_integral(counts.dtype()))
    throw std::invalid_argument("ConfusionMatrix::from_counts: need a nonempty square integer tensor");
  const Tensor source = packed(counts);
  ConfusionMatrix result(static_cast<std::size_t>(source.size(0)));
  base::check(datamunge_nn_confusion_set_inline(buffer(result.cells_), packed_values(source), dtype(source)));
  return result;
}

ClassMetrics ConfusionMatrix::per_class(std::size_t index) const {
  if (index >= cells_.size()) throw std::out_of_range("ConfusionMatrix: class label out of range");
  return wrap_metrics(datamunge_nn_confusion_per_class_inline(view(cells_), index));
}

double ConfusionMatrix::accuracy() const {
  double out;
  if (!datamunge_nn_confusion_accuracy_inline(view(cells_), &out))
    throw std::logic_error("ConfusionMatrix: accuracy needs observations");
  return out;
}

ClassMetrics ConfusionMatrix::macro() const {
  if (cells_.size() <= 64) {
    std::uint64_t workspace[128];
    return wrap_metrics(datamunge_nn_confusion_macro_inline(view(cells_), workspace));
  }
  datamunge_nn_ClassMetrics out;
  base::check(datamunge_nn_ConfusionMatrix_macro(view(cells_), &out));
  return wrap_metrics(out);
}

Tensor ConfusionMatrix::to_tensor() const {
  const auto n = static_cast<std::int64_t>(cells_.size());
  Tensor result = empty({n, n}, DType::Int64);
  base::check(datamunge_nn_confusion_copy_inline(view(cells_), result.data_ptr<std::int64_t>()));
  return result;
}

double accuracy(const Tensor& scores_or_predictions, const Tensor& labels) {
  NoGradGuard guard;
  Tensor predictions = scores_or_predictions.detach();
  if (predictions.dim() == labels.dim() + 1) predictions = argmax(predictions, -1);
  if (predictions.numel() != labels.numel()) throw std::invalid_argument("accuracy: prediction and label sizes differ");
  if (labels.numel() == 0) throw std::invalid_argument("accuracy: no labels");
  const auto p = packed(predictions);
  const auto t = packed(labels);
  double out;
  base::check(datamunge_nn_accuracy_packed(
      packed_values(p), dtype(p), packed_values(t), dtype(t), static_cast<std::size_t>(p.numel()), &out));
  return out;
}

double top_k_accuracy(const Tensor& scores, const Tensor& labels, std::int64_t k) {
  if (scores.dim() != 2) throw std::invalid_argument("top_k_accuracy: scores must be [N, C]");
  const auto rows = scores.size(0), classes = scores.size(1);
  const auto truth = packed_labels(labels, "top_k_accuracy");
  if (rows == 0 || truth.numel() != rows || k <= 0) throw std::invalid_argument("top_k_accuracy: invalid inputs");
  if (k > classes) throw std::invalid_argument("top_k_accuracy: k exceeds number of classes");
  const auto values = packed(scores.detach());
  double out;
  base::check(datamunge_nn_top_k_accuracy_packed(
      packed_values(values), dtype(values), packed_values(truth), dtype(truth),
      static_cast<std::size_t>(rows), static_cast<std::size_t>(classes), static_cast<std::size_t>(k), &out));
  return out;
}

double roc_auc(const std::vector<int>& truth, const std::vector<double>& scores) {
  if (truth.size() != scores.size()) throw std::invalid_argument("ranking: invalid inputs");
  double out;
  base::check(datamunge_nn_roc_auc(truth.data(), scores.data(), truth.size(), &out));
  return out;
}

double average_precision(const std::vector<int>& truth, const std::vector<double>& scores) {
  if (truth.size() != scores.size()) throw std::invalid_argument("ranking: invalid inputs");
  double out;
  base::check(datamunge_nn_average_precision(truth.data(), scores.data(), truth.size(), &out));
  return out;
}

}  // namespace datamunge::nn
