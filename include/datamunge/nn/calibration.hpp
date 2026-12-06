#pragma once

/// @file calibration.hpp
/// @brief Bounded inverse-temperature fitting and top-label reliability summaries.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "datamunge/base/bridge.hpp"
#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/calibration.h"
#include "datamunge/nn/ops.hpp"

namespace datamunge::nn {

/// @brief Fit a nonnegative inverse temperature by minimizing validation cross entropy.
///
/// The derivative in inverse temperature is monotone, so bisection finds a
/// bounded minimum. A boundary is returned when the minimum is outside the
/// bracket. Zero inverse temperature yields uniform probabilities. A positive
/// value preserves the order of classes within each row. For a flat objective,
/// returns 1 clipped to the bracket. The final bracket uses 48 bisections.
/// @param logits Finite CPU scores [N,C] with N>0 and C>=2.
/// @param labels CPU Int32 or Int64 targets [N] in [0,C).
/// @param upper Finite positive upper bound for inverse temperature, default 4.
/// @return Fitted inverse temperature in [0,upper]. Multiply logits by this value before softmax.
/// @throws std::invalid_argument For invalid inputs or bounds.
/// @throws std::runtime_error If centering or the derivative overflows.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto logits = n::tensor({2,0,2,0,2,0,2,0}, {4,2});
/// const auto labels = n::from_vector<std::int64_t>({0,0,0,1});
/// const double beta = n::fit_inverse_temperature(logits, labels); // log(3)/2
/// @endcode
/// @par References
/// - Guo et al. (2017), On Calibration of Modern Neural Networks.
///   https://proceedings.mlr.press/v70/guo17a.html
/// @see top_label_reliability()
inline double fit_inverse_temperature(const Tensor& logits, const Tensor& labels, double upper = 4.) {
  if (!logits.defined() || logits.dim() != 2 || logits.size(0) == 0 || logits.size(1) < 2 ||
      !labels.defined() || labels.shape() != Shape{logits.size(0)} ||
      (labels.dtype() != DType::Int32 && labels.dtype() != DType::Int64) ||
      logits.device().backend != compute::Backend::CPU ||
      labels.device().backend != compute::Backend::CPU || !std::isfinite(upper) || upper <= 0.)
    throw std::invalid_argument("invalid logits, labels or inverse-temperature bound");
  NoGradGuard guard;
  const Tensor scores = logits.to(DType::Float64).contiguous();
  const Tensor targets = labels.to(DType::Int64).contiguous();
  double result = 0.0;
  base::check(datamunge_nn_fit_inverse_temperature(scores.data_ptr<double>(), targets.data_ptr<std::int64_t>(),
                                                   scores.size(0), scores.size(1), upper, &result));
  return result;
}

/// @brief Binned confidence and empirical accuracy for top-label calibration.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto p = n::tensor({.75,.25,.25,.75}, {2,2});
/// const auto result = n::top_label_reliability(p, n::from_vector<std::int64_t>({0,1}));
/// const auto error = result.ece; // 0.25
/// @endcode
/// @see top_label_reliability()
struct TopLabelReliability {
  Tensor bins;        ///< Float64 [B,3] containing count, mean confidence and accuracy.
  Tensor predictions; ///< Int64 [N] top labels, ties resolved in favour of the first class.
  double ece{};       ///< Count-weighted mean absolute gap between confidence and accuracy.
};

/// @brief Calculate equal-width top-label reliability bins and expected calibration error.
///
/// Assigns confidence p to floor(B*p), with confidence 1 in the final bin.
/// Empty bins contain three zeros. ECE is an empirical summary dependent on
/// bin count and the evaluation sample.
/// @param probabilities CPU [N,C] with N>0, C>=2 and finite probabilities in [0,1].
/// Each row must sum to one within 1e-6.
/// @param labels CPU Int32 or Int64 targets [N] in [0,C).
/// @param bin_count Positive number of bins, default 10.
/// @return Bin counts, mean confidences, accuracies, predictions and ECE.
/// @throws std::invalid_argument For invalid shapes, probabilities, labels or bin counts.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto p = n::tensor({.8,.2,.2,.8}, {2,2});
/// const auto result = n::top_label_reliability(p, n::from_vector<std::int64_t>({0,0}), 5);
/// const auto count = result.bins.at({4,0}); // 2
/// @endcode
/// @par References
/// - Guo et al. (2017), On Calibration of Modern Neural Networks.
///   https://proceedings.mlr.press/v70/guo17a.html
/// @see fit_inverse_temperature(), TopLabelReliability
inline TopLabelReliability top_label_reliability(const Tensor& probabilities, const Tensor& labels,
                                                  std::int64_t bin_count = 10) {
  if (!probabilities.defined() || probabilities.dim() != 2 || probabilities.size(0) == 0 ||
      probabilities.size(1) < 2 || !labels.defined() ||
      labels.shape() != Shape{probabilities.size(0)} ||
      (labels.dtype() != DType::Int32 && labels.dtype() != DType::Int64) ||
      probabilities.device().backend != compute::Backend::CPU ||
      labels.device().backend != compute::Backend::CPU ||
      bin_count < 1 || bin_count > std::numeric_limits<std::int64_t>::max() / 3)
    throw std::invalid_argument("invalid data or reliability bin count");
  NoGradGuard guard;
  const Tensor packed = probabilities.to(DType::Float64).contiguous();
  const Tensor targets = labels.to(DType::Int64).contiguous();
  // Keep the former vector size error for an oversized bin table.
  const auto max_elements = std::vector<double>{}.max_size();
  if (static_cast<std::uint64_t>(bin_count) > max_elements / 3)
    (void)std::vector<double>(max_elements + 1);
  Tensor bins = empty({bin_count, 3}, DType::Float64);
  Tensor predictions = empty({packed.size(0)}, DType::Int64);
  double ece = 0.0;
  base::check(datamunge_nn_top_label_reliability(
      packed.data_ptr<double>(), targets.data_ptr<std::int64_t>(), packed.size(0), packed.size(1),
      bin_count, bins.data_ptr<double>(), predictions.data_ptr<std::int64_t>(), &ece));
  return {std::move(bins), std::move(predictions), ece};
}

}  // namespace datamunge::nn
