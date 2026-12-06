#pragma once

/// @file feature_preprocessing.hpp
/// @brief Frozen column normalization, boundary buckets and stable categorical fingerprints.

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "datamunge/base/bridge.hpp"
#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/detail/farmhash_fingerprint.hpp"
#include "datamunge/nn/feature_preprocessing.h"
#include "datamunge/nn/ops.hpp"

namespace datamunge::nn {

/// @brief Frozen population moments for column standardization.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto scale = n::fit_feature_standardizer(n::ones({2,1})).scale.item(); // 1
/// @endcode
/// @see fit_feature_standardizer(), standardize_features()
struct FeatureStandardizer {
  Tensor mean; ///< Training column means [D].
  Tensor scale; ///< Training population standard deviations [D], with zero replaced by one.
};

namespace detail {

/// @brief Borrow a packed floating tensor at its logical first element.
inline const void* feature_values(const Tensor& input) {
  if (!input.numel()) return nullptr;
  if (input.dtype() == DType::Float32) return input.data_ptr<float>();
  return input.data_ptr<double>();
}

/// @brief Borrow writable storage from a newly allocated floating result.
inline void* feature_destination(Tensor& output) {
  return output.impl()->storage->bytes.host_data();
}

} // namespace detail

/// @brief Fit frozen per-column population moments.
/// @param rows Finite nonempty floating matrix [N,D].
/// @return Detached means and positive scales.
/// @throws std::invalid_argument Invalid geometry or nonfinite inputs.
/// @throws std::overflow_error A moment exceeds the input dtype range.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// auto fit = n::fit_feature_standardizer(n::tensor({1.,3.},{2,1}));
/// auto mean = fit.mean.item(); // 2
/// @endcode
/// @see standardize_features()
inline FeatureStandardizer fit_feature_standardizer(const Tensor& rows) {
  if (!rows.defined() || rows.dim() != 2 || rows.size(0) == 0 || rows.size(1) == 0 || !is_floating(rows.dtype()))
    throw std::invalid_argument("feature standardizer requires finite nonempty floating rows");
  if (rows.device().backend != compute::Backend::CPU) {
    if (!all(is_finite(rows)).item<bool>())
      throw std::invalid_argument("feature standardizer requires finite nonempty floating rows");
    const auto input = rows.detach();
    const auto mean_value = mean(input, {0});
    const auto variance = mean(square(input - mean_value), {0});
    if (!all(is_finite(mean_value)).item<bool>() || !all(is_finite(variance)).item<bool>())
      throw std::overflow_error("feature standardizer moments overflowed");
    return {mean_value, where(greater(variance, 0.), sqrt(variance), 1.)};
  }
  const Tensor input = rows.detach();
  // The existing reduction uses packed feature rows for a strided input.
  const bool feature_major = !input.is_contiguous();
  const Tensor packed = feature_major ? input.transpose().contiguous() : input;
  FeatureStandardizer result{empty({rows.size(1)}, rows.dtype()),
                             empty({rows.size(1)}, rows.dtype())};
  base::check(datamunge_nn_fit_feature_standardizer(
      detail::feature_values(packed), static_cast<int>(rows.dtype()), rows.size(0), rows.size(1), feature_major,
      detail::feature_destination(result.mean), detail::feature_destination(result.scale)));
  return result;
}

/// @brief Transform rows using the supplied frozen column moments.
/// @param rows Feature matrix [N,D].
/// @param fit Moments returned by fit_feature_standardizer().
/// @return Standardized values [N,D].
/// @throws std::invalid_argument Incompatible feature width.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// auto train=n::tensor({1.,3.},{2,1});
/// auto y=n::standardize_features(train,n::fit_feature_standardizer(train)); // [-1,1]
/// @endcode
/// @see fit_feature_standardizer()
inline Tensor standardize_features(const Tensor& rows,const FeatureStandardizer& fit) {
  if (!rows.defined() || rows.dim()!=2 || !fit.mean.defined() || !fit.scale.defined() ||
      fit.mean.shape()!=Shape{rows.size(1)} || fit.scale.shape()!=fit.mean.shape())
    throw std::invalid_argument("incompatible feature standardization geometry");
  const auto dtype = rows.dtype();
  if (is_floating(dtype) && fit.mean.dtype() == dtype && fit.scale.dtype() == dtype &&
      rows.device().backend == compute::Backend::CPU &&
      fit.mean.device().backend == compute::Backend::CPU && fit.scale.device().backend == compute::Backend::CPU &&
      !(is_grad_enabled() && (rows.requires_grad() || fit.mean.requires_grad() || fit.scale.requires_grad()))) {
    const Tensor input = rows.contiguous(), mean_value = fit.mean.contiguous(), scale = fit.scale.contiguous();
    Tensor out = empty(rows.shape(), dtype);
    base::check(datamunge_nn_standardize_features(
        detail::feature_values(input), static_cast<int>(dtype), rows.size(0), rows.size(1),
        detail::feature_values(mean_value), detail::feature_values(scale), detail::feature_destination(out)));
    return out;
  }
  return (rows - fit.mean) / fit.scale;
}

/// @brief Assign numeric values to intervals with left-closed boundaries.
/// @param values Finite CPU tensor of any shape.
/// @param boundaries Finite strictly increasing interval edges.
/// @return CPU Int64 IDs matching the input shape. Values equal to an edge enter the higher bucket.
/// @throws std::invalid_argument Invalid values or boundaries.
/// @par Example
/// @code
/// auto ids=dm::nn::bucketize_features(dm::nn::tensor({-1.,0.,1.}),{0.}); // [0,1,1]
/// @endcode
/// @see hash_feature_buckets()
inline Tensor bucketize_features(const Tensor& values,const std::vector<double>& boundaries) {
  if (!values.defined()) throw std::invalid_argument("invalid feature values or bucket boundaries");
  base::check(datamunge_nn_feature_check_boundaries(boundaries.data(), boundaries.size()));
  if (values.device().backend != compute::Backend::CPU)
    throw std::logic_error("to_vector: transfer GPU tensors to an explicit CPU context first");
  const Tensor input = values.detach().to(DType::Float64).contiguous();
  // from_vector treats a rank-zero shape as an unspecified one-dimensional shape.
  Tensor out = empty(values.dim() == 0 ? Shape{1} : values.shape(), DType::Int64);
  base::check(datamunge_nn_bucketize_features(
      input.numel() ? input.data_ptr<double>() : nullptr, static_cast<size_t>(input.numel()),
      boundaries.data(), boundaries.size(), out.numel() ? out.data_ptr<std::int64_t>() : nullptr));
  return out;
}

/// @brief Compute Google's portable FarmHash Fingerprint64 on the exact input bytes.
/// @param value Bytes to fingerprint, including any embedded NUL.
/// @return Stable unsigned 64-bit fingerprint.
/// @par Example
/// @code
/// auto hash=dm::nn::feature_fingerprint64(""); // 11160318154034397263
/// @endcode
/// @par References
/// - Geoff Pike, Google FarmHash. https://github.com/google/farmhash
/// @see hash_feature_buckets()
inline std::uint64_t feature_fingerprint64(std::string_view value) {
  return farmhash_detail::Hash64(value.data(),value.size());
}

/// @brief Hash string categories into a fixed number of buckets.
/// @param values Raw strings, including values unseen in the fit data.
/// @param buckets Positive number of buckets.
/// @return CPU Int64 vector containing Fingerprint64 modulo buckets.
/// @throws std::invalid_argument Nonpositive bucket count.
/// @par Example
/// @code
/// auto ids=dm::nn::hash_feature_buckets({"oak","oak"},8); // repeated IDs
/// @endcode
/// @see feature_fingerprint64()
inline Tensor hash_feature_buckets(const std::vector<std::string>& values,std::int64_t buckets) {
  if (buckets <= 0) throw std::invalid_argument("hash buckets must be positive");
  Tensor out = empty({static_cast<std::int64_t>(values.size())}, DType::Int64);
  if (values.empty()) return out;
  auto* ids = out.data_ptr<std::int64_t>();
  std::array<datamunge_text, 128> texts;
  for (size_t offset = 0; offset < values.size();) {
    const auto count = std::min(values.size() - offset, texts.size());
    for (size_t i = 0; i < count; ++i) texts[i] = base::text(values[offset + i]);
    base::check(datamunge_nn_hash_feature_buckets(texts.data(), count, buckets, ids + offset));
    offset += count;
  }
  return out;
}
}  // namespace datamunge::nn
