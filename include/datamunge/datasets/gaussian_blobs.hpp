#pragma once
/// @file gaussian_blobs.hpp
/// @brief Owned labelled spherical Gaussian clouds for small native examples.
#include <datamunge/base/bridge.hpp>
#include <datamunge/datasets/gaussian_blobs.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace datamunge::datasets {
/// @brief Owned numeric features and zero-based centre labels for Gaussian clouds.
/// Rows are grouped by centre, then draw order; coordinates are unscaled. Copies are
/// independent. The generator stores no references to centres or shared RNG state.
/// @par Example
/// @code
/// const auto b=dm::datasets::gaussian_blobs({{0,0},{6,0}},2,0,5);
/// std::print("{} {}\n",b.features.size(),b.labels); // 4 [0, 0, 1, 1]
/// @endcode
/// @see gaussian_blobs()
struct GaussianBlobs {
  std::vector<std::vector<double>> features; ///< Owned row-major continuous coordinates.
  std::vector<int> labels; ///< Matching zero-based centre id for each row.
};
/// @brief Generate equally sized isotropic Gaussian clouds with a local seeded RNG.
/// Each coordinate is centre plus an independent normal draw of standard deviation
/// sd, in centre/row/coordinate order. Retains the seeded C++ distribution mapping,
/// which may differ between standard libraries. At sd zero, centres repeat exactly
/// without draws. Empty centres or zero rows return empty arrays after validation.
/// Nonempty centres must have equal positive
/// dimension and finite values. Inputs are unchanged; owned result has O(k*n*d) work
/// and storage for k centres, n rows per centre and d coordinates. No shared state.
/// @param centres Finite rectangular centre coordinates, empty allowed.
/// @param rows_per_centre Rows generated for each centre; default sixty.
/// @param sd Finite nonnegative common coordinate standard deviation; default 0.6.
/// @param seed Local mt19937_64 seed; default five.
/// @return Owned features and integer labels in centre order.
/// @throws std::invalid_argument Invalid sd, ragged/zero-width or nonfinite centres.
/// @throws std::length_error Total rows overflow size_t or centre count exceeds int labels.
/// @throws std::overflow_error A generated coordinate is nonfinite.
/// @par Example
/// @code
/// const auto b=dm::datasets::gaussian_blobs({{0,0},{6,0},{3,6}});
/// std::print("{} {}\n",b.features.size(),b.features[0].size()); // 180 2
/// @endcode
/// @see GaussianBlobs
inline GaussianBlobs gaussian_blobs(const std::vector<std::vector<double>>& centres,
    std::size_t rows_per_centre=60,double sd=0.6,std::uint64_t seed=5) {
  std::vector<datamunge_cvec_f64> views;
  views.reserve(centres.size());
  for (const auto& centre : centres) views.push_back(datamunge_cvec_f64_of(centre.data(), centre.size()));

  /// @brief Preserve the standard-library distribution used by the C++ API.
  struct LegacyDraw {
    std::mt19937_64 engine;                 ///< Historical raw word stream.
    std::normal_distribution<double> dist; ///< Toolchain-specific distribution mapping.
  };
  LegacyDraw source{std::mt19937_64(seed), std::normal_distribution<double>(0, sd > 0 ? sd : 1)};
  const auto draw = [](void* context, double, double* value) {
    auto& rng = *static_cast<LegacyDraw*>(context);
    return base::guard([&] { *value = rng.dist(rng.engine); });
  };
  datamunge_datasets_GaussianBlobs sample{};
  base::check(datamunge_datasets_gaussian_blobs_with_draws(
      views.data(), views.size(), rows_per_centre, sd, draw, &source, &sample));
  const base::CBuffer<double> features(sample.features.data);
  const base::CBuffer<std::int32_t> labels(sample.labels.data);
  GaussianBlobs result;
  result.features.reserve(sample.features.rows);
  if (sample.labels.size) result.labels.assign(labels.get(), labels.get() + sample.labels.size);
  for (std::size_t i = 0; i < sample.features.rows; ++i) {
    const auto first = datamunge_mat_f64_at(sample.features, i, 0);
    result.features.emplace_back(first, first + sample.features.cols);
  }
  return result;
}
} // namespace datamunge::datasets
