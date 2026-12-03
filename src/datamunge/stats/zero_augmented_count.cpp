/// @file zero_augmented_count.cpp
/// @brief C++ API over the C implementation (datamunge/stats/zero_augmented_count.h).

#include <datamunge/stats/zero_augmented_count.h>
#include <datamunge/stats/zero_augmented_count.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
/// @param m Matrix.
/// @return Row-major view.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Copies C predictions.
/// @param p C predictions.
/// @return The C++ predictions.
ZeroAugmentedCountPrediction prediction(const datamunge_stats_ZeroAugmentedCountPrediction& p) {
  return {std::vector<double>(p.count_mean, p.count_mean + p.n),
          std::vector<double>(p.zero_component_probability, p.zero_component_probability + p.n),
          std::vector<double>(p.zero_probability, p.zero_probability + p.n), std::vector<double>(p.mean, p.mean + p.n)};
}

/// @brief C fit function signature.
using FitFn = datamunge_status (*)(datamunge_cmat_f64, datamunge_cmat_f64, const std::size_t*, std::size_t,
                                   const datamunge_stats_ZeroAugmentedCountOptions*,
                                   datamunge_stats_ZeroAugmentedCountResult*);

/// @brief Runs a C fit and copies the result.
/// @param fn C fit.
/// @param count_design Count design.
/// @param zero_design Zero design.
/// @param counts Counts.
/// @param options Options.
/// @return The fit.
ZeroAugmentedCountResult run(FitFn fn, const linalg::DenseMatrix<double>& count_design,
                             const linalg::DenseMatrix<double>& zero_design, const std::vector<std::size_t>& counts,
                             const ZeroAugmentedCountOptions& options) {
  const datamunge_stats_ZeroAugmentedCountOptions c{
      static_cast<datamunge_stats_ZeroAugmentedCountFamily>(options.family),
      options.offset.data(),
      options.offset.size(),
      options.weights.data(),
      options.weights.size(),
      options.max_iterations,
      options.tolerance};
  struct Owner {
    datamunge_stats_ZeroAugmentedCountResult r{};
    ~Owner() { datamunge_stats_ZeroAugmentedCountResult_clear(&r); }
  } owner;
  base::check(fn(view(count_design), view(zero_design), counts.data(), counts.size(), &c, &owner.r));
  const auto& r = owner.r;
  ZeroAugmentedCountResult out{static_cast<ZeroAugmentedCountModel>(r.model),
                               std::vector<double>(r.count_coefficients, r.count_coefficients + r.count_coefficient_count),
                               std::vector<double>(r.zero_coefficients, r.zero_coefficients + r.zero_coefficient_count),
                               r.dispersion,
                               {},
                               prediction(r.fitted),
                               r.log_likelihood,
                               static_cast<ZeroAugmentedCountStatus>(r.status)};
  if (r.covariance_size) {
    const std::size_t d = r.covariance_size;
    out.covariance = linalg::DenseMatrix<double>(d, d, std::vector<double>(r.covariance, r.covariance + d * d));
  }
  return out;
}

} // namespace

ZeroAugmentedCountPrediction ZeroAugmentedCountResult::predict(const linalg::DenseMatrix<double>& count_design,
    const linalg::DenseMatrix<double>& zero_design, const std::vector<double>& offset) const {
  struct Owner {
    datamunge_stats_ZeroAugmentedCountPrediction p{};
    ~Owner() { datamunge_stats_ZeroAugmentedCountPrediction_clear(&p); }
  } owner;
  base::check(datamunge_stats_zero_augmented_count_predict(
      static_cast<int>(model), count_coefficients.data(), count_coefficients.size(), zero_coefficients.data(),
      zero_coefficients.size(), dispersion, view(count_design), view(zero_design), offset.data(), offset.size(),
      &owner.p));
  return prediction(owner.p);
}

ZeroAugmentedCountResult zero_inflated_count_regression(
    const linalg::DenseMatrix<double>& count_design, const linalg::DenseMatrix<double>& zero_design,
    const std::vector<std::size_t>& counts, const ZeroAugmentedCountOptions& options) {
  return run(datamunge_stats_zero_inflated_count_regression, count_design, zero_design, counts, options);
}

ZeroAugmentedCountResult hurdle_count_regression(
    const linalg::DenseMatrix<double>& count_design, const linalg::DenseMatrix<double>& zero_design,
    const std::vector<std::size_t>& counts, const ZeroAugmentedCountOptions& options) {
  return run(datamunge_stats_hurdle_count_regression, count_design, zero_design, counts, options);
}

} // namespace datamunge::stats
