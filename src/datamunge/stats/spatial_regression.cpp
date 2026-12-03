/// @file spatial_regression.cpp
/// @brief C++ API over the C implementation (datamunge/stats/spatial_regression.h).
#include <datamunge/stats/spatial_regression.h>
#include <datamunge/stats/spatial_regression.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {
namespace {

/// @brief C fit function signature.
using FitFn = datamunge_status (*)(const double*, std::size_t, datamunge_cmat_f64, datamunge_cmat_f64,
                                   const datamunge_stats_SpatialRegressionOptions*,
                                   datamunge_stats_SpatialRegressionResult*);

/// @brief Runs a C fit and copies the result.
/// @param fn C fit.
/// @param y Response.
/// @param x Design.
/// @param weights Weights.
/// @param options Bounds.
/// @return The result.
SpatialRegressionResult run(FitFn fn, const std::vector<double>& y, const linalg::DenseMatrix<double>& x,
                            const linalg::DenseMatrix<double>& weights, const SpatialRegressionOptions& options) {
  const datamunge_stats_SpatialRegressionOptions c{options.lower, options.upper};
  struct Owner {
    datamunge_stats_SpatialRegressionResult r{};
    ~Owner() { datamunge_stats_SpatialRegressionResult_clear(&r); }
  } owner;
  base::check(fn(y.data(), y.size(), datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols()),
                 datamunge_cmat_f64_of(weights.data().data(), weights.rows(), weights.cols()), &c, &owner.r));
  const auto& r = owner.r;
  const auto vec = [](const double* v, std::size_t size) { return std::vector<double>(v, v + size); };
  SpatialRegressionResult out;
  out.spatial_parameter = r.spatial_parameter;
  out.spatial_se = r.spatial_se;
  out.spatial_z = r.spatial_z;
  out.spatial_p_value = r.spatial_p_value;
  out.coefficients = vec(r.coefficients, r.p);
  out.standard_errors = vec(r.standard_errors, r.p);
  out.z = vec(r.z, r.p);
  out.p_values = vec(r.p_values, r.p);
  out.sigma2 = r.sigma2;
  out.log_likelihood = r.log_likelihood;
  out.ols_log_likelihood = r.ols_log_likelihood;
  out.lr_statistic = r.lr_statistic;
  out.lr_p_value = r.lr_p_value;
  out.aic = r.aic;
  out.lower = r.lower;
  out.upper = r.upper;
  out.fitted = vec(r.fitted, r.n);
  out.residuals = vec(r.residuals, r.n);
  for (std::size_t k = 0; k < r.impact_count; ++k)
    out.impacts.push_back({r.impacts[k].direct, r.impacts[k].indirect, r.impacts[k].total});
  return out;
}

} // namespace

SpatialRegressionResult spatial_lag_regression(const std::vector<double>& y, const linalg::DenseMatrix<double>& x,
                                               const linalg::DenseMatrix<double>& weights,
                                               const SpatialRegressionOptions& options) {
  return run(datamunge_stats_spatial_lag_regression, y, x, weights, options);
}

SpatialRegressionResult spatial_error_regression(const std::vector<double>& y, const linalg::DenseMatrix<double>& x,
                                                 const linalg::DenseMatrix<double>& weights,
                                                 const SpatialRegressionOptions& options) {
  return run(datamunge_stats_spatial_error_regression, y, x, weights, options);
}

} // namespace datamunge::stats
