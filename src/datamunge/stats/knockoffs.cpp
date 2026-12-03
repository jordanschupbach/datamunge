/// @file knockoffs.cpp
/// @brief C++ API over the C implementation (datamunge/stats/knockoffs.h).

#include <datamunge/stats/knockoffs.h>
#include <datamunge/stats/knockoffs.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
/// @param m Matrix.
/// @return Row-major view.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Copies a row-major C array into a dense matrix.
/// @param data Values.
/// @param rows Rows.
/// @param cols Columns.
/// @return The matrix.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
  linalg::DenseMatrix<double> m(rows, cols);
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < cols; ++j) m(i, j) = data[i * cols + j];
  return m;
}

/// @brief C options borrowing the C++ ones.
/// @param o C++ options.
/// @return C options.
datamunge_stats_GaussianKnockoffOptions c_options(const GaussianKnockoffOptions& o) {
  return {static_cast<datamunge_stats_KnockoffScale>(o.scale), o.diagonal.data(), o.diagonal.size(), o.seed};
}

/// @brief Converts a C draw.
/// @param c C draw.
/// @return C++ draw.
GaussianKnockoffs from_c(const datamunge_stats_GaussianKnockoffs& c) {
  GaussianKnockoffs r;
  r.knockoffs = matrix(c.knockoffs, c.rows, c.cols);
  r.diagonal.assign(c.diagonal, c.diagonal + c.cols);
  r.conditional_covariance = matrix(c.conditional_covariance, c.cols, c.cols);
  return r;
}

/// @brief What the statistic trampoline needs.
struct StatisticCall {
  const KnockoffStatistic* statistic;            ///< User callback.
  const linalg::DenseMatrix<double>* predictors; ///< Original predictors.
  const std::vector<double>* response;           ///< Original response.
};

/// @brief Calls a KnockoffStatistic from C.
/// @param knockoffs Knockoff view.
/// @param statistics Receives p statistics.
/// @param user The StatisticCall.
/// @return The callback status (INVALID_ARGUMENT for a wrong-length result).
datamunge_status statistic_trampoline(datamunge_cmat_f64, datamunge_cmat_f64 knockoffs, const double*, std::size_t,
                                      double* statistics, void* user) {
  return base::guard([&]() -> datamunge_status {
    const auto& call = *static_cast<const StatisticCall*>(user);
    const auto w = (*call.statistic)(*call.predictors, matrix(knockoffs.data, knockoffs.rows, knockoffs.cols),
                                     *call.response);
    if (w.size() != call.predictors->cols())
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: statistic must return one value per predictor");
    for (std::size_t j = 0; j < w.size(); ++j) statistics[j] = w[j];
    return DATAMUNGE_OK;
  });
}

} // namespace

std::vector<double> knockoff_diagonal(const linalg::DenseMatrix<double>& covariance, KnockoffScale scale) {
  std::vector<double> s(covariance.rows());
  base::check(datamunge_stats_knockoff_diagonal(view(covariance), static_cast<datamunge_stats_KnockoffScale>(scale),
                                                s.data()));
  return s;
}

GaussianKnockoffs gaussian_knockoffs(const linalg::DenseMatrix<double>& predictors, const std::vector<double>& mean,
                                     const linalg::DenseMatrix<double>& covariance,
                                     const GaussianKnockoffOptions& options) {
  const auto c = c_options(options);
  struct Owner {
    datamunge_stats_GaussianKnockoffs d{};
    ~Owner() { datamunge_stats_GaussianKnockoffs_clear(&d); }
  } owner;
  base::check(datamunge_stats_gaussian_knockoffs(view(predictors), mean.data(), mean.size(), view(covariance), &c,
                                                 &owner.d));
  return from_c(owner.d);
}

double knockoff_threshold(const std::vector<double>& statistics, double fdr, bool plus) {
  double t = 0;
  base::check(datamunge_stats_knockoff_threshold(statistics.data(), statistics.size(), fdr, plus, &t));
  return t;
}

KnockoffFilterResult knockoff_filter(const linalg::DenseMatrix<double>& predictors, const std::vector<double>& response,
                                     const std::vector<double>& mean, const linalg::DenseMatrix<double>& covariance,
                                     const KnockoffStatistic& statistic, const KnockoffFilterOptions& options) {
  const datamunge_stats_KnockoffFilterOptions c{options.fdr, options.plus, c_options(options.knockoffs)};
  StatisticCall call{&statistic, &predictors, &response};
  struct Owner {
    datamunge_stats_KnockoffFilterResult r{};
    ~Owner() { datamunge_stats_KnockoffFilterResult_clear(&r); }
  } owner;
  base::check(datamunge_stats_knockoff_filter(view(predictors), response.data(), response.size(), mean.data(),
                                              mean.size(), view(covariance), statistic ? statistic_trampoline : nullptr,
                                              &call, &c, &owner.r));
  const auto& r = owner.r;
  KnockoffFilterResult result;
  result.draw = from_c(r.draw);
  result.statistics.assign(r.statistics, r.statistics + r.draw.cols);
  result.threshold = r.threshold;
  result.selected.assign(r.selected, r.selected + r.selected_count);
  return result;
}

} // namespace datamunge::stats
