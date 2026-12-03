/// @file markov_switching.cpp
/// @brief C++ API over the C implementation (datamunge/stats/markov_switching.h).

#include <datamunge/stats/markov_switching.h>
#include <datamunge/stats/markov_switching.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {

MarkovSwitchingFit fit_markov_switching(const std::vector<double>& y, const linalg::DenseMatrix<double>& x,
                                        const MarkovSwitchingOptions& options) {
  const datamunge_stats_MarkovSwitchingOptions c{options.regimes, options.intercept, options.switching_variance,
                                                 options.em_iterations, options.max_iterations};
  struct Owner {
    datamunge_stats_MarkovSwitchingFit f{};
    ~Owner() { datamunge_stats_MarkovSwitchingFit_clear(&f); }
  } owner;
  base::check(datamunge_stats_fit_markov_switching(
      y.data(), y.size(), datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols()), &c, &owner.f));
  const auto& f = owner.f;
  const std::size_t n = f.n, k = f.regimes, p = f.regressors, d = f.parameter_count;
  const auto vec = [](const double* v, std::size_t size) { return std::vector<double>(v, v + size); };
  MarkovSwitchingFit fit;
  fit.transition = linalg::DenseMatrix<double>(k, k, vec(f.transition, k * k));
  fit.coefficients = linalg::DenseMatrix<double>(k, p, vec(f.coefficients, k * p));
  fit.variances = vec(f.variances, k);
  fit.steady_state = vec(f.steady_state, k);
  fit.expected_durations = vec(f.expected_durations, k);
  fit.parameters = vec(f.parameters, d);
  fit.standard_errors = vec(f.standard_errors, d);
  fit.log_likelihood = f.log_likelihood;
  fit.aic = f.aic;
  fit.bic = f.bic;
  fit.filtered_probabilities = linalg::DenseMatrix<double>(n, k, vec(f.filtered_probabilities, n * k));
  fit.smoothed_probabilities = linalg::DenseMatrix<double>(n, k, vec(f.smoothed_probabilities, n * k));
  fit.converged = f.converged;
  return fit;
}

} // namespace datamunge::stats
