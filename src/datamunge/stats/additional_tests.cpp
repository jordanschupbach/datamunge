/// @file additional_tests.cpp
/// @brief C++ wrappers over the C API in additional_tests.h.
#include <datamunge/stats/additional_tests.h>
#include <datamunge/stats/additional_tests.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {
/// @brief Conversions to and from the C API.
namespace {

/// @brief Runs @p call on a fresh C record and returns the owned C++ result.
template <class F>
HypothesisTestResult run_c(F&& call) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  base::check(call(&r));
  HypothesisTestResult out;
  try {
    out.statistic      = r.statistic;
    out.parameter1     = r.parameter1;
    out.parameter2     = r.parameter2;
    out.p_value        = r.p_value;
    out.estimate1      = r.estimate1;
    out.estimate2      = r.estimate2;
    out.conf_int_lower = r.conf_int_lower;
    out.conf_int_upper = r.conf_int_upper;
    out.has_conf_int   = r.has_conf_int != 0;
    out.alternative    = static_cast<Alternative>(r.alternative);
    out.method         = r.method ? r.method : "";
  } catch (...) {
    datamunge_stats_HypothesisTestResult_clear(&r);
    throw;
  }
  datamunge_stats_HypothesisTestResult_clear(&r);
  return out;
}

/// @brief The C alternative.
datamunge_stats_Alternative c_alt(Alternative a) { return static_cast<datamunge_stats_Alternative>(a); }

/// @brief Read-only row-major view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
  return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief Contiguous C views of @p rows.
template <class T, class View>
std::vector<View> views(const std::vector<std::vector<T>>& rows) {
  std::vector<View> v;
  v.reserve(rows.size());
  for (const auto& r : rows) v.push_back(View{r.data(), r.size(), 1});
  return v;
}

} // namespace

HypothesisTestResult z_test_one_sample(const std::vector<double>& x, double sigma, double mu,
                                       Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_z_test_one_sample(x.data(), x.size(), sigma, mu, c_alt(alternative), r);
  });
}

HypothesisTestResult z_test_two_sample(const std::vector<double>& x, const std::vector<double>& y,
                                       double sigma_x, double sigma_y, double difference, Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_z_test_two_sample(x.data(), x.size(), y.data(), y.size(), sigma_x, sigma_y, difference,
                                             c_alt(alternative), r);
  });
}

HypothesisTestResult chow_test(const linalg::DenseMatrix<double>& x, const std::vector<double>& y,
                                const linalg::DenseMatrix<double>& z, const std::vector<double>& w) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_chow_test(cview(x), y.data(), y.size(), cview(z), w.data(), w.size(), r);
  });
}

HypothesisTestResult multinomial_test(const std::vector<std::size_t>& observed,
                                       const std::vector<double>& probabilities, std::size_t max_states) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_multinomial_test(observed.data(), observed.size(), probabilities.data(),
                                            probabilities.size(), max_states, r);
  });
}

HypothesisTestResult barnard_exact_test(std::size_t a, std::size_t b, std::size_t c, std::size_t d,
                                        Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_barnard_exact_test(a, b, c, d, c_alt(alternative), r);
  });
}

HypothesisTestResult boschloo_exact_test(std::size_t a, std::size_t b, std::size_t c, std::size_t d,
                                         Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_boschloo_exact_test(a, b, c, d, c_alt(alternative), r);
  });
}

HypothesisTestResult shapiro_wilk_test(const std::vector<double>& sample) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_shapiro_wilk_test(sample.data(), sample.size(), r);
  });
}

HypothesisTestResult lilliefors_test(const std::vector<double>& sample, std::size_t draws, std::uint64_t seed) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_lilliefors_test(sample.data(), sample.size(), draws, seed, r);
  });
}

HypothesisTestResult permutation_test_exact(const std::vector<std::vector<double>>& groups, std::size_t max_states) {
  const auto v = views<double, datamunge_cvec_f64>(groups);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_permutation_test_exact(v.data(), v.size(), max_states, r);
  });
}

HypothesisTestResult kruskal_wallis_test_exact(const std::vector<std::vector<double>>& groups, std::size_t max_states) {
  const auto v = views<double, datamunge_cvec_f64>(groups);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_kruskal_wallis_test_exact(v.data(), v.size(), max_states, r);
  });
}

HypothesisTestResult fisher_exact_test(const std::vector<std::vector<std::size_t>>& table, std::size_t max_states) {
  const auto v = views<std::size_t, datamunge_cvec_sz>(table);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_fisher_exact_test_table(v.data(), v.size(), max_states, r);
  });
}

} // namespace datamunge::stats
