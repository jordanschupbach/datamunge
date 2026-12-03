/// @file nonparametric.cpp
/// @brief C++ wrappers over the C API in nonparametric.h (rank and sign inference, ECDF plots).
#include <datamunge/stats/nonparametric.h>
#include <datamunge/stats/nonparametric.hpp>

#include "../plot/detail/builder.hpp"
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

/// @brief Contiguous C views of @p groups.
std::vector<datamunge_cvec_f64> views(const std::vector<std::vector<double>>& groups) {
  std::vector<datamunge_cvec_f64> v;
  v.reserve(groups.size());
  for (const auto& g : groups) v.push_back(datamunge_cvec_f64{g.data(), g.size(), 1});
  return v;
}

/// @brief Borrowed C text of @p s.
datamunge_text text(const std::string& s) { return datamunge_text{s.data(), s.size()}; }

} // namespace

HypothesisTestResult kendall_correlation_test(const std::vector<double>& x, const std::vector<double>& y,
                                             Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_kendall_correlation_test(x.data(), x.size(), y.data(), y.size(), c_alt(alternative), r);
  });
}

HypothesisTestResult jonckheere_terpstra_test(const std::vector<std::vector<double>>& groups,
                                              Alternative alternative) {
  const auto v = views(groups);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_jonckheere_terpstra_test(v.data(), v.size(), c_alt(alternative), r);
  });
}

HypothesisTestResult quadrant_test(const std::vector<double>& x, const std::vector<double>& y,
                                   Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_quadrant_test(x.data(), x.size(), y.data(), y.size(), c_alt(alternative), r);
  });
}

HypothesisTestResult sign_test(const std::vector<double>& values, double median, Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_sign_test(values.data(), values.size(), median, c_alt(alternative), r);
  });
}

HypothesisTestResult paired_sign_test(const std::vector<double>& x, const std::vector<double>& y,
                                     Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_paired_sign_test(x.data(), x.size(), y.data(), y.size(), c_alt(alternative), r);
  });
}

HypothesisTestResult wilcoxon_paired_test(const std::vector<double>& x, const std::vector<double>& y,
                                         Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_wilcoxon_paired_test(x.data(), x.size(), y.data(), y.size(), c_alt(alternative), r);
  });
}

HypothesisTestResult wilcoxon_signed_rank_exact_test(const std::vector<double>& values, double mu,
                                                     Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_wilcoxon_signed_rank_exact_test(values.data(), values.size(), mu, c_alt(alternative), r);
  });
}

HypothesisTestResult median_test(const std::vector<std::vector<double>>& groups) {
  const auto v = views(groups);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_median_test(v.data(), v.size(), r);
  });
}

HypothesisTestResult van_der_waerden_test(const std::vector<std::vector<double>>& groups) {
  const auto v = views(groups);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_van_der_waerden_test(v.data(), v.size(), r);
  });
}

HypothesisTestResult kruskal_wallis_test(const std::vector<std::vector<double>>& groups) {
  const auto v = views(groups);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_kruskal_wallis_test_groups(v.data(), v.size(), r);
  });
}

HypothesisTestResult friedman_test(const std::vector<std::vector<double>>& blocks) {
  const auto v = views(blocks);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_friedman_test(v.data(), v.size(), r);
  });
}

graphics::RPlot empirical_cdf_plot(const std::vector<double>& x, const std::vector<double>& y,
                                  const std::string& x_label, const std::string& y_label) {
  auto                      plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_empirical_cdf_plot(b.c(), x.data(), x.size(), y.data(), y.size(), text(x_label),
                                                 text(y_label)));
  return plot;
}

} // namespace datamunge::stats
