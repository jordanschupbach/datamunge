/// @file delong.cpp
/// @brief C++ wrappers over the C API in delong.h.
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/delong.h>
#include <datamunge/stats/delong.hpp>

namespace datamunge::stats {

/// @brief Conversion of C results.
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


} // namespace

DeLongAucCovariance delong_auc_covariance(const std::vector<int>& truth,
                                         const std::vector<std::vector<double>>& scores) {
  std::vector<const double*> pointers(scores.size());
  std::vector<std::size_t>   lengths(scores.size());
  for (std::size_t i = 0; i < scores.size(); ++i) {
    pointers[i] = scores[i].data();
    lengths[i]  = scores[i].size();
  }
  double* areas      = nullptr;
  double* covariance = nullptr;
  base::check(datamunge_stats_delong_auc_covariance(truth.data(), truth.size(), pointers.data(), lengths.data(),
                                                    scores.size(), &areas, &covariance));
  const base::CBuffer<double> owned_areas(areas), owned_covariance(covariance);
  DeLongAucCovariance result;
  result.areas.assign(areas, areas + scores.size());
  result.covariance = linalg::DenseMatrix<double>(
      scores.size(), scores.size(), std::vector<double>(covariance, covariance + scores.size() * scores.size()));
  return result;
}

HypothesisTestResult delong_auc_test(const std::vector<int>& truth, const std::vector<double>& first,
                                     const std::vector<double>& second, double conf_level) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_delong_auc_test(truth.data(), truth.size(), first.data(), first.size(), second.data(),
                                           second.size(), conf_level, r);
  });
}

} // namespace datamunge::stats
