/// @file normality_tests.cpp
/// @brief C++ wrappers over the C normality tests (stats/normality_tests.h).

#include <datamunge/stats/normality_tests.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/normality_tests.h>

namespace datamunge::stats {

namespace {

MomentNormalityResult to_cpp(const datamunge_stats_MomentNormalityResult& r) {
  return {r.statistic, r.p_value, r.skewness_contribution, r.kurtosis_contribution};
}

} // namespace

MomentNormalityResult dagostino_pearson_test(const std::vector<double>& values) {
  datamunge_stats_MomentNormalityResult r;
  base::check(datamunge_stats_dagostino_pearson_test(values.data(), values.size(), &r));
  return to_cpp(r);
}

MomentNormalityResult jarque_bera_test(const std::vector<double>& values) {
  datamunge_stats_MomentNormalityResult r;
  base::check(datamunge_stats_jarque_bera_test(values.data(), values.size(), &r));
  return to_cpp(r);
}

} // namespace datamunge::stats
