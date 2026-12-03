/// @file energy_test.cpp
/// @brief C++ wrappers over the C energy-distance tests (energy_test.h).

#include <datamunge/stats/energy_test.h>
#include <datamunge/stats/energy_test.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {

namespace {
/// @brief Owned C++ result from the C record (which is released).
HypothesisTestResult from_c(datamunge_stats_HypothesisTestResult& r) {
  HypothesisTestResult out;
  out.statistic   = r.statistic;
  out.parameter1  = r.parameter1;
  out.parameter2  = r.parameter2;
  out.p_value     = r.p_value;
  out.estimate1   = r.estimate1;
  out.alternative = Alternative::Greater;
  out.method      = r.method ? r.method : "";
  datamunge_stats_HypothesisTestResult_clear(&r);
  return out;
}
} // namespace

HypothesisTestResult energy_distance_test(const linalg::DenseMatrix<double>& first,
                                           const linalg::DenseMatrix<double>& second,
                                           std::size_t draws, random::RandomGenerator& rng) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  datamunge_status status = DATAMUNGE_OK;
  {
    random::RandomSource source(rng);
    status = datamunge_stats_energy_distance_test(first.data().data(), first.rows(), first.cols(),
                                                  first.data().size(), second.data().data(), second.rows(),
                                                  second.cols(), second.data().size(), draws, source.get(), &r);
  }
  base::check(status);
  return from_c(r);
}

HypothesisTestResult energy_distance_test_exact(const linalg::DenseMatrix<double>& first,
                                                 const linalg::DenseMatrix<double>& second,
                                                 std::size_t max_assignments) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  base::check(datamunge_stats_energy_distance_test_exact(
      first.data().data(), first.rows(), first.cols(), first.data().size(), second.data().data(), second.rows(),
      second.cols(), second.data().size(), max_assignments, &r));
  return from_c(r);
}

} // namespace datamunge::stats
