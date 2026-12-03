/// @file freedman_lane.cpp
/// @brief Freedman-Lane permutation test (wrapper over the C API in freedman_lane.h).

#include <datamunge/stats/freedman_lane.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/freedman_lane.h>

namespace datamunge::stats {

HypothesisTestResult freedman_lane_test(const std::vector<double>& response,
                                      const linalg::DenseMatrix<double>& nuisance,
                                      const linalg::DenseMatrix<double>& tested,
                                      std::size_t draws, random::RandomGenerator& rng) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  struct Release {
    datamunge_stats_HypothesisTestResult* p;
    ~Release() { datamunge_stats_HypothesisTestResult_clear(p); }
  } release{&r};
  datamunge_status status = DATAMUNGE_OK;
  {
    random::RandomSource source(rng);
    status = datamunge_stats_freedman_lane_test(
        response.data(), response.size(),
        datamunge_cmat_f64_of(nuisance.data().data(), nuisance.rows(), nuisance.cols()),
        datamunge_cmat_f64_of(tested.data().data(), tested.rows(), tested.cols()), draws, source.get(), &r);
  }
  base::check(status);
  HypothesisTestResult result;
  result.statistic = r.statistic;
  result.parameter1 = r.parameter1;
  result.parameter2 = r.parameter2;
  result.p_value = r.p_value;
  result.alternative = Alternative::Greater;
  result.method = r.method ? r.method : "";
  return result;
}

} // namespace datamunge::stats
