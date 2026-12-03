/** @file freedman_lane.h
 *  @brief Freedman-Lane residual permutation test of a block of regression coefficients (partial
 *         F statistic in long double over orthonormal design bases).
 *
 *  C++: datamunge/stats/freedman_lane.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_FREEDMAN_LANE_H
#define DATAMUNGE_STATS_FREEDMAN_LANE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Tests the @p tested columns given the @p nuisance columns by permuting reduced-model
 *         residuals @p draws times (Fisher-Yates with datamunge_random_uniform_u64() picks in
 *         [0, i-1] from @p rng).
 *  @param out  Result (initialize with datamunge_stats_HypothesisTestResult_init(); release with
 *              datamunge_stats_HypothesisTestResult_clear()): statistic = observed partial F,
 *              parameter1 = tested columns, parameter2 = error df, alternative Greater.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (non-finite or empty response, "Freedman–Lane:
 *          invalid design dimensions or permutation count", "...: design values must be finite",
 *          "...: design has a zero column", "...: rank-deficient design", "...: no reduced-model
 *          residual variation"); DATAMUNGE_RUNTIME_ERROR ("...: design factorization did not
 *          converge"); DATAMUNGE_NO_MEMORY; or an error of @p rng. */
DATAMUNGE_C_API datamunge_status datamunge_stats_freedman_lane_test(const double* response, size_t n,
                                                                   datamunge_cmat_f64 nuisance,
                                                                   datamunge_cmat_f64 tested, size_t draws,
                                                                   datamunge_random_Source* rng,
                                                                   datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_FREEDMAN_LANE_H */
