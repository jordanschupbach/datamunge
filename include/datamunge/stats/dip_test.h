/** @file dip_test.h
 *  @brief Hartigan's dip statistic (AS 217 with the diptest corrections) and a test of
 *         unimodality calibrated by uniform samples.
 *
 *  C++: datamunge/stats/dip_test.hpp wraps this API.
 *
 *  References: Hartigan and Hartigan (1985), The dip test of unimodality, Ann. Statist. 13;
 *  Hartigan (1985), Algorithm AS 217, Appl. Statist. 34.
 */
#ifndef DATAMUNGE_STATS_DIP_TEST_H
#define DATAMUNGE_STATS_DIP_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief The dip of a sample and the modal interval found with it. */
typedef struct datamunge_stats_DipStatistic {
  double statistic;   /**< Dip D_n. */
  double modal_lower; /**< Lower end of the modal interval. */
  double modal_upper; /**< Upper end of the modal interval. */
} datamunge_stats_DipStatistic;

/** @brief Controls for datamunge_stats_dip_test() (C++ defaults: 2000 replicates, seed 1). */
typedef struct datamunge_stats_DipTestOptions {
  size_t replicates; /**< Number of uniform samples used to calibrate the p-value. */
  uint64_t seed;     /**< Seed of the MT19937-64 engine drawing the uniform samples. */
} datamunge_stats_DipTestOptions;

/** @brief Dip statistic with its simulation-calibrated p-value. */
typedef struct datamunge_stats_DipTestResult {
  datamunge_stats_DipStatistic dip; /**< Statistic and modal interval of the sample. */
  double p_value;                   /**< (1 + #{uniform dips >= observed}) / (1 + B). */
  size_t replicates;                /**< B. */
} datamunge_stats_DipTestResult;

/** @brief Hartigan's dip of @p x.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("dip_statistic: need nonempty finite values")
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_dip_statistic(const double* x, size_t n,
                                                               datamunge_stats_DipStatistic* out);

/** @brief Dip test of unimodality; uniform samples come from MT19937-64 seeded with options->seed
 *         through datamunge_random_uniform01().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (fewer than four or nonfinite values, zero
 *          replicates) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_dip_test(const double* x, size_t n,
                                                          const datamunge_stats_DipTestOptions* options,
                                                          datamunge_stats_DipTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DIP_TEST_H */
