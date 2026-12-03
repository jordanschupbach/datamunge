/** @file bootstrap.h
 *  @brief Nonparametric bootstrap (Efron 1979): replicate summaries with percentile, basic,
 *         normal and BCa intervals, plus the studentized (bootstrap-t) interval.
 *
 *  Statistics are datamunge_stats_SampleStatistic callbacks (resample_types.h). The default
 *  engine is MT19937-64 seeded with the options' seed, sampling indices with
 *  datamunge_random_uniform_u64() (random.h); a caller Source may be supplied instead.
 *  Summaries accumulate in long double and narrow only finite results.
 *  C++: datamunge/stats/bootstrap.hpp (Bootstrap, bootstrap_summary) wraps this API.
 */
#ifndef DATAMUNGE_STATS_BOOTSTRAP_H
#define DATAMUNGE_STATS_BOOTSTRAP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/resample_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of the bootstrap (C++ BootstrapOptions). */
typedef struct datamunge_stats_BootstrapOptions {
  size_t   num_resamples;    /**< Positive number of resamples B. Default 2000. */
  double   confidence_level; /**< In (0, 1). Default 0.95. */
  uint64_t seed;             /**< MT19937-64 seed of the default engine. Default 42. */
} datamunge_stats_BootstrapOptions;

/** @brief Bootstrap summary (C++ BootstrapResult); intervals are {lower, upper}. */
typedef struct datamunge_stats_BootstrapResult {
  double  estimate;               /**< Statistic of the original sample. */
  double  bias;                   /**< Mean replicate minus the estimate. */
  double  standard_error;         /**< Replicate standard deviation (0 for B = 1). */
  double  confidence_level;       /**< Selected confidence level. */
  double* replicates;             /**< Library-allocated replicates in draw order. */
  size_t  replicate_count;        /**< Their number. */
  double  percentile_interval[2]; /**< Type-7 alpha/2 and 1 - alpha/2 quantiles. */
  double  basic_interval[2];      /**< Percentile bounds reflected around the estimate. */
  double  normal_interval[2];     /**< Estimate minus bias, plus normal quantiles times SE. */
  double  bca_interval[2];        /**< Bias-corrected and accelerated bounds. */
} datamunge_stats_BootstrapResult;

/** @brief Bootstrap-t result (C++ StudentizedBootstrapResult). */
typedef struct datamunge_stats_StudentizedBootstrapResult {
  double  estimate;       /**< Original-sample statistic. */
  double  standard_error; /**< Original-sample standard error. */
  double* pivots;         /**< Library-allocated retained pivots in draw order. */
  size_t  pivot_count;    /**< Their number. */
  size_t  discarded;      /**< Replicates with zero standard error. */
  double  interval[2];    /**< Ordered bootstrap-t bounds. */
} datamunge_stats_StudentizedBootstrapResult;

/** @brief The documented defaults of datamunge_stats_BootstrapOptions. */
DATAMUNGE_C_API datamunge_stats_BootstrapOptions datamunge_stats_BootstrapOptions_default(void);

/** @brief Validates options as the C++ Bootstrap constructor does.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Bootstrap: confidence_level must be in
 *          (0,1)", "Bootstrap: num_resamples must be >=1"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_BootstrapOptions_validate(const datamunge_stats_BootstrapOptions* o);

/** @brief Releases the replicates of @p result (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_BootstrapResult_free(datamunge_stats_BootstrapResult* result);

/** @brief Releases the pivots of @p result (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_StudentizedBootstrapResult_free(datamunge_stats_StudentizedBootstrapResult* result);

/** @brief Summarizes @p count replicates (copied into the result) with optional jackknife values
 *         for BCa (BCa equals the percentile interval unless 0 < #{replicate < estimate} < count
 *         and at least two jackknife values are given).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Bootstrap: replicates must not be empty",
 *          "Bootstrap: confidence level must be in (0,1)"); DATAMUNGE_DOMAIN_ERROR ("Bootstrap:
 *          statistic must be finite"); DATAMUNGE_OVERFLOW ("Bootstrap: summary exceeds finite
 *          double range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_bootstrap_summary(double estimate, const double* replicates,
                                                                   size_t count, const double* jackknife,
                                                                   size_t jackknife_count, double confidence_level,
                                                                   datamunge_stats_BootstrapResult* out);

/** @brief Bootstrap of @p statistic on @p sample with the default engine.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Bootstrap::run: sample must not be empty");
 *          the summary errors; or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_Bootstrap_run(const datamunge_stats_BootstrapOptions* options,
                                                               const double* sample, size_t n,
                                                               datamunge_stats_SampleStatistic statistic,
                                                               void* userdata, datamunge_stats_BootstrapResult* out);

/** @brief datamunge_stats_Bootstrap_run() drawing indices from the caller's @p source. */
DATAMUNGE_C_API datamunge_status datamunge_stats_Bootstrap_run_with_source(
    const datamunge_stats_BootstrapOptions* options, const double* sample, size_t n,
    datamunge_stats_SampleStatistic statistic, void* userdata, datamunge_random_Source* source,
    datamunge_stats_BootstrapResult* out);

/** @brief Bootstrap-t interval with the default engine.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Bootstrap-t: need a nonempty sample and at
 *          least two resamples"); DATAMUNGE_DOMAIN_ERROR ("Bootstrap: statistic must be finite",
 *          "Bootstrap-t: original standard error must be positive and finite", "Bootstrap-t:
 *          replicate standard error must be nonnegative and finite", "Bootstrap-t: fewer than two
 *          retained pivots"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY; or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_Bootstrap_run_studentized(
    const datamunge_stats_BootstrapOptions* options, const double* sample, size_t n,
    datamunge_stats_SampleStatistic statistic, void* statistic_userdata,
    datamunge_stats_SampleStatistic standard_error, void* standard_error_userdata,
    datamunge_stats_StudentizedBootstrapResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_BOOTSTRAP_H */
