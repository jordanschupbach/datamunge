/** @file nelson_aalen.h
 *  @brief Nelson-Aalen cumulative hazard with variance and pointwise confidence intervals,
 *         allowing delayed entry.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) for invalid inputs, with the C++
 *  messages ("nelson_aalen: no observations", "nelson_aalen: confidence must be in (0, 1)",
 *  "nelson_aalen: need one entry time per observation", "nelson_aalen: times must be finite and
 *  nonnegative", "nelson_aalen: entry times must be finite and below exit times");
 *  DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/nelson_aalen.hpp (HazardTies, HazardInterval, NelsonAalenOptions,
 *  NelsonAalenPoint, nelson_aalen()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_NELSON_AALEN_H
#define DATAMUNGE_STATS_NELSON_AALEN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/survival.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Handling of tied event times in the hazard increment (C++ HazardTies). */
typedef enum datamunge_stats_HazardTies {
  DATAMUNGE_STATS_HAZARD_TIES_NELSON_AALEN = 0,     /**< d/n with variance d/n^2. */
  DATAMUNGE_STATS_HAZARD_TIES_FLEMING_HARRINGTON = 1 /**< sum_j 1/(n-j) with variance sum_j 1/(n-j)^2. */
} datamunge_stats_HazardTies;

/** @brief Scale of the pointwise intervals for the cumulative hazard (C++ HazardInterval). */
typedef enum datamunge_stats_HazardInterval {
  DATAMUNGE_STATS_HAZARD_INTERVAL_LOG = 0,  /**< H exp(+-z se/H). */
  DATAMUNGE_STATS_HAZARD_INTERVAL_PLAIN = 1 /**< H +- z se, lower end truncated at 0. */
} datamunge_stats_HazardInterval;

/** @brief Options of datamunge_stats_nelson_aalen() (C++ NelsonAalenOptions). */
typedef struct datamunge_stats_NelsonAalenOptions {
  datamunge_stats_HazardTies ties;         /**< Tie handling. */
  datamunge_stats_HazardInterval interval; /**< Interval scale. */
  double confidence;                       /**< Interval coverage in (0, 1). */
  const double* entry;                     /**< Delayed-entry times, or NULL when n_entry is 0. */
  size_t n_entry;                          /**< Number of entry times (0: all enter at time 0). */
} datamunge_stats_NelsonAalenOptions;

/** @brief Cumulative hazard at one distinct time (C++ NelsonAalenPoint, layout-identical). */
typedef struct datamunge_stats_NelsonAalenPoint {
  double time;              /**< Follow-up time. */
  size_t at_risk;           /**< Number at risk just before the time. */
  size_t events;            /**< Events at the time. */
  size_t censored;          /**< Censorings at the time. */
  double increment;         /**< Hazard increment at the time. */
  double cumulative_hazard; /**< Cumulative hazard H(t). */
  double standard_error;    /**< Square root of the accumulated variance. */
  double lower;             /**< Lower interval end. */
  double upper;             /**< Upper interval end. */
  double survival;          /**< exp(-H(t)). */
} datamunge_stats_NelsonAalenPoint;

/** @brief Default options: Nelson-Aalen ties, log intervals, 95% coverage, no entry times. */
DATAMUNGE_C_API datamunge_stats_NelsonAalenOptions datamunge_stats_NelsonAalenOptions_init(void);

/** @brief Nelson-Aalen estimate of the cumulative hazard, as R's `survfit(...)$cumhaz`.
 *  @param observations Exit times and event indicators.  @param n Their number.
 *  @param options Options (NULL: defaults).
 *  @param points Caller buffer of at least @p n points; receives one point per distinct exit
 *         time in increasing order.
 *  @param n_points Receives the number of points written.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_nelson_aalen(const datamunge_stats_SurvivalObservation* observations,
                                                             size_t n, const datamunge_stats_NelsonAalenOptions* options,
                                                             datamunge_stats_NelsonAalenPoint* points,
                                                             size_t* n_points);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_NELSON_AALEN_H */
