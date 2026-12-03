/** @file sequential.h
 *  @brief Wald's sequential probability ratio test and a time-uniform confidence sequence for
 *         a bounded mean.
 *
 *  Both are plain value structs: initialise with the `_init` function, then feed observations.
 *
 *  C++: datamunge/stats/sequential.hpp wraps this API.
 *
 *  References: Wald (1945), doi:10.1214/aoms/1177731118; Howard, Ramdas, McAuliffe and Sekhon
 *  (2021), doi:10.1214/20-AOS1991.
 */
#ifndef DATAMUNGE_STATS_SEQUENTIAL_H
#define DATAMUNGE_STATS_SEQUENTIAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Decision reached by a sequential probability ratio test. */
typedef enum datamunge_stats_SequentialDecision {
  DATAMUNGE_STATS_SEQUENTIAL_CONTINUE = 0,          /**< Between the boundaries. */
  DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_NULL = 1,       /**< Lower boundary reached. */
  DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_ALTERNATIVE = 2 /**< Upper boundary reached. */
} datamunge_stats_SequentialDecision;

/** @brief State of Wald's SPRT. */
typedef struct datamunge_stats_SequentialProbabilityRatioTest {
  double lower_boundary;                       /**< Log null acceptance threshold. */
  double upper_boundary;                       /**< Log alternative acceptance threshold. */
  long double log_likelihood_ratio;            /**< Cumulative evidence (frozen at stopping). */
  datamunge_stats_SequentialDecision decision; /**< Absorbing stopping state. */
} datamunge_stats_SequentialProbabilityRatioTest;

/** @brief Sets Wald's boundaries log(beta/(1-alpha)) and log((1-beta)/alpha) and a zero ratio.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (alpha, beta outside (0,1) or alpha + beta >= 1). */
DATAMUNGE_C_API datamunge_status datamunge_stats_SequentialProbabilityRatioTest_init(
    datamunge_stats_SequentialProbabilityRatioTest* self, double alpha, double beta);

/** @brief Adds one log likelihood increment while the test is open (infinite increments allowed).
 *  @param out Receives the current decision.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (NaN increment). */
DATAMUNGE_C_API datamunge_status datamunge_stats_SequentialProbabilityRatioTest_observe(
    datamunge_stats_SequentialProbabilityRatioTest* self, double log_likelihood_ratio,
    datamunge_stats_SequentialDecision* out);

/** @brief Current window of a confidence sequence. */
typedef struct datamunge_stats_BoundedMeanInterval {
  size_t size;      /**< Observations incorporated. */
  int has_estimate; /**< Whether estimate is set (not before the first observation). */
  double estimate;  /**< Current sample mean. */
  double lower;     /**< Lower time-uniform bound. */
  double upper;     /**< Upper time-uniform bound. */
} datamunge_stats_BoundedMeanInterval;

/** @brief State of a normal-mixture confidence sequence for a bounded mean. */
typedef struct datamunge_stats_BoundedMeanConfidenceSequence {
  double lower;                  /**< Lower observation bound. */
  double upper;                  /**< Upper observation bound. */
  long double precision;         /**< Mixture precision on the unit-range scale. */
  long double log_error_penalty; /**< -2 log(1 - confidence). */
  size_t size;                   /**< Accepted observations. */
  long double mean;              /**< Running mean on the unit interval. */
} datamunge_stats_BoundedMeanConfidenceSequence;

/** @brief Initialises the sequence (C++ defaults: confidence .95, precision 1).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (invalid bounds, confidence or precision). */
DATAMUNGE_C_API datamunge_status datamunge_stats_BoundedMeanConfidenceSequence_init(
    datamunge_stats_BoundedMeanConfidenceSequence* self, double lower, double upper, double confidence_level,
    double mixture_precision);

/** @brief Incorporates one observation in [lower, upper].
 *  @param out Receives the updated interval (may be NULL).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (outside the bounds or nonfinite) or
 *          DATAMUNGE_OVERFLOW (count overflow). */
DATAMUNGE_C_API datamunge_status datamunge_stats_BoundedMeanConfidenceSequence_observe(
    datamunge_stats_BoundedMeanConfidenceSequence* self, double value, datamunge_stats_BoundedMeanInterval* out);

/** @brief The interval after all observations so far (the full range at time zero). */
DATAMUNGE_C_API datamunge_stats_BoundedMeanInterval datamunge_stats_BoundedMeanConfidenceSequence_current(
    const datamunge_stats_BoundedMeanConfidenceSequence* self);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SEQUENTIAL_H */
