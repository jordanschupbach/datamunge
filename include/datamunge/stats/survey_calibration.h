/** @file survey_calibration.h
 *  @brief Survey weight calibration (GREG/linear, raking and logit distances with bounds, by damped
 *         Newton on the convex dual) and iterative proportional fitting over categorical margins.
 *
 *  C++: datamunge/stats/survey_calibration.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_SURVEY_CALIBRATION_H
#define DATAMUNGE_STATS_SURVEY_CALIBRATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Calibration distance function. */
typedef enum datamunge_stats_CalibrationDistance {
  DATAMUNGE_STATS_CALIBRATION_LINEAR = 0, /**< g = 1 + x'lambda, truncated to the bounds. */
  DATAMUNGE_STATS_CALIBRATION_RAKING = 1, /**< g = exp(x'lambda), truncated to the bounds. */
  DATAMUNGE_STATS_CALIBRATION_LOGIT = 2   /**< g strictly inside finite bounds (L, U), L < 1 < U. */
} datamunge_stats_CalibrationDistance;

/** @brief Calibration controls (C++ CalibrationOptions). */
typedef struct datamunge_stats_CalibrationOptions {
  datamunge_stats_CalibrationDistance distance; /**< Distance (default linear). */
  double lower;          /**< Lower bound on g (default -inf). */
  double upper;          /**< Upper bound on g (default +inf). */
  double tolerance;      /**< Relative misfit tolerance (default 1e-9). */
  size_t max_iterations; /**< Newton iteration limit (default 50). */
} datamunge_stats_CalibrationOptions;

/** @brief Calibration result (C++ CalibrationResult); arrays are library-allocated, released by _clear(). */
typedef struct datamunge_stats_CalibrationResult {
  size_t n;                     /**< Number of units (weights and g). */
  double* weights;              /**< Calibrated weights w_i g_i. */
  double* g;                    /**< Adjustment factors. */
  size_t constraints;           /**< Number of constraints (achieved and residual). */
  double* achieved;             /**< Weighted totals after calibration. */
  double* residual;             /**< Achieved minus target. */
  double max_relative_residual; /**< max |r_j| / (1 + |T_j|). */
  size_t iterations;            /**< Iterations used. */
  int converged;                /**< Whether the tolerance was met. */
} datamunge_stats_CalibrationResult;

/** @brief One raking margin (C++ RakingMargin), borrowed. */
typedef struct datamunge_stats_RakingMargin {
  const size_t* categories; /**< Category index of each unit. */
  size_t categories_size;   /**< Number of entries in categories. */
  const double* totals;     /**< Population count of each category. */
  size_t totals_size;       /**< Number of categories. */
} datamunge_stats_RakingMargin;

/** @brief Raking controls (C++ RakingOptions). */
typedef struct datamunge_stats_RakingOptions {
  double tolerance;      /**< Largest relative margin error (default 1e-10). */
  size_t max_iterations; /**< Cycle limit (default 1000). */
} datamunge_stats_RakingOptions;

/** @brief Default calibration options. */
DATAMUNGE_C_API datamunge_stats_CalibrationOptions datamunge_stats_CalibrationOptions_default(void);
/** @brief Default raking options. */
DATAMUNGE_C_API datamunge_stats_RakingOptions datamunge_stats_RakingOptions_default(void);
/** @brief Releases the result arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_CalibrationResult_clear(datamunge_stats_CalibrationResult* r);

/** @brief Calibrates design weights to auxiliary totals.
 *  @param weights n positive design weights.
 *  @param auxiliary n x p auxiliary values.
 *  @param targets p population totals.
 *  @param options Controls, or NULL for the defaults.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, RUNTIME_ERROR (zero or dependent columns) or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_calibrate_weights(const double* weights, size_t n,
                                                                   datamunge_cmat_f64 auxiliary,
                                                                   const double* targets, size_t p,
                                                                   const datamunge_stats_CalibrationOptions* options,
                                                                   datamunge_stats_CalibrationResult* out);

/** @brief Rakes weights to categorical margins by iterative proportional fitting.
 *  @param options Controls, or NULL for the defaults.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_rake_weights(const double* weights, size_t n,
                                                              const datamunge_stats_RakingMargin* margins,
                                                              size_t margin_count,
                                                              const datamunge_stats_RakingOptions* options,
                                                              datamunge_stats_CalibrationResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SURVEY_CALIBRATION_H */
