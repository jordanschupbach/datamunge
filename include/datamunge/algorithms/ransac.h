/** @file ransac.h
 *  @brief RANSAC line fitting: seeded index-pair hypotheses (MT19937-64 words through
 *         datamunge_random_uniform_u64), perpendicular-residual consensus, total-least-squares
 *         refit, iteration-count formulas and a synthetic fixture.
 *
 *  C++: datamunge/algorithms/ransac.hpp wraps this API (datamunge::algorithms::ransac_line_run,
 *  ransac_line_trace, ransac_line, ransac_required_iterations, ransac_pair_iterations,
 *  ransac_example_points).
 *
 *  Reference: Fischler and Bolles (1981), Random sample consensus.
 */
#ifndef DATAMUNGE_ALGORITHMS_RANSAC_H
#define DATAMUNGE_ALGORITHMS_RANSAC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (C++ defaults 1000000, 1000000, 10000000, 1000000; zero disables a cap). */
typedef struct datamunge_algorithms_RansacOptions {
  size_t max_points;         /**< Points. */
  size_t max_trials;         /**< Requested trials. */
  size_t max_distance_tests; /**< Residual tests. */
  size_t max_trace_entries;  /**< Mask entries plus one per trial record. */
} datamunge_algorithms_RansacOptions;

/** @brief A line a x + b y + c = 0 (a^2 + b^2 = 1) with its inlier mask. */
typedef struct datamunge_algorithms_RansacLine {
  double a;            /**< x coefficient. */
  double b;            /**< y coefficient. */
  double c;            /**< Intercept. */
  char* inliers;       /**< Inlier flags (mask_size entries; NULL when empty). */
  size_t mask_size;    /**< Number of flags (n, or 0). */
  size_t inlier_count; /**< Nonzero flags. */
  size_t trials;       /**< Attempted pairs. */
} datamunge_algorithms_RansacLine;

/** @brief Trial kind. */
typedef enum datamunge_algorithms_RansacTrialKind {
  DATAMUNGE_ALGORITHMS_RANSAC_DUPLICATE_INDEX = 0,   /**< Both draws picked the same point. */
  DATAMUNGE_ALGORITHMS_RANSAC_COINCIDENT_POINTS = 1, /**< Distinct points with equal coordinates. */
  DATAMUNGE_ALGORITHMS_RANSAC_SCORED = 2             /**< A hypothesis was scored. */
} datamunge_algorithms_RansacTrialKind;

/** @brief One attempted pair; a scored trial's mask is run->trial_masks[mask_offset .. + n). */
typedef struct datamunge_algorithms_RansacTrial {
  size_t iteration;                          /**< Trial index. */
  size_t first;                              /**< First sampled id. */
  size_t second;                             /**< Second sampled id. */
  datamunge_algorithms_RansacTrialKind kind; /**< Branch. */
  double a;                                  /**< Coefficient (0 when skipped). */
  double b;                                  /**< Coefficient (0 when skipped). */
  double c;                                  /**< Coefficient (0 when skipped). */
  size_t mask_offset;                        /**< Mask start in trial_masks. */
  size_t mask_size;                          /**< n for scored trials, else 0. */
  size_t count;                              /**< Consensus size. */
  bool improved;                             /**< Replaced the best consensus. */
} datamunge_algorithms_RansacTrial;

/** @brief Winner, refit and work. Release with datamunge_algorithms_RansacRun_free(). */
typedef struct datamunge_algorithms_RansacRun {
  datamunge_algorithms_RansacLine hypothesis; /**< Winning minimal model. */
  datamunge_algorithms_RansacLine line;       /**< TLS refit with a rescored mask. */
  bool found;                                 /**< A positive-consensus hypothesis exists. */
  bool refitted;                              /**< TLS refit ran (two or more inliers). */
  size_t winning_trial;                       /**< Winning trial (SIZE_MAX if none). */
  size_t draws;                               /**< Index draws (two per trial). */
  size_t distance_tests;                      /**< Residual tests. */
  size_t skipped_duplicates;                  /**< Equal-index trials. */
  size_t skipped_coincident;                  /**< Coincident-point trials. */
  datamunge_algorithms_RansacTrial* trials;   /**< Trial records (trace only). */
  size_t trial_count;                         /**< Number of records. */
  char* trial_masks;                          /**< Scored-trial masks. */
} datamunge_algorithms_RansacRun;

/** @brief Fits a line to (x[i], y[i]) by RANSAC over @p iterations index pairs, then refits.
 *  @param x X coordinates.
 *  @param y Y coordinates.
 *  @param n Number of points (fewer than two: nothing is sampled).
 *  @param threshold Finite nonnegative residual threshold.
 *  @param iterations Trials.
 *  @param seed MT19937-64 seed (C++ default 0).
 *  @param options Caps.
 *  @param capture Whether to record trials.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("RANSAC: shape/threshold", "RANSAC: nonfinite
 *          coordinate"); DATAMUNGE_LENGTH_ERROR ("RANSAC: input/trial capacity", "RANSAC: distance
 *          policy", "RANSAC: history policy"); DATAMUNGE_OVERFLOW ("RANSAC: geometric range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ransac_line(const double* x, const double* y, size_t n,
                                                                  double threshold, size_t iterations, uint64_t seed,
                                                                  const datamunge_algorithms_RansacOptions* options,
                                                                  bool capture, datamunge_algorithms_RansacRun* out);

/** @brief ceil(log(1 - p) / log(1 - w^s)) trials for success probability @p success_prob.
 *  @param inlier_fraction w in [0, 1].
 *  @param sample_size s (positive).
 *  @param success_prob p in [0, 1] (C++ default 0.99).
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_DOMAIN_ERROR ("RANSAC probability: no
 *          finite bound"); DATAMUNGE_LENGTH_ERROR ("RANSAC probability: count range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ransac_required_iterations(double inlier_fraction,
                                                                                 size_t sample_size,
                                                                                 double success_prob, size_t* out);

/** @brief Trials for exact without-replacement pair sampling with @p inliers of @p total good.
 *  @param inliers Good points.
 *  @param total Points (positive, at least inliers).
 *  @param success_prob Target probability (C++ default 0.99).
 *  @param out Receives the count.
 *  @return As datamunge_algorithms_ransac_required_iterations(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ransac_pair_iterations(size_t inliers, size_t total,
                                                                             double success_prob, size_t* out);

/** @brief Fixture: @p inliers points near y = 2x + 1 (x uniform on [0, 10), N(0, 0.05) noise),
 *         then @p outliers uniform on [0, 10) x [-20, 40); MT19937-64 words through the library
 *         samplers.
 *  @param inliers Inlier count (C++ default 80).
 *  @param outliers Outlier count (C++ default 40).
 *  @param seed Seed (C++ default 7).
 *  @param max_points Cap (C++ default 1000000; zero disables).
 *  @param x Receives x (free with datamunge_free(); NULL when empty).
 *  @param y Receives y.
 *  @param generated_inlier Receives generation labels.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("RANSAC fixture: allocation policy");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ransac_example_points(size_t inliers, size_t outliers,
                                                                            uint64_t seed, size_t max_points,
                                                                            double** x, double** y,
                                                                            char** generated_inlier);

/** @brief Releases a run and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_RansacRun_free(datamunge_algorithms_RansacRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RANSAC_H */
