/** @file u_statistic.h
 *  @brief Complete and randomly incomplete U-statistics with conditional projections, a
 *         delete-one jackknife, Monte Carlo calibration paths and exact two-point laws.
 *
 *  Complete fits enumerate every m-subset in lexicographic order. Incomplete fits draw each
 *  tuple by a partial Fisher-Yates pass over a persistent index permutation, with library
 *  uniform_u64 draws over an MT19937-64 engine seeded per call.
 *
 *  C++: datamunge/stats/u_statistic.hpp wraps this API (it builds the DataFrame tables).
 *
 *  Reference: W. Hoeffding (1948), A class of statistics with asymptotically normal
 *  distribution, Annals of Mathematical Statistics 19(3), 293-325; G. Blom (1976), Some
 *  properties of incomplete U-statistics, Biometrika 63(3), 573-580.
 */
#ifndef DATAMUNGE_STATS_U_STATISTIC_H
#define DATAMUNGE_STATS_U_STATISTIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/resample_types.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Enumeration or random-subset settings (C++ defaults: 0, 42). */
typedef struct datamunge_stats_UStatisticOptions {
  size_t max_terms; /**< 0 enumerates every m-subset; positive B draws B subsets. */
  uint64_t seed;    /**< MT19937-64 seed for incomplete draws. */
} datamunge_stats_UStatisticOptions;

/** @brief A validated U-statistic configuration. */
typedef struct datamunge_stats_UStatistic {
  size_t degree;                             /**< Kernel degree m (at least 1). */
  datamunge_stats_UStatisticOptions options; /**< Enumeration settings. */
} datamunge_stats_UStatistic;

/** @brief Estimate and legacy first-projection variance diagnostics. */
typedef struct datamunge_stats_UStatisticResult {
  double estimate;       /**< Mean of evaluated kernel values. */
  double zeta1;          /**< Sample variance of the covered conditional means (0 below two). */
  double variance;       /**< m^2 zeta1 / n. */
  double standard_error; /**< sqrt(max(0, variance)). */
  size_t degree;         /**< Kernel degree. */
  size_t num_terms;      /**< Kernel evaluations. */
  bool complete;         /**< Whether every subset was enumerated. */
} datamunge_stats_UStatisticResult;

/** @brief Library-owned analysis; release with datamunge_stats_UStatisticAnalysis_free().
 *  Per-observation arrays have n entries. When terms were recorded, term k has its indices
 *  and observations at [k m, (k + 1) m) of term_indices / term_values. */
typedef struct datamunge_stats_UStatisticAnalysis {
  datamunge_stats_UStatisticResult result; /**< Estimate and projection fields. */
  size_t n;                                /**< Sample size. */
  double* inclusions;                      /**< Evaluations containing each observation. */
  double* conditional_mean;                /**< Mean kernel value over them (NaN if uncovered). */
  double* leave_one_out;                   /**< Delete-one estimate (NaN unless complete with n > m). */
  double* pseudo_value;                    /**< Jackknife pseudo-value (NaN unless complete with n > m). */
  double kernel_variance;                  /**< Conditional variance of one subset value (NaN for B = 1). */
  double monte_carlo_variance;             /**< 0 when complete, else kernel_variance / B. */
  double jackknife_variance;               /**< Delete-one variance (NaN unless complete with n > m). */
  size_t term_count;                       /**< Recorded terms (0 when not recorded). */
  double* term_indices;                    /**< Zero-based sample indices per recorded term. */
  double* term_values;                     /**< Observations per recorded term. */
  double* term_kernel;                     /**< Kernel value per recorded term. */
} datamunge_stats_UStatisticAnalysis;

/** @brief Columns of the exact two-point law (n + 1 rows); release with
 *         datamunge_stats_UStatisticLaw_free(). */
typedef struct datamunge_stats_UStatisticLaw {
  size_t rows;                 /**< n + 1. */
  double* high_count;          /**< Number K of high observations. */
  double* probability;         /**< Normalized Binomial(n, p) mass of K. */
  double* estimate;            /**< U conditional on K. */
  size_t sample_size;          /**< n. */
  double target;               /**< Population E[h]. */
  double mean;                 /**< Finite-sample expectation of U. */
  double variance;             /**< Exact finite-sample variance of U. */
  double first_order_variance; /**< m^2 zeta1 / n from the population projections. */
} datamunge_stats_UStatisticLaw;

/** @brief Releases an analysis and zeroes it (NULL is accepted).  @param a The analysis. */
DATAMUNGE_C_API void datamunge_stats_UStatisticAnalysis_free(datamunge_stats_UStatisticAnalysis* a);

/** @brief Releases a law and zeroes it (NULL is accepted).  @param law The law. */
DATAMUNGE_C_API void datamunge_stats_UStatisticLaw_free(datamunge_stats_UStatisticLaw* law);

/** @brief Validates and stores a configuration.
 *  @param u Receives the configuration.  @param degree Kernel degree.  @param options Settings.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("UStatistic: degree must be >= 1"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_UStatistic_init(datamunge_stats_UStatistic* u, size_t degree,
                                                                 datamunge_stats_UStatisticOptions options);

/** @brief Fits the U-statistic with per-observation diagnostics.
 *  @param u Configuration.
 *  @param sample Finite observations.  @param n Their number (at least the degree).
 *  @param kernel Symmetric finite-valued kernel.  @param userdata Passed to @p kernel.
 *  @param record_terms Nonzero to record every evaluated tuple.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("UStatistic: degree must not exceed
 *          sample size", "UStatistic: sample values must be finite", "UStatistic: kernel
 *          values must be finite"); DATAMUNGE_OVERFLOW ("UStatistic: complete term count
 *          exceeds size_t; use max_terms"); the kernel's failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_UStatistic_analyze(const datamunge_stats_UStatistic* u,
                                                                    const double* sample, size_t n,
                                                                    datamunge_stats_SymmetricKernel kernel,
                                                                    void* userdata, int record_terms,
                                                                    datamunge_stats_UStatisticAnalysis* out);

/** @brief The one-row summary of an analysis, in the column order n, degree, terms,
 *         complete, covered_rows, estimate, projection_se, jackknife_se, conditional_mc_se,
 *         kernel_variance.
 *  @param result The analysis result.  @param inclusions Inclusion counts.  @param n Rows.
 *  @param kernel_variance Kernel variance.  @param monte_carlo_variance Monte Carlo variance.
 *  @param jackknife_variance Jackknife variance.  @param out Receives the 10 values. */
DATAMUNGE_C_API void datamunge_stats_u_statistic_summary(const datamunge_stats_UStatisticResult* result,
                                                         const double* inclusions, size_t n, double kernel_variance,
                                                         double monte_carlo_variance, double jackknife_variance,
                                                         double* out);

/** @brief Calibrates incomplete-fit Monte Carlo error against the complete fit.
 *  @param u Configuration (its max_terms is ignored; seeds are options.seed + r).
 *  @param sample Finite observations.  @param n Their number.
 *  @param kernel Symmetric kernel.  @param userdata Passed to @p kernel.
 *  @param budgets Positive term counts.  @param nbudgets Their number (at least one).
 *  @param repetitions Positive runs per budget.
 *  @param out Receives 8 * @p nbudgets values, column-major: terms, repetitions,
 *         complete_estimate, mean_estimate, bias_to_complete, rmse_to_complete,
 *         expected_rmse, mean_estimated_mc_variance.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("UStatistic::incomplete_path: positive
 *          budgets and repetitions required"); otherwise as datamunge_stats_UStatistic_analyze(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_UStatistic_incomplete_path(
    const datamunge_stats_UStatistic* u, const double* sample, size_t n, datamunge_stats_SymmetricKernel kernel,
    void* userdata, const size_t* budgets, size_t nbudgets, size_t repetitions, double* out);

/** @brief Exact law of the complete U-statistic for i.i.d. draws from {low, high}.
 *  @param u Configuration (settings ignored).
 *  @param n Sample size (at least the degree, below SIZE_MAX).
 *  @param low First population value.  @param high Second value (distinct, finite).
 *  @param p Probability of @p high, in [0, 1].
 *  @param kernel Symmetric kernel.  @param userdata Passed to @p kernel.
 *  @param out Receives the law (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("UStatistic::two_point_law: invalid
 *          population or sample size", "UStatistic: kernel values must be finite"); the
 *          kernel's failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_UStatistic_two_point_law(const datamunge_stats_UStatistic* u,
                                                                          size_t n, double low, double high, double p,
                                                                          datamunge_stats_SymmetricKernel kernel,
                                                                          void* userdata,
                                                                          datamunge_stats_UStatisticLaw* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_U_STATISTIC_H */
