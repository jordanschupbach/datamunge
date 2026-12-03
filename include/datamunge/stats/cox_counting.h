/** @file cox_counting.h
 *  @brief Counting-process (start, stop] Cox regression with strata, cluster-robust variance,
 *         Schoenfeld-residual tests of proportional hazards, and martingale/deviance residuals.
 *
 *  Covariates are an n x p matrix view (one row per record). Within each stratum the records are
 *  swept in decreasing stop and start time; records with tied times keep their input order (a
 *  stable sort). Library-allocated results are released with the matching `_clear` function.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) for invalid inputs, with the C++
 *  messages ("fit_cox_counting: need one nonempty covariate row per record", "fit_cox_counting:
 *  need one stratum label per record", "fit_cox_counting: need one cluster label per record",
 *  "fit_cox_counting: unknown tie method", "<caller>: intervals need finite start < stop",
 *  "<caller>: covariates must be finite", "fit_cox_counting: no events", ...);
 *  DATAMUNGE_RUNTIME_ERROR (std::runtime_error) for fits that cannot be computed ("fit_cox_counting:
 *  information matrix is singular", "fit_cox_counting: step halving failed",
 *  "test_proportional_hazards: joint information is singular", "test_proportional_hazards: residual
 *  scaling matrix is singular"); DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/cox_counting.hpp (CountingRecord, ChiSquareTest, CoxCountingOptions,
 *  CoxBaseline, CoxCountingFit, fit_cox_counting(), TimeTransform, ProportionalHazardsTest,
 *  test_proportional_hazards(), CoxResiduals, cox_residuals()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_COX_COUNTING_H
#define DATAMUNGE_STATS_COX_COUNTING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/survival.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One (start, stop] at-risk interval (C++ CountingRecord, layout-identical). */
typedef struct datamunge_stats_CountingRecord {
  double start; /**< Entry time; the record is at risk on (start, stop]. */
  double stop;  /**< Exit time, greater than start. */
  bool event;   /**< True if the interval ends with an event. */
} datamunge_stats_CountingRecord;

/** @brief A chi-square test (C++ ChiSquareTest, layout-identical). */
typedef struct datamunge_stats_ChiSquareTest {
  double statistic;          /**< Chi-square statistic. */
  size_t degrees_of_freedom; /**< Degrees of freedom. */
  double p_value;            /**< Upper-tail p-value. */
} datamunge_stats_ChiSquareTest;

/** @brief Options of the counting-process Cox functions (C++ CoxCountingOptions). */
typedef struct datamunge_stats_CoxCountingOptions {
  datamunge_stats_CoxTies ties; /**< Tie approximation and baseline hazard increments. */
  size_t max_iterations;        /**< Maximum Newton updates. */
  double tolerance;             /**< Relative change in the log partial likelihood that stops iteration. */
  const int* strata;            /**< Stratum label per record, or NULL when n_strata is 0. */
  size_t n_strata;              /**< Number of stratum labels (0: one stratum). */
  const int* clusters;          /**< Cluster label per record, or NULL when n_clusters is 0. */
  size_t n_clusters;            /**< Number of cluster labels (0: no robust variance). */
} datamunge_stats_CoxCountingOptions;

/** @brief Defaults: Efron ties, 30 iterations, tolerance 1e-9, no strata or clusters. */
DATAMUNGE_C_API datamunge_stats_CoxCountingOptions datamunge_stats_CoxCountingOptions_init(void);

/** @brief Breslow-type cumulative baseline hazard of one stratum (C++ CoxBaseline). */
typedef struct datamunge_stats_CoxBaseline {
  int stratum;               /**< Stratum label (0 when unstratified). */
  size_t n_event_times;      /**< Number of distinct event times. */
  double* event_times;       /**< Distinct event times, increasing. */
  double* cumulative_hazard; /**< Cumulative baseline hazard at each event time. */
} datamunge_stats_CoxBaseline;

/** @brief A counting-process Cox fit (C++ CoxCountingFit). Arrays are library-allocated by
 *         datamunge_stats_fit_cox_counting() and released by datamunge_stats_CoxCountingFit_clear().
 *         Other functions only read a fit, so callers may also fill one with their own arrays. */
typedef struct datamunge_stats_CoxCountingFit {
  size_t p;                                       /**< Number of covariates. */
  double* coefficients;                           /**< p log hazard ratios. */
  double* standard_errors;                        /**< p model-based standard errors. */
  double* covariance;                             /**< p x p inverse information (row-major). */
  double* reference;                              /**< p covariate column means (the baseline profile). */
  double log_likelihood;                          /**< Log partial likelihood at the estimate. */
  double null_log_likelihood;                     /**< Log partial likelihood at zero. */
  datamunge_stats_ChiSquareTest likelihood_ratio; /**< Likelihood-ratio test. */
  datamunge_stats_ChiSquareTest wald;             /**< Wald test. */
  datamunge_stats_ChiSquareTest score;            /**< Score test. */
  size_t iterations;                              /**< Newton updates taken. */
  bool converged;                                 /**< True if the tolerance was met. */
  size_t events;                                  /**< Number of events. */
  size_t n_baselines;                             /**< Number of strata. */
  datamunge_stats_CoxBaseline* baselines;         /**< One baseline per stratum, by increasing label. */
  double* robust_covariance;                      /**< p x p cluster-robust covariance, or NULL without clusters. */
  double* robust_standard_errors;                 /**< p robust standard errors, or NULL without clusters. */
  datamunge_stats_ChiSquareTest robust_wald;      /**< Robust Wald test ({0, 0, 1} without clusters). */
  size_t clusters;                                /**< Number of distinct clusters (0 without clusters). */
} datamunge_stats_CoxCountingFit;

/** @brief Releases the arrays of a library-allocated fit and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_CoxCountingFit_clear(datamunge_stats_CoxCountingFit* fit);

/** @brief Fits a counting-process Cox model by step-halving Newton iteration (C++ fit_cox_counting()).
 *  @param records n intervals.  @param n Their number.
 *  @param covariates n x p covariate rows (p >= 1).
 *  @param options Options (NULL: defaults).  @param out Receives the fit (empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_cox_counting(const datamunge_stats_CountingRecord* records,
                                                                 size_t n, datamunge_cmat_f64 covariates,
                                                                 const datamunge_stats_CoxCountingOptions* options,
                                                                 datamunge_stats_CoxCountingFit* out);

/** @brief Predicted survival beyond @p time for a covariate profile in a stratum
 *         (C++ CoxCountingFit::predict_survival()).
 *  @param fit Fit (coefficients, reference and baselines are read).
 *  @param time Nonnegative time.  @param covariates Profile.  @param n Its length (must be fit->p).
 *  @param stratum Stratum label.  @param out Receives the probability.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("CoxCountingFit::predict_survival: invalid time
 *          or covariates", "CoxCountingFit::predict_survival: unknown stratum"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_CoxCountingFit_predict_survival(
    const datamunge_stats_CoxCountingFit* fit, double time, const double* covariates, size_t n, int stratum,
    double* out);

/** @brief Time scale of the proportional-hazards test (C++ TimeTransform). */
typedef enum datamunge_stats_TimeTransform {
  DATAMUNGE_STATS_TIME_TRANSFORM_KM = 0,       /**< 1 - S(t-) from the pooled Kaplan-Meier curve. */
  DATAMUNGE_STATS_TIME_TRANSFORM_RANK = 1,     /**< Average rank of the time among all records. */
  DATAMUNGE_STATS_TIME_TRANSFORM_IDENTITY = 2, /**< The time itself. */
  DATAMUNGE_STATS_TIME_TRANSFORM_LOG = 3       /**< Natural logarithm of the time. */
} datamunge_stats_TimeTransform;

/** @brief Schoenfeld-residual tests of proportional hazards (C++ ProportionalHazardsTest).
 *         Arrays are library-allocated; release with datamunge_stats_ProportionalHazardsTest_clear(). */
typedef struct datamunge_stats_ProportionalHazardsTest {
  size_t p;                             /**< Number of covariates. */
  datamunge_stats_ChiSquareTest* terms; /**< p one-degree-of-freedom tests. */
  datamunge_stats_ChiSquareTest global; /**< Joint test of all columns. */
  size_t n_events;                      /**< Number of residual rows (events). */
  size_t* event_records;                /**< Record index of each row (rows by stratum, time, index). */
  int* event_strata;                    /**< Stratum label of each row. */
  double* event_times;                  /**< Event time of each row. */
  double* transformed_times;            /**< g(t) of each row, before centering. */
  double* schoenfeld;                   /**< n_events x p Schoenfeld residuals (row-major). */
  double* scaled_schoenfeld;            /**< n_events x p scaled residuals; NaN where a column is constant in the stratum. */
} datamunge_stats_ProportionalHazardsTest;

/** @brief Releases the arrays of a test result and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_ProportionalHazardsTest_clear(datamunge_stats_ProportionalHazardsTest* test);

/** @brief Grambsch-Therneau test of proportional hazards, as R's `cox.zph`
 *         (C++ test_proportional_hazards()).
 *  @param records n intervals.  @param n Their number.  @param covariates n x p rows.
 *  @param coefficients The fitted coefficients.  @param n_coefficients Their number (must be p).
 *  @param options Ties and strata (NULL: defaults).  @param transform Time scale.
 *  @param out Receives the result (empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_test_proportional_hazards(
    const datamunge_stats_CountingRecord* records, size_t n, datamunge_cmat_f64 covariates,
    const double* coefficients, size_t n_coefficients, const datamunge_stats_CoxCountingOptions* options,
    datamunge_stats_TimeTransform transform, datamunge_stats_ProportionalHazardsTest* out);

/** @brief Martingale and deviance residuals of a fit (C++ cox_residuals()).
 *  @param records n intervals.  @param n Their number.  @param covariates n x fit->p rows.
 *  @param fit Fit (coefficients, reference and baselines are read).
 *  @param options Strata (NULL: one stratum).
 *  @param martingale Receives n martingale residuals (caller buffer).
 *  @param deviance Receives n deviance residuals (caller buffer).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("cox_residuals: records, covariates and fit do
 *          not match", "cox_residuals: one stratum label per record", a predict_survival error). */
DATAMUNGE_C_API datamunge_status datamunge_stats_cox_residuals(const datamunge_stats_CountingRecord* records, size_t n,
                                                              datamunge_cmat_f64 covariates,
                                                              const datamunge_stats_CoxCountingFit* fit,
                                                              const datamunge_stats_CoxCountingOptions* options,
                                                              double* martingale, double* deviance);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_COX_COUNTING_H */
