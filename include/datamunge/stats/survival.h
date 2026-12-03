/** @file survival.h
 *  @brief Kaplan-Meier estimates and plot, Prentice-Wilcoxon scores and test, and Cox
 *         proportional-hazards fits on common tied-time risk sets.
 *
 *  Observations are visited in ascending time order (a stable sort, so tied records keep their
 *  input order). Library-allocated outputs are released with the matching `_clear` function.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) for invalid inputs ("survival: no
 *  observations", "survival: times must be finite and nonnegative", ...); DATAMUNGE_RUNTIME_ERROR
 *  (std::runtime_error) for Cox fits that cannot be computed; DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/survival.hpp (SurvivalObservation, KaplanMeierPoint,
 *  KaplanMeierEstimate, kaplan_meier(), kaplan_meier_plot(), prentice_wilcoxon_scores(),
 *  prentice_wilcoxon_test(), CoxTies, CoxPHFit, cox_ph()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_SURVIVAL_H
#define DATAMUNGE_STATS_SURVIVAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One right-censored follow-up record (C++ SurvivalObservation, layout-identical). */
typedef struct datamunge_stats_SurvivalObservation {
  double time; /**< Finite nonnegative elapsed time. */
  bool event;  /**< True for an observed event, false for right censoring. */
} datamunge_stats_SurvivalObservation;

/** @brief Product-limit summary at one distinct time (C++ KaplanMeierPoint, layout-identical). */
typedef struct datamunge_stats_KaplanMeierPoint {
  double time;           /**< Follow-up time. */
  size_t at_risk;        /**< Number at risk immediately before this time. */
  size_t events;         /**< Observed events at this time. */
  size_t censored;       /**< Censored records at this time. */
  double survival;       /**< Product-limit survival estimate. */
  double standard_error; /**< Greenwood standard error. */
} datamunge_stats_KaplanMeierPoint;

/** @brief A Kaplan-Meier curve (C++ KaplanMeierEstimate); points are library-allocated. */
typedef struct datamunge_stats_KaplanMeierEstimate {
  datamunge_stats_KaplanMeierPoint* points; /**< One point per distinct time, ascending. */
  size_t n_points;                          /**< Number of points. */
  bool has_median;                          /**< Whether survival reached 0.5. */
  double median_time;                       /**< First time survival is at most 0.5 (if has_median). */
} datamunge_stats_KaplanMeierEstimate;

/** @brief Releases the points of an estimate and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_KaplanMeierEstimate_clear(datamunge_stats_KaplanMeierEstimate* estimate);

/** @brief Kaplan-Meier product-limit estimate with Greenwood standard errors (C++ kaplan_meier()).
 *  @param observations Follow-up records.  @param n Their number.
 *  @param out Receives the estimate (empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kaplan_meier(const datamunge_stats_SurvivalObservation* observations,
                                                             size_t n, datamunge_stats_KaplanMeierEstimate* out);

/** @brief Draws step curves with censoring marks (C++ kaplan_meier_plot()).
 *  @param p Builder (normally an empty plot).
 *  @param estimates Curves (only their points are read).  @param n Number of curves.
 *  @param labels Legend labels, one per curve, or NULL / 0 for "Group 1", "Group 2", ...
 *  @param n_labels Number of labels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("survival plot: empty estimates or label count
 *          mismatch", "survival plot: empty curve"), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kaplan_meier_plot(datamunge_plot_PlotBuilder* p,
                                                                  const datamunge_stats_KaplanMeierEstimate* estimates,
                                                                  size_t n, const datamunge_text* labels,
                                                                  size_t n_labels);

/** @brief Prentice-Wilcoxon (Peto-Peto) scores in input order (C++ prentice_wilcoxon_scores()).
 *  @param scores Receives n scores (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_prentice_wilcoxon_scores(
    const datamunge_stats_SurvivalObservation* observations, size_t n, double* scores);

/** @brief Two-sample Prentice-Wilcoxon test, normal approximation (C++ prentice_wilcoxon_test()).
 *  @param out Receives the result (its method label is allocated; release with
 *             datamunge_stats_HypothesisTestResult_clear()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("hypothesis test: invalid alternative",
 *          "Prentice-Wilcoxon: both groups are required", "Prentice-Wilcoxon: no pooled score
 *          variation", a survival error) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_prentice_wilcoxon_test(
    const datamunge_stats_SurvivalObservation* x, size_t nx, const datamunge_stats_SurvivalObservation* y, size_t ny,
    datamunge_stats_Alternative alternative, datamunge_stats_HypothesisTestResult* out);

/** @brief Tied-event approximation of a Cox fit (C++ CoxTies). */
typedef enum datamunge_stats_CoxTies {
  DATAMUNGE_STATS_COX_TIES_EFRON = 0,  /**< Efron. */
  DATAMUNGE_STATS_COX_TIES_BRESLOW = 1 /**< Breslow. */
} datamunge_stats_CoxTies;

/** @brief A Cox proportional-hazards fit (C++ CoxPHFit); arrays are library-allocated by
 *         datamunge_stats_cox_ph() and released by datamunge_stats_CoxPHFit_clear(). */
typedef struct datamunge_stats_CoxPHFit {
  datamunge_stats_CoxTies ties;            /**< Tie approximation. */
  size_t p;                                /**< Number of covariates. */
  double* coefficients;                    /**< p log hazard ratios. */
  double* standard_errors;                 /**< p model-based standard errors. */
  double* reference;                       /**< p training covariate means. */
  size_t n_event_times;                    /**< Number of distinct event times. */
  double* event_times;                     /**< Distinct event times, ascending. */
  double* log_baseline_cumulative_hazard;  /**< Log cumulative hazard at each event time. */
  double log_likelihood;                   /**< Maximised partial log likelihood. */
  double null_log_likelihood;              /**< Partial log likelihood at zero coefficients. */
  size_t iterations;                       /**< Accepted Newton updates. */
} datamunge_stats_CoxPHFit;

/** @brief Releases the arrays of a fit and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_CoxPHFit_clear(datamunge_stats_CoxPHFit* fit);

/** @brief Fits a Cox model by damped Newton iteration (C++ cox_ph()).
 *  @param observations Follow-up records.  @param n Their number.
 *  @param covariates One row view per observation.  @param n_rows Number of rows.
 *  @param ties Tie approximation.  @param out Receives the fit (empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("cox_ph: supply one covariate row per observation
 *          and a valid tie method", "cox_ph: at least one event is required", "cox_ph: covariate rows
 *          must have matching widths and finite values", a survival error), DATAMUNGE_RUNTIME_ERROR
 *          ("cox_ph: a covariate is constant or cannot be scaled", "cox_ph: singular information
 *          matrix", "cox_ph: singular information or monotone likelihood", "cox_ph: Newton step is
 *          not finite", "cox_ph: estimates exceed the original scale's numeric range", "cox_ph: Newton
 *          iteration did not converge", "cox_ph: Newton step failed to improve the likelihood") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cox_ph(const datamunge_stats_SurvivalObservation* observations,
                                                       size_t n, const datamunge_cvec_f64* covariates, size_t n_rows,
                                                       datamunge_stats_CoxTies ties, datamunge_stats_CoxPHFit* out);

/** @brief Predicted survival beyond @p time for one covariate profile (C++ CoxPHFit::predict_survival()).
 *  @param fit The fit (reference and the hazard must have p and n_event_times entries).
 *  @param time Finite nonnegative time.  @param covariates Profile.  @param n Its length (must be p).
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("cox_ph: supply a finite nonnegative time and one
 *          finite value per covariate"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_CoxPHFit_predict_survival(const datamunge_stats_CoxPHFit* fit,
                                                                          double time, const double* covariates,
                                                                          size_t n, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SURVIVAL_H */
