/** @file fine_gray.h
 *  @brief Fine-Gray proportional subdistribution hazards regression for competing risks, with
 *         IPCW-weighted Breslow partial likelihood, Newton fitting with step halving and the
 *         censoring-corrected sandwich variance (as R's cmprsk::crr).
 *
 *  C++: datamunge/stats/fine_gray.hpp wraps this API (fit_fine_gray, FineGrayFit::predict_incidence).
 */
#ifndef DATAMUNGE_STATS_FINE_GRAY_H
#define DATAMUNGE_STATS_FINE_GRAY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/multistate.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Fitting controls (C++ FineGrayOptions; defaults cause 1, no groups, 0.95, 50, 1e-10). */
typedef struct datamunge_stats_FineGrayOptions {
  int cause;                    /**< Cause of interest. */
  const int* censoring_groups;  /**< Optional group label per observation (NULL for one group). */
  size_t n_censoring_groups;    /**< Number of labels (0 or n). */
  double confidence;            /**< Coverage of hazard-ratio intervals. */
  size_t max_iterations;        /**< Newton iteration limit. */
  double tolerance;             /**< Relative log-likelihood change that stops iteration. */
} datamunge_stats_FineGrayOptions;

/** @brief Fitted model (C++ FineGrayFit); release with datamunge_stats_FineGrayFit_clear().
 *  Arrays are library-allocated; p-vectors have p entries, matrices are p x p row-major. */
typedef struct datamunge_stats_FineGrayFit {
  size_t p;                           /**< Number of covariates. */
  double* coefficients;               /**< Log subdistribution hazard ratios. */
  double* standard_errors;            /**< Robust (sandwich) standard errors. */
  double* covariance;                 /**< Robust covariance (p x p). */
  double* information;                /**< Observed information (p x p). */
  double* hazard_ratios;              /**< exp(beta). */
  double* hazard_ratio_lower;         /**< Lower Wald interval ends. */
  double* hazard_ratio_upper;         /**< Upper Wald interval ends. */
  double* p_values;                   /**< Two-sided Wald p-values. */
  double log_likelihood;              /**< Weighted log partial likelihood (Breslow ties). */
  double null_log_likelihood;         /**< Its value at zero. */
  double* event_times;                /**< Distinct failure times from the cause, increasing. */
  double* baseline_cumulative_hazard; /**< Cumulative subdistribution hazard at covariates zero. */
  size_t n_events;                    /**< Length of event_times and baseline_cumulative_hazard. */
  size_t iterations;                  /**< Newton iterations. */
  int converged;                      /**< Nonzero if the tolerance was met. */
} datamunge_stats_FineGrayFit;

/** @brief The C++ default options.
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_FineGrayOptions datamunge_stats_FineGrayOptions_default(void);

/** @brief Releases the arrays of @p fit and zeroes it (NULL is allowed).
 *  @param fit The fit. */
DATAMUNGE_C_API void datamunge_stats_FineGrayFit_clear(datamunge_stats_FineGrayFit* fit);

/** @brief Fits the Fine-Gray model.
 *  @param observations n observations (time, cause; cause 0 is censoring).  @param n Their number.
 *  @param covariates n x p covariate matrix.
 *  @param options Controls.
 *  @param out Receives the fit (overwritten without freeing).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_fine_gray: need one nonempty covariate row per
 *          observation", "...: need one censoring group per observation", "...: invalid confidence or
 *          cause", "...: invalid time or cause", "...: covariates must be finite", "...: no failures from the
 *          cause"); DATAMUNGE_RUNTIME_ERROR ("fit_fine_gray: information matrix is singular", "fit_fine_gray:
 *          step halving failed"); or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_fine_gray(const datamunge_stats_CompetingRiskObservation* observations,
                                                               size_t n, datamunge_cmat_f64 covariates,
                                                               const datamunge_stats_FineGrayOptions* options,
                                                               datamunge_stats_FineGrayFit* out);

/** @brief Cumulative incidence 1 - exp(-H0(time) exp(x beta)) of a fitted model.
 *  @param fit The fit.  @param time The time.
 *  @param covariates Covariate values.  @param n_covariates Their number (must equal fit->p).
 *  @param out Receives the incidence.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("FineGrayFit::predict_incidence: wrong covariate length"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_FineGrayFit_predict_incidence(const datamunge_stats_FineGrayFit* fit,
                                                                               double time, const double* covariates,
                                                                               size_t n_covariates, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_FINE_GRAY_H */
