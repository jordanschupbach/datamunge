/** @file mediation.h
 *  @brief Causal mediation analysis (Imai, Keele and Tingley): mediator and outcome regressions,
 *         the mediation formula for the average causal mediation and direct effects, and percentile
 *         bootstrap intervals.
 *
 *  C++: datamunge/causal/mediation.hpp wraps this API (mediation_analysis).
 */
#ifndef DATAMUNGE_CAUSAL_MEDIATION_H
#define DATAMUNGE_CAUSAL_MEDIATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Regression family (C++ MediationModel, same values). */
typedef enum datamunge_causal_MediationModel {
  DATAMUNGE_CAUSAL_MEDIATION_LINEAR = 0,  /**< Normal linear regression (least squares). */
  DATAMUNGE_CAUSAL_MEDIATION_LOGISTIC = 1 /**< Logistic regression for a 0/1 variable. */
} datamunge_causal_MediationModel;

/** @brief Options (C++ MediationOptions). */
typedef struct datamunge_causal_MediationOptions {
  datamunge_causal_MediationModel mediator_model; /**< Mediator regression. Default linear. */
  datamunge_causal_MediationModel outcome_model;  /**< Outcome regression. Default linear. */
  int interaction;          /**< Treatment-by-mediator term in the outcome model. Default 1. */
  double control_value;     /**< Treatment level a*. Default 0. */
  double treated_value;     /**< Treatment level a. Default 1. */
  size_t bootstrap;         /**< Bootstrap resamples (0 skips). Default 0. */
  uint64_t seed;            /**< SplitMix64 seed of the resampling. Default 20. */
  double confidence;        /**< Percentile interval level. Default 0.95. */
  size_t quadrature_points; /**< Gauss-Hermite nodes (linear mediator, logistic outcome). Default 40. */
} datamunge_causal_MediationOptions;

/** @brief One effect with its bootstrap summary (C++ MediationEffect). */
typedef struct datamunge_causal_MediationEffect {
  double estimate;       /**< Point estimate. */
  double standard_error; /**< Bootstrap standard deviation (NaN with fewer than two draws). */
  double lower;          /**< Lower percentile limit. */
  double upper;          /**< Upper percentile limit. */
} datamunge_causal_MediationEffect;

/** @brief Result (C++ MediationResult); release with datamunge_causal_MediationResult_clear(). */
typedef struct datamunge_causal_MediationResult {
  datamunge_causal_MediationEffect indirect_control;    /**< ACME delta(0). */
  datamunge_causal_MediationEffect indirect_treated;    /**< ACME delta(1). */
  datamunge_causal_MediationEffect direct_control;      /**< ADE zeta(0). */
  datamunge_causal_MediationEffect direct_treated;      /**< ADE zeta(1). */
  datamunge_causal_MediationEffect total;               /**< Total effect. */
  datamunge_causal_MediationEffect proportion_mediated; /**< indirect_treated / total. */
  double* mediator_coefficients;   /**< Intercept, treatment, covariates (library-allocated). */
  size_t n_mediator_coefficients;  /**< Their number. */
  double* outcome_coefficients;    /**< Intercept, treatment, mediator, [interaction], covariates. */
  size_t n_outcome_coefficients;   /**< Their number. */
  double mediator_sigma;           /**< Residual SD of a linear mediator model. */
  size_t bootstrap_failures;       /**< Resamples whose fits failed (skipped). */
} datamunge_causal_MediationResult;

/** @brief The documented defaults of datamunge_causal_MediationOptions. */
DATAMUNGE_C_API datamunge_causal_MediationOptions datamunge_causal_MediationOptions_default(void);

/** @brief Releases the coefficient arrays of @p result and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_causal_MediationResult_clear(datamunge_causal_MediationResult* result);

/** @brief Mediation analysis of outcome on treatment through mediator, adjusting for covariates.
 *  @param outcome Outcomes.  @param n_outcome Their number n.
 *  @param treatment Treatments.  @param n_treatment Their number (must be n).
 *  @param mediator Mediators.  @param n_mediator Their number (must be n).
 *  @param covariates n x pc covariates (0 columns for none; rows ignored then).
 *  @param options Options.  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mediation_analysis: input sizes differ", "...: inputs
 *          must be finite", "...: logistic models need 0/1 variables", "...: bad options", "...: more
 *          parameters than observations"); DATAMUNGE_RUNTIME_ERROR ("mediation_analysis: collinear
 *          regression design", "...: logistic fit diverges (separation)", "...: logistic fit did not
 *          converge"); DATAMUNGE_NO_MEMORY. Failed bootstrap fits are counted, not returned. */
DATAMUNGE_C_API datamunge_status datamunge_causal_mediation_analysis(
    const double* outcome, size_t n_outcome, const double* treatment, size_t n_treatment, const double* mediator,
    size_t n_mediator, datamunge_cmat_f64 covariates, const datamunge_causal_MediationOptions* options,
    datamunge_causal_MediationResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_MEDIATION_H */
