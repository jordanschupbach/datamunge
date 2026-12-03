/** @file synthetic_control.h
 *  @brief Abadie-Diamond-Hainmueller synthetic control: simplex-constrained donor weights W
 *         minimising the V-weighted predictor discrepancy on standardised predictors, with the
 *         predictor importance V either fixed or chosen by Nelder-Mead (optim/nelder_mead.h) to
 *         minimise the outcome MSPE over the fit periods; plus in-space placebo inference.
 *
 *  Each predictor is divided by its standard deviation across the treated unit and donors
 *  (denominator J). For a V candidate, W solves the simplex-constrained quadratic program by an
 *  active-set method (an equality-constrained KKT solve on the free donors per step). V is
 *  searched from the uniform vector and, when the donor regression is solvable, from the
 *  normalised squared regression coefficients; each start is refined by restarts + 1
 *  Nelder-Mead runs on |V| (stopping early once a restart stalls).
 *
 *  Matrices are row-major. C++: datamunge/causal/synthetic_control.hpp (synthetic_control,
 *  synthetic_control_placebos) wraps this API.
 *
 *  References: Abadie and Gardeazabal (2003), The Economic Costs of Conflict, AER 93(1),
 *  doi:10.1257/000282803321455188; Abadie, Diamond and Hainmueller (2010), Synthetic Control
 *  Methods for Comparative Case Studies, JASA 105(490), doi:10.1198/jasa.2009.ap08746.
 */
#ifndef DATAMUNGE_CAUSAL_SYNTHETIC_CONTROL_H
#define DATAMUNGE_CAUSAL_SYNTHETIC_CONTROL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed panel. */
typedef struct datamunge_causal_SyntheticControlData {
  const double* treated_predictors; /**< k predictor values of the treated unit. */
  size_t predictor_count;           /**< k. */
  const double* donor_predictors;   /**< predictor_rows x donor_count donor predictors. */
  size_t predictor_rows;            /**< Rows of donor_predictors (must equal k). */
  size_t donor_count;               /**< J (columns of donor_predictors). */
  const double* treated_outcome;    /**< T outcome values of the treated unit. */
  size_t period_count;              /**< T. */
  const double* donor_outcomes;     /**< outcome_rows x outcome_cols donor outcomes. */
  size_t outcome_rows;              /**< Rows of donor_outcomes (must equal T). */
  size_t outcome_cols;              /**< Columns of donor_outcomes (must equal J). */
  const size_t* fit_periods;        /**< Pre-treatment rows whose fit chooses V. */
  size_t fit_count;                 /**< Number of fit periods. */
  size_t treatment_period;          /**< First post-treatment row. */
} datamunge_causal_SyntheticControlData;

/** @brief Controls. */
typedef struct datamunge_causal_SyntheticControlOptions {
  const double* predictor_weights; /**< Fixed nonnegative V diagonal (NULL/empty optimises V). */
  size_t predictor_weight_count;   /**< Its length (0 optimises V). */
  size_t restarts;                 /**< Nelder-Mead restarts from each start (default 3). */
  size_t max_iterations;           /**< Nelder-Mead iterations per run (default 4000). */
} datamunge_causal_SyntheticControlOptions;

/** @brief One fit. Release with datamunge_causal_SyntheticControlFit_free(). */
typedef struct datamunge_causal_SyntheticControlFit {
  double* weights;              /**< J donor weights (nonnegative, summing to 1). */
  size_t donor_count;           /**< J. */
  double* predictor_weights;    /**< k predictor weights V (summing to 1). */
  double* synthetic_predictors; /**< k synthetic predictor values X0 W. */
  size_t predictor_count;       /**< k. */
  double* synthetic;            /**< T synthetic outcomes Y0 W. */
  double* gap;                  /**< T treated-minus-synthetic gaps. */
  size_t period_count;          /**< T. */
  double predictor_loss;        /**< V-weighted squared standardised predictor discrepancy. */
  double fit_mspe;              /**< Mean squared gap over the fit periods. */
  double pre_rmspe;             /**< Root mean squared gap before the treatment period. */
  double post_rmspe;            /**< Root mean squared gap from the treatment period on. */
  double rmspe_ratio;           /**< post_rmspe / pre_rmspe. */
} datamunge_causal_SyntheticControlFit;

/** @brief Placebo study. Release with datamunge_causal_SyntheticControlPlacebos_free(). */
typedef struct datamunge_causal_SyntheticControlPlacebos {
  datamunge_causal_SyntheticControlFit treated;   /**< The actual treated unit's fit. */
  datamunge_causal_SyntheticControlFit* placebos; /**< Fit with donor j treated (J entries). */
  size_t placebo_count;                           /**< J. */
  size_t* included;                               /**< Donors passing the pre-period fit filter. */
  size_t included_count;                          /**< Number of included placebos. */
  double p_value; /**< (1 + included with ratio >= treated ratio) / (1 + included). */
} datamunge_causal_SyntheticControlPlacebos;

/** @brief The C++ default controls (V optimised, 3 restarts, 4000 iterations). */
DATAMUNGE_C_API datamunge_causal_SyntheticControlOptions datamunge_causal_SyntheticControlOptions_default(void);

/** @brief Releases a fit and zeroes it (NULL is ignored). @param f The fit. */
DATAMUNGE_C_API void datamunge_causal_SyntheticControlFit_free(datamunge_causal_SyntheticControlFit* f);
/** @brief Releases a placebo study and zeroes it (NULL is ignored). @param p The study. */
DATAMUNGE_C_API void datamunge_causal_SyntheticControlPlacebos_free(datamunge_causal_SyntheticControlPlacebos* p);

/** @brief Fits the synthetic control (at least two donors).
 *  @param data The panel.  @param options Controls (NULL means the defaults).
 *  @param out Receives the fit (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("synthetic_control: predictor shapes
 *          differ", "...: too few donors", "...: outcome shapes differ", "...: need fit periods and
 *          a treatment period inside the panel", "...: fit periods must precede the treatment
 *          period", "...: inputs must be finite", "...: a predictor is constant across units",
 *          "...: predictor weights must be k nonnegative values, not all 0");
 *          DATAMUNGE_RUNTIME_ERROR ("synthetic_control: singular donor-weight system",
 *          "synthetic_control: donor-weight QP did not converge", "synthetic_control: no
 *          predictor-weight start had a finite fit"); a Nelder-Mead status; or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_causal_synthetic_control(
    const datamunge_causal_SyntheticControlData* data, const datamunge_causal_SyntheticControlOptions* options,
    datamunge_causal_SyntheticControlFit* out);

/** @brief Fits the treated unit and every in-space placebo (at least three donors).
 *  @param data The panel.  @param options Controls (NULL means the defaults).
 *  @param max_pre_mspe_ratio Placebos whose pre-period MSPE exceeds this multiple of the treated
 *         unit's are excluded from the p-value (C++ default infinity).
 *  @param out Receives the study (zeroed on failure).
 *  @return As datamunge_causal_synthetic_control(), or DATAMUNGE_INVALID_ARGUMENT
 *          ("synthetic_control_placebos: the MSPE threshold must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_causal_synthetic_control_placebos(
    const datamunge_causal_SyntheticControlData* data, const datamunge_causal_SyntheticControlOptions* options,
    double max_pre_mspe_ratio, datamunge_causal_SyntheticControlPlacebos* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_SYNTHETIC_CONTROL_H */
