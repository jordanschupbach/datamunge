/** @file weak_iv.h
 *  @brief Weak-instrument-robust IV inference for one endogenous regressor: Anderson-Rubin test and
 *         its inverted confidence set, first-stage F, 2SLS and LIML after partialling out exogenous
 *         controls.
 *
 *  C++: datamunge/causal/weak_iv.hpp wraps this API (datamunge::causal::weak_iv_inference).
 *
 *  Reference: T. W. Anderson and H. Rubin (1949), Ann. Math. Statist. 20, 46-63; J. H. Stock,
 *  J. H. Wright and M. Yogo (2002), J. Bus. Econ. Statist. 20, 518-529.
 */
#ifndef DATAMUNGE_CAUSAL_WEAK_IV_H
#define DATAMUNGE_CAUSAL_WEAK_IV_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Shape of an inverted-test confidence set. */
typedef enum datamunge_causal_ConfidenceSetShape {
  DATAMUNGE_CAUSAL_CONFIDENCE_SET_INTERVAL = 0,   /**< A bounded interval [lower, upper]. */
  DATAMUNGE_CAUSAL_CONFIDENCE_SET_TWO_RAYS = 1,   /**< (-inf, a] and [b, inf), or one ray. */
  DATAMUNGE_CAUSAL_CONFIDENCE_SET_WHOLE_LINE = 2, /**< Every value. */
  DATAMUNGE_CAUSAL_CONFIDENCE_SET_EMPTY = 3       /**< No value. */
} datamunge_causal_ConfidenceSetShape;

/** @brief A confidence set of at most two disjoint closed pieces, in order. */
typedef struct datamunge_causal_ConfidenceSet {
  datamunge_causal_ConfidenceSetShape shape; /**< Shape. */
  size_t piece_count;                        /**< Number of pieces (0 to 2). */
  double pieces[2][2];                       /**< Piece k is [pieces[k][0], pieces[k][1]]. */
} datamunge_causal_ConfidenceSet;

/** @brief A k-class IV estimate. */
typedef struct datamunge_causal_KClassEstimate {
  double estimate;       /**< Coefficient of the endogenous regressor. */
  double standard_error; /**< Conventional standard error, sigma^2 = RSS / (n - p - 1). */
  double lower;          /**< Lower t(n - p - 1) confidence limit. */
  double upper;          /**< Upper t(n - p - 1) confidence limit. */
  double k;              /**< The k-class parameter. */
} datamunge_causal_KClassEstimate;

/** @brief Options of datamunge_causal_weak_iv_inference(). */
typedef struct datamunge_causal_WeakIvOptions {
  double null_value; /**< Coefficient value tested by the Anderson-Rubin test. */
  double alpha;      /**< Size of the test; sets have level 1 - alpha. */
  bool intercept;    /**< Add a column of ones to the exogenous controls. */
} datamunge_causal_WeakIvOptions;

/** @brief Defaults: null value 0, alpha 0.05, intercept.
 *  @return The options. */
DATAMUNGE_C_INLINE datamunge_causal_WeakIvOptions datamunge_causal_WeakIvOptions_default(void) {
  datamunge_causal_WeakIvOptions o = {0.0, 0.05, true};
  return o;
}

/** @brief Results of datamunge_causal_weak_iv_inference(). */
typedef struct datamunge_causal_WeakIvInference {
  datamunge_causal_KClassEstimate tsls; /**< Two-stage least squares. */
  datamunge_causal_KClassEstimate liml; /**< Limited-information maximum likelihood. */
  double first_stage_f;                 /**< F statistic of the excluded instruments. */
  double ar_statistic;                  /**< Anderson-Rubin F statistic at the null value. */
  double ar_p_value;                    /**< Its p-value from F(L, n - L - p). */
  size_t df1;                           /**< L, the number of linearly independent instruments. */
  size_t df2;                           /**< n - L - p. */
  datamunge_causal_ConfidenceSet ar_set; /**< Values not rejected by the AR test at level alpha. */
} datamunge_causal_WeakIvInference;

/** @brief Anderson-Rubin inference, first-stage F, 2SLS and LIML for one endogenous regressor.
 *  @param outcome Outcome.
 *  @param endogenous Endogenous regressor.
 *  @param endogenous_count Its length (must be n).
 *  @param n Observations (outcome length).
 *  @param instruments Row-major instrument matrix.
 *  @param instrument_rows Its rows (must be n).
 *  @param instrument_cols Its columns (at least 1).
 *  @param controls Row-major exogenous controls (may be NULL when it has no elements).
 *  @param control_rows Its rows (must be n when it has columns).
 *  @param control_cols Its columns.
 *  @param options Options (NULL for the defaults).
 *  @param[out] out The inference.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("weak_iv_inference: input sizes differ or no
 *          instruments", "weak_iv_inference: alpha must be in (0, 1) and the null value finite",
 *          "weak_iv_inference: inputs must be finite", "weak_iv_inference: too few observations");
 *          DATAMUNGE_RUNTIME_ERROR ("weak_iv_inference: collinear controls", "weak_iv_inference:
 *          collinear instruments"); errors of the F and t distribution functions; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_causal_weak_iv_inference(
    const double* outcome, size_t n, const double* endogenous, size_t endogenous_count, const double* instruments, size_t instrument_rows,
    size_t instrument_cols, const double* controls, size_t control_rows, size_t control_cols,
    const datamunge_causal_WeakIvOptions* options, datamunge_causal_WeakIvInference* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_WEAK_IV_H */
