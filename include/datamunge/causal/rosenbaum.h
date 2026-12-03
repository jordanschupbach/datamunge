/** @file rosenbaum.h
 *  @brief Rosenbaum sensitivity bounds for matched observational studies: Wilcoxon signed-rank,
 *         sign/McNemar and m-test bounds, sensitivity values and amplification.
 *
 *  C++: datamunge/causal/rosenbaum.hpp wraps this API (datamunge::causal::rosenbaum_wilcoxon,
 *  rosenbaum_sign_test, rosenbaum_m_test, rosenbaum_sensitivity_value, rosenbaum_amplify).
 *
 *  Reference: P. R. Rosenbaum (2002), Observational Studies, 2nd ed., Springer; J. L. Gastwirth,
 *  A. M. Krieger and P. R. Rosenbaum (2000), J. R. Statist. Soc. B 62, 545-555; P. R. Rosenbaum and
 *  J. H. Silber (2009), JASA 104, 1398-1405.
 */
#ifndef DATAMUNGE_CAUSAL_ROSENBAUM_H
#define DATAMUNGE_CAUSAL_ROSENBAUM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Bounds on a one-sided p-value under hidden bias of at most gamma. */
typedef struct datamunge_causal_RosenbaumBound {
  double gamma;       /**< Sensitivity parameter (at least 1). */
  double statistic;   /**< Observed test statistic. */
  double expectation; /**< Null expectation of the statistic at the upper bound. */
  double variance;    /**< Null variance of the statistic at the upper bound. */
  double deviate;     /**< (statistic - expectation) / sqrt(variance); NaN for exact tests. */
  double p_upper;     /**< Largest one-sided p-value consistent with gamma. */
  double p_lower;     /**< Smallest one-sided p-value consistent with gamma. */
} datamunge_causal_RosenbaumBound;

/** @brief Huber-type score options of Rosenbaum's m-test. */
typedef struct datamunge_causal_MTestOptions {
  double inner;          /**< Scaled differences below this in magnitude score 0. */
  double trim;           /**< Scaled differences above this score +-1 (infinity for no trimming). */
  double scale_quantile; /**< Quantile of |differences| used as the scale h, in (0, 1). */
  double shift;          /**< Hypothesised additive effect subtracted from treated responses. */
} datamunge_causal_MTestOptions;

/** @brief The senmv method "h" defaults: inner 0, trim 2.5, scale quantile 0.5, shift 0.
 *  @return The options. */
DATAMUNGE_C_INLINE datamunge_causal_MTestOptions datamunge_causal_MTestOptions_default(void) {
  datamunge_causal_MTestOptions o = {0.0, 2.5, 0.5, 0.0};
  return o;
}

/** @brief Upper-bound p-value as a function of gamma.
 *  @param gamma Sensitivity parameter.
 *  @param[out] p_value The upper-bound p-value.
 *  @param user Caller data.
 *  @return DATAMUNGE_OK, or an error that stops the search and is returned. */
typedef datamunge_status (*datamunge_causal_PValueFunction)(double gamma, double* p_value, void* user);

/** @brief Sensitivity bounds for Wilcoxon's signed-rank test in matched pairs (normal approximation,
 *         zero differences dropped, average ranks for ties; as rbounds::psens).
 *  @param differences Treated-minus-control responses.
 *  @param count Number of differences.
 *  @param gamma Sensitivity parameter (at least 1).
 *  @param[out] out The bounds.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rosenbaum_wilcoxon: gamma must be finite and at
 *          least 1", "rosenbaum_wilcoxon: differences must be finite", "rosenbaum_wilcoxon: no nonzero
 *          differences"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_causal_rosenbaum_wilcoxon(const double* differences, size_t count,
                                                                     double gamma,
                                                                     datamunge_causal_RosenbaumBound* out);

/** @brief Exact binomial sensitivity bounds for the sign test or McNemar's test on discordant pairs.
 *  @param treated_events Discordant pairs with the event in the treated unit only.
 *  @param control_events Discordant pairs with the event in the control unit only.
 *  @param gamma Sensitivity parameter (at least 1).
 *  @param[out] out The bounds (deviate NaN).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rosenbaum_sign_test: gamma must be finite and at
 *          least 1", "rosenbaum_sign_test: no discordant pairs"). */
DATAMUNGE_C_API datamunge_status datamunge_causal_rosenbaum_sign_test(size_t treated_events, size_t control_events,
                                                                      double gamma,
                                                                      datamunge_causal_RosenbaumBound* out);

/** @brief Sensitivity bounds for Rosenbaum's m-test (separable approximation; as sensitivitymv::senmv).
 *  @param sets Row-major rows x cols matrix: treated response in column 0, controls after it, NaN for a
 *              missing control.
 *  @param rows Number of matched sets.
 *  @param cols Units per set (at least 2).
 *  @param gamma Sensitivity parameter (at least 1).
 *  @param options Score options (NULL for the defaults).
 *  @param[out] out The bounds.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rosenbaum_m_test: gamma must be finite and at least
 *          1", "rosenbaum_m_test: bad options", "rosenbaum_m_test: need a treated column and at least one
 *          control column", "rosenbaum_m_test: treated responses must be finite", "rosenbaum_m_test:
 *          responses must be finite or NaN", "rosenbaum_m_test: no set with a control",
 *          "rosenbaum_m_test: the scale is zero; raise scale_quantile", "rosenbaum_m_test: no set with a
 *          control or no variation"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_causal_rosenbaum_m_test(const double* sets, size_t rows, size_t cols,
                                                                   double gamma,
                                                                   const datamunge_causal_MTestOptions* options,
                                                                   datamunge_causal_RosenbaumBound* out);

/** @brief Largest gamma at which the upper-bound p-value stays at or below @p alpha (bisection on
 *         log gamma, at most 200 steps to width 1e-12).
 *  @param upper_p_value Gamma to upper-bound p-value.
 *  @param user Passed to @p upper_p_value.
 *  @param alpha Significance level in (0, 1).
 *  @param max_gamma Largest gamma considered (at least 1).
 *  @param[out] out 1 when the gamma = 1 test is not significant, @p max_gamma when significance
 *                  survives it, else the bisected value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rosenbaum_sensitivity_value: bad alpha or
 *          max_gamma"); a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_rosenbaum_sensitivity_value(
    datamunge_causal_PValueFunction upper_p_value, void* user, double alpha, double max_gamma, double* out);

/** @brief Delta = (gamma lambda - 1) / (lambda - gamma) of the Rosenbaum-Silber amplification.
 *  @param gamma Sensitivity parameter (above 1).
 *  @param lambda Effect on treatment odds (finite, above gamma).
 *  @param[out] out Delta.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rosenbaum_amplify: need 1 < gamma < lambda"). */
DATAMUNGE_C_API datamunge_status datamunge_causal_rosenbaum_amplify(double gamma, double lambda, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_ROSENBAUM_H */
