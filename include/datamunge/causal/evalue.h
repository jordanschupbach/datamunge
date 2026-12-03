/** @file evalue.h
 *  @brief E-values and confounder bias factors for risk ratios (Ding and VanderWeele 2016;
 *         VanderWeele and Ding 2017).
 *
 *  C++: datamunge/causal/evalue.hpp wraps this API.
 */
#ifndef DATAMUNGE_CAUSAL_EVALUE_H
#define DATAMUNGE_CAUSAL_EVALUE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief E-values of a risk ratio and of the confidence limit closer to the null. */
typedef struct datamunge_causal_EValue {
  double point; /**< E-value of the estimate. */
  double limit; /**< E-value of the limit closer to 1 (1 if the interval contains 1; NaN without limits). */
} datamunge_causal_EValue;

/** @brief Bias factor B = RR_EU RR_UD / (RR_EU + RR_UD - 1) of an unmeasured confounder.
 *  @param exposure_confounder RR_EU, finite and at least 1.
 *  @param confounder_outcome RR_UD, finite and at least 1.
 *  @param out Receives B.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("bias_factor: risk ratios must be finite
 *          and at least 1"). */
DATAMUNGE_C_API datamunge_status datamunge_causal_bias_factor(double exposure_confounder, double confounder_outcome,
                                                              double* out);

/** @brief E-value RR + sqrt(RR (RR - 1)) of a risk ratio (inverted when below 1) and of its
 *         confidence limit closer to 1.
 *  @param risk_ratio Positive finite observed risk ratio.
 *  @param lower Lower confidence limit, or NaN for none.
 *  @param upper Upper confidence limit, or NaN for none.
 *  @param out Receives the point and limit E-values.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("e_value: risk ratio must be positive and
 *          finite", "e_value: limits must be positive and bracket the estimate"). */
DATAMUNGE_C_API datamunge_status datamunge_causal_e_value(double risk_ratio, double lower, double upper,
                                                          datamunge_causal_EValue* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_EVALUE_H */
