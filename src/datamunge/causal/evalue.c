/** @file evalue.c
 *  @brief E-values and bias factors. */
#include <datamunge/causal/evalue.h>
#include <math.h>

/** @brief E-value of a risk ratio (inverted first when below 1). */
static double e_of(double rr) {
  if (rr < 1) rr = 1 / rr;
  return rr + sqrt(rr * (rr - 1));
}

datamunge_status datamunge_causal_bias_factor(double exposure_confounder, double confounder_outcome, double* out) {
  if (!(exposure_confounder >= 1) || !(confounder_outcome >= 1) || !isfinite(exposure_confounder) ||
      !isfinite(confounder_outcome))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bias_factor: risk ratios must be finite and at least 1");
  *out = exposure_confounder * confounder_outcome / (exposure_confounder + confounder_outcome - 1);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_e_value(double risk_ratio, double lower, double upper,
                                          datamunge_causal_EValue* out) {
  if (!(risk_ratio > 0) || !isfinite(risk_ratio))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "e_value: risk ratio must be positive and finite");
  if ((!isnan(lower) && !(lower > 0 && lower <= risk_ratio)) || (!isnan(upper) && !(upper >= risk_ratio)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "e_value: limits must be positive and bracket the estimate");
  datamunge_causal_EValue r;
  r.point = e_of(risk_ratio);
  if (isnan(lower) && isnan(upper)) {
    r.limit = NAN;
  } else if ((!isnan(lower) && lower <= 1 && (isnan(upper) || upper >= 1) && risk_ratio >= 1) ||
             (risk_ratio < 1 && !isnan(upper) && upper >= 1)) {
    r.limit = 1;
  } else if (risk_ratio >= 1) {
    r.limit = isnan(lower) ? NAN : e_of(lower);
  } else {
    r.limit = isnan(upper) ? NAN : e_of(upper);
  }
  *out = r;
  return DATAMUNGE_OK;
}
