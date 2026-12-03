/// @file evalue.cpp
/// @brief E-values and bias factors (wrappers over datamunge/causal/evalue.h).

#include <datamunge/causal/evalue.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/evalue.h>

namespace datamunge::causal {

double bias_factor(double exposure_confounder, double confounder_outcome) {
  double out = 0;
  base::check(datamunge_causal_bias_factor(exposure_confounder, confounder_outcome, &out));
  return out;
}

EValue e_value(double risk_ratio, double lower, double upper) {
  datamunge_causal_EValue out{};
  base::check(datamunge_causal_e_value(risk_ratio, lower, upper, &out));
  return {out.point, out.limit};
}

} // namespace datamunge::causal
