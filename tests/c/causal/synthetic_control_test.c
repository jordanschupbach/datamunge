/** @file synthetic_control_test.c
 *  @brief The C synthetic control: exact convex reproduction, fixed V, placebos and errors. */
#include <datamunge/causal/synthetic_control.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* The treated unit is exactly 0.3 * donor 0 + 0.7 * donor 1 in predictors and pre-period
   * outcomes; donor 2 is unrelated. After period 4 the treated unit gains +5. */
  const double dp[2 * 3] = {1.0, 3.0, 10.0, /* predictor 0 */ 4.0, 2.0, -6.0 /* predictor 1 */};
  const double tp[2] = {0.3 * 1.0 + 0.7 * 3.0, 0.3 * 4.0 + 0.7 * 2.0};
  double dout[6 * 3], tout[6];
  for (size_t t = 0; t < 6; ++t) {
    dout[t * 3 + 0] = 1.0 + (double)t;
    dout[t * 3 + 1] = 2.0 + 0.5 * (double)t * (double)t;
    dout[t * 3 + 2] = 7.0 - (double)t;
    tout[t] = 0.3 * dout[t * 3] + 0.7 * dout[t * 3 + 1] + (t >= 4 ? 5.0 : 0.0);
  }
  const size_t fit[4] = {0, 1, 2, 3};
  datamunge_causal_SyntheticControlData d = {tp, 2, dp, 2, 3, tout, 6, dout, 6, 3, fit, 4, 4};
  datamunge_causal_SyntheticControlOptions o = datamunge_causal_SyntheticControlOptions_default();
  CHECK(o.restarts == 3 && o.max_iterations == 4000 && o.predictor_weight_count == 0);
  datamunge_causal_SyntheticControlFit f;
  CHECK_OK(datamunge_causal_synthetic_control(&d, NULL, &f));
  CHECK(f.donor_count == 3 && f.predictor_count == 2 && f.period_count == 6);
  CHECK_NEAR(f.weights[0], 0.3, 1e-6);
  CHECK_NEAR(f.weights[1], 0.7, 1e-6);
  CHECK_NEAR(f.weights[2], 0.0, 1e-9);
  CHECK_NEAR(f.weights[0] + f.weights[1] + f.weights[2], 1.0, 1e-12);
  CHECK_NEAR(f.predictor_weights[0] + f.predictor_weights[1], 1.0, 1e-12);
  CHECK_NEAR(f.gap[5], 5.0, 1e-5);
  CHECK(f.pre_rmspe < 1e-5 && f.rmspe_ratio > 1e4);
  CHECK_NEAR(f.synthetic_predictors[0], tp[0], 1e-6);
  datamunge_causal_SyntheticControlFit_free(&f);
  CHECK(f.weights == NULL);

  /* Fixed V gives the same exact reproduction. */
  const double v[2] = {1.0, 3.0};
  o.predictor_weights = v;
  o.predictor_weight_count = 2;
  CHECK_OK(datamunge_causal_synthetic_control(&d, &o, &f));
  CHECK(f.predictor_weights[0] == 0.25 && f.predictor_weights[1] == 0.75);
  CHECK_NEAR(f.weights[1], 0.7, 1e-6);
  datamunge_causal_SyntheticControlFit_free(&f);

  datamunge_causal_SyntheticControlPlacebos p;
  CHECK_OK(datamunge_causal_synthetic_control_placebos(&d, &o, INFINITY, &p));
  CHECK(p.placebo_count == 3 && p.included_count == 3);
  CHECK_NEAR(p.p_value, 0.25, 1e-12); /* the treated unit has by far the largest ratio */
  CHECK(p.placebos[0].donor_count == 2);
  datamunge_causal_SyntheticControlPlacebos_free(&p);
  CHECK(p.placebos == NULL);
  CHECK_STATUS(datamunge_causal_synthetic_control_placebos(&d, &o, 0.0, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "synthetic_control_placebos: the MSPE threshold must be positive");

  const double bad_v[2] = {-1.0, 1.0};
  o.predictor_weights = bad_v;
  CHECK_STATUS(datamunge_causal_synthetic_control(&d, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "synthetic_control: predictor weights must be k nonnegative values, not all 0");
  CHECK(f.weights == NULL);
  datamunge_causal_SyntheticControlData e = d;
  e.treatment_period = 6;
  CHECK_STATUS(datamunge_causal_synthetic_control(&e, NULL, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "synthetic_control: need fit periods and a treatment period inside the panel");
  e = d;
  e.donor_count = 1;
  e.outcome_cols = 1;
  CHECK_STATUS(datamunge_causal_synthetic_control(&e, NULL, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "synthetic_control: too few donors");
  e = d;
  e.outcome_rows = 5;
  CHECK_STATUS(datamunge_causal_synthetic_control(&e, NULL, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "synthetic_control: outcome shapes differ");
  const double flat[3] = {2.0, 2.0, 2.0}, flat_t[1] = {2.0};
  e = d;
  e.predictor_count = e.predictor_rows = 1;
  e.donor_predictors = flat;
  e.treated_predictors = flat_t;
  CHECK_STATUS(datamunge_causal_synthetic_control(&e, NULL, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "synthetic_control: a predictor is constant across units");
  datamunge_causal_SyntheticControlFit_free(NULL);
  datamunge_causal_SyntheticControlPlacebos_free(NULL);
  return check_finish();
}
