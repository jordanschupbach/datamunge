/* C tests for causal/mediation.h. */
#include <datamunge/causal/mediation.h>

#include "../check.h"

#include <math.h>

int main(void) {
  enum { N = 40 };
  double y[N], a[N], m[N], c[N], yb[N];
  datamunge_causal_MediationOptions o = datamunge_causal_MediationOptions_default();
  datamunge_causal_MediationResult r = {0};
  size_t i;

  CHECK(o.mediator_model == DATAMUNGE_CAUSAL_MEDIATION_LINEAR && o.interaction == 1 && o.seed == 20);
  CHECK(o.control_value == 0 && o.treated_value == 1 && o.confidence == 0.95 && o.quadrature_points == 40);
  /* Exact linear structure: m = 1 + 2a + c + e_m, y = 0.5 + a + 3m + e_y with small deterministic noise. */
  for (i = 0; i < N; ++i) {
    const double em = 0.01 * sin((double)i * 1.7), ey = 0.01 * cos((double)i * 2.3);
    a[i] = (double)(i % 2);
    c[i] = (double)(i % 5) - 2;
    m[i] = 1 + 2 * a[i] + c[i] + em;
    y[i] = 0.5 + a[i] + 3 * m[i] + ey;
    yb[i] = i % 3 == 0 ? 1.0 : 0.0;
  }
  o.interaction = 0;
  CHECK_OK(datamunge_causal_mediation_analysis(y, N, a, N, m, N, datamunge_cmat_f64_of(c, N, 1), &o, &r));
  CHECK(r.n_mediator_coefficients == 3 && r.n_outcome_coefficients == 4);
  CHECK_NEAR(r.mediator_coefficients[1], 2.0, 0.02);
  CHECK_NEAR(r.outcome_coefficients[2], 3.0, 0.1);
  CHECK_NEAR(r.indirect_treated.estimate, 6.0, 0.2);
  CHECK_NEAR(r.direct_control.estimate, 1.0, 0.1);
  CHECK_NEAR(r.total.estimate, r.indirect_treated.estimate + r.direct_control.estimate, 1e-12);
  CHECK(isnan(r.total.standard_error) && isnan(r.total.lower));
  CHECK(r.bootstrap_failures == 0 && r.mediator_sigma > 0);
  datamunge_causal_MediationResult_clear(&r);

  o.interaction = 1;
  o.bootstrap = 50;
  CHECK_OK(datamunge_causal_mediation_analysis(y, N, a, N, m, N, datamunge_cmat_f64_of(c, N, 1), &o, &r));
  CHECK(r.total.standard_error > 0 && r.total.lower <= r.total.estimate + 0.5 && r.total.upper >= r.total.lower);
  datamunge_causal_MediationResult_clear(&r);

  /* Logistic outcome, linear mediator: quadrature path. */
  o.outcome_model = DATAMUNGE_CAUSAL_MEDIATION_LOGISTIC;
  o.bootstrap = 0;
  CHECK_OK(datamunge_causal_mediation_analysis(yb, N, a, N, m, N, datamunge_cmat_f64_of(c, 0, 0), &o, &r));
  CHECK(r.n_outcome_coefficients == 4 && fabs(r.total.estimate) < 1);
  datamunge_causal_MediationResult_clear(&r);

  CHECK_STATUS(datamunge_causal_mediation_analysis(y, N, a, N, m, N, datamunge_cmat_f64_of(c, 0, 0), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mediation_analysis: logistic models need 0/1 variables");
  o = datamunge_causal_MediationOptions_default();
  CHECK_STATUS(datamunge_causal_mediation_analysis(y, N, a, N - 1, m, N, datamunge_cmat_f64_of(c, 0, 0), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mediation_analysis: input sizes differ");
  o.treated_value = 0;
  CHECK_STATUS(datamunge_causal_mediation_analysis(y, N, a, N, m, N, datamunge_cmat_f64_of(c, 0, 0), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mediation_analysis: bad options");
  o.treated_value = 1;
  /* A covariate equal to the treatment is collinear. */
  CHECK_STATUS(datamunge_causal_mediation_analysis(y, N, a, N, m, N, datamunge_cmat_f64_of(a, N, 1), &o, &r),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "mediation_analysis: collinear regression design");
  CHECK_STATUS(datamunge_causal_mediation_analysis(y, 3, a, 3, m, 3, datamunge_cmat_f64_of(c, 3, 1), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mediation_analysis: more parameters than observations");
  datamunge_causal_MediationResult_clear(NULL);
  return check_finish();
}
