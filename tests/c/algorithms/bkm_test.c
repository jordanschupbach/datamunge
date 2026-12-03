/* C tests for datamunge/algorithms/bkm.h. */
#include <datamunge/algorithms/bkm.h>

#include <math.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_BkmDomain d = datamunge_algorithms_bkm_domain();
  CHECK(d.terms == 53 && d.max_argument > 4.76 && d.max_argument < 4.77);
  CHECK(d.max_exponent > 1.56 && d.max_exponent < 1.57);
  CHECK(datamunge_algorithms_bkm_table()[0] == log1p(1.0));
  double v = 0;
  CHECK_OK(datamunge_algorithms_bkm_ln(3, &v));
  CHECK_NEAR(v, log(3.0), 1e-14);
  CHECK_OK(datamunge_algorithms_bkm_exp(1, &v));
  CHECK_NEAR(v, exp(1.0), 1e-14);
  CHECK_OK(datamunge_algorithms_bkm_ln(d.max_argument, &v));
  CHECK(v == d.max_exponent);
  CHECK_OK(datamunge_algorithms_bkm_exp(-0.0, &v));
  CHECK(v == 1.0);
  CHECK_STATUS(datamunge_algorithms_bkm_ln(0.5, &v), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "BKM input outside the unreduced positive-digit domain");
  CHECK_STATUS(datamunge_algorithms_bkm_exp(NAN, &v), DATAMUNGE_DOMAIN_ERROR);

  datamunge_algorithms_BkmTrace t;
  CHECK_OK(datamunge_algorithms_bkm_ln_trace(3, 2, &t));
  CHECK(t.step_count == 2 && t.logarithm && t.steps[1].shift == 1 && t.steps[1].product == 3);
  CHECK(t.steps[0].accepted && t.steps[1].accepted);
  CHECK_OK(datamunge_algorithms_bkm_exp_trace(1, 8, &t));
  CHECK(t.step_count == 8 && !t.logarithm);
  CHECK_STATUS(datamunge_algorithms_bkm_exp_trace(1, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BKM terms must be in [1,53]");
  return check_finish();
}
