/* C tests for datamunge/algorithms/borwein_pi.h. */
#include "../check.h"

#include <datamunge/algorithms/borwein_pi.h>
#include <math.h>

int main(void) {
  const double pi = acos(-1.0);
  double x = 0;
  CHECK_OK(datamunge_algorithms_borwein_pi(0, &x));
  CHECK(x == 1 / (6 - 4 * sqrt(2.0)));
  CHECK_OK(datamunge_algorithms_borwein_pi(-5, &x));
  CHECK(x == 1 / (6 - 4 * sqrt(2.0)));
  CHECK_OK(datamunge_algorithms_borwein_pi(4, &x));
  CHECK_NEAR(x, pi, 1e-14);
  CHECK_OK(datamunge_algorithms_borwein_pi(1000000, &x));
  CHECK_NEAR(x, pi, 1e-14);

  double seq[6];
  CHECK_OK(datamunge_algorithms_borwein_pi_sequence(5, seq));
  CHECK_NEAR(seq[0], 2.914213562373095, 1e-14);
  CHECK(seq[5] == seq[4] && seq[4] == seq[3]);
  CHECK_NEAR(seq[5], pi, 1e-14);
  double one[1];
  CHECK_OK(datamunge_algorithms_borwein_pi_sequence(-3, one));
  CHECK(one[0] == seq[0]);

  datamunge_algorithms_BorweinTrace t;
  CHECK_OK(datamunge_algorithms_borwein_pi_trace(4, DATAMUNGE_ALGORITHMS_BORWEIN_DIRECT, &t));
  CHECK(t.requested_iterations == 4 && t.iterations_performed == 3 && t.stagnated);
  CHECK(t.step_count == 3 && t.steps[0].iteration == 1 && t.steps[2].unchanged && !t.steps[0].unchanged);
  CHECK(t.steps[0].scale == 8 && t.steps[1].scale == 32);
  CHECK(t.initial_y == sqrt(2.0) - 1);
  CHECK(t.estimate == t.steps[2].estimate);
  datamunge_algorithms_BorweinTrace_free(&t);
  CHECK(t.steps == NULL);
  CHECK_OK(datamunge_algorithms_borwein_pi_trace(10, DATAMUNGE_ALGORITHMS_BORWEIN_RATIONALISED, &t));
  CHECK(t.evaluation == DATAMUNGE_ALGORITHMS_BORWEIN_RATIONALISED);
  CHECK_NEAR(t.estimate, pi, 1e-14);
  datamunge_algorithms_BorweinTrace_free(&t);
  CHECK_OK(datamunge_algorithms_borwein_pi_trace(-1, DATAMUNGE_ALGORITHMS_BORWEIN_DIRECT, &t));
  CHECK(t.step_count == 0 && t.requested_iterations == 0 && !t.stagnated);
  datamunge_algorithms_BorweinTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_borwein_pi_trace(3, 7, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unknown Borwein evaluation mode");

  CHECK(datamunge_algorithms_borwein_pi_log10_error_bound(2) < -40);
  CHECK(datamunge_algorithms_borwein_pi_log10_error_bound(-3) == datamunge_algorithms_borwein_pi_log10_error_bound(0));
  CHECK(isinf(datamunge_algorithms_borwein_pi_log10_error_bound(1000)));
  CHECK(datamunge_algorithms_borwein_pi_log10_error_bound(0) > -3 && datamunge_algorithms_borwein_pi_log10_error_bound(0) < 0);
  return check_finish();
}
