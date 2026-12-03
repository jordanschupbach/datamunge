/* C tests for algorithms/itp.h. */
#include <datamunge/algorithms/itp.h>
#include <limits.h>
#include <math.h>

#include "../check.h"

static datamunge_status sq2(void* c, double x, double* o) { (void)c; *o = x * x - 2; return DATAMUNGE_OK; }
static datamunge_status lin(void* c, double x, double* o) { (void)c; *o = x - 1; return DATAMUNGE_OK; }
static datamunge_status bad(void* c, double x, double* o) { (void)c; *o = x > 0 ? NAN : -1; return DATAMUNGE_OK; }

int main(void) {
  CHECK_STR(datamunge_algorithms_itp_stop_name(DATAMUNGE_ALGORITHMS_ITP_PROJECTION_LIMIT), "projection limit");
  CHECK_STR(datamunge_algorithms_itp_stop_name((datamunge_algorithms_ItpStop)99), "unknown");
  datamunge_algorithms_RootResult r;
  CHECK_OK(datamunge_algorithms_itp(sq2, NULL, 1, 2, 1e-10, 100, &r));
  CHECK(r.converged);
  CHECK_NEAR(r.root, sqrt(2.0), 1e-9);
  CHECK_OK(datamunge_algorithms_itp(sq2, NULL, 2, 3, 1e-10, 100, &r));
  CHECK(!r.converged && r.iterations == 0);

  const datamunge_algorithms_ItpOptions o = {1e-10, 0, 100, 1, 1000000};
  datamunge_algorithms_ItpRun run;
  CHECK_OK(datamunge_algorithms_itp_run(sq2, NULL, 2, 1, o, &run));
  CHECK(run.result.converged && run.lower <= run.upper);
  /* bisection bound: least k with 0.5 / 2^k <= 1e-10 */
  CHECK(run.bisection_bound == 33 && run.projection_bound == 34);
  CHECK(run.evaluations == 2 + (size_t)run.result.iterations + (run.stop == DATAMUNGE_ALGORITHMS_ITP_INTERVAL));
  CHECK_OK(datamunge_algorithms_itp_run(lin, NULL, 1, 3, o, &run));
  CHECK(run.stop == DATAMUNGE_ALGORITHMS_ITP_ENDPOINT && run.radius == 0 && run.evaluations == 1);
  CHECK_OK(datamunge_algorithms_itp_run(lin, NULL, 2, 3, o, &run));
  CHECK(run.stop == DATAMUNGE_ALGORITHMS_ITP_NO_BRACKET && isinf(run.radius));

  datamunge_algorithms_ItpTrace t;
  CHECK_OK(datamunge_algorithms_itp_trace(sq2, NULL, 1, 2, o, &t));
  CHECK(t.step_count >= 1 && t.steps[0].projected && t.steps[0].iteration == 1);
  CHECK(t.steps[0].midpoint == 1.5L && t.steps[0].lower == 1 && t.steps[0].upper == 2);
  CHECK(fabsl(t.steps[0].interpolated - (1.0L + 1.0L / 3.0L)) < 1e-15L); /* regula falsi weight 1/3 */
  datamunge_algorithms_ItpTrace_free(&t);
  datamunge_algorithms_ItpOptions capped = o;
  capped.max_records = 1;
  CHECK_STATUS(datamunge_algorithms_itp_trace(sq2, NULL, 1, 2, capped, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ITP actual candidate record cap");

  datamunge_algorithms_ItpOptions inval = o;
  inval.extra_iterations = -1;
  CHECK_STATUS(datamunge_algorithms_itp_run(sq2, NULL, 1, 2, inval, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ITP finite endpoints/valid controls required");
  inval = o;
  inval.extra_iterations = INT_MAX;
  CHECK_STATUS(datamunge_algorithms_itp_run(sq2, NULL, 1, 2, inval, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ITP projection exponent");
  CHECK_STATUS(datamunge_algorithms_itp_run(NULL, NULL, 1, 2, o, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_itp_run(bad, NULL, -1, 1, o, &run), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "ITP finite callback required");
  datamunge_algorithms_ItpTrace_free(NULL);
  return check_finish();
}
