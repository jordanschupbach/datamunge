/* C tests for datamunge/algorithms/thomas.h */
#include <datamunge/algorithms/thomas.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* [2 1 0; 1 2 1; 0 1 2] x = [4 8 8] has x = [1 2 3]. */
  const double sub[3] = {0, 1, 1}, diag[3] = {2, 2, 2}, super[3] = {1, 1, 0}, rhs[3] = {4, 8, 8};
  datamunge_algorithms_ThomasRun r;
  CHECK_OK(datamunge_algorithms_thomas_trace(sub, diag, super, rhs, 3, NULL, &r));
  CHECK(r.n == 3 && fabs(r.x[0] - 1) < 1e-14 && fabs(r.x[1] - 2) < 1e-14 && fabs(r.x[2] - 3) < 1e-14);
  CHECK(r.diagonal[1] == 1.5 && r.rhs[1] == 6 && r.residual_norm < 1e-13);
  CHECK(r.eliminations == 2 && r.substitutions == 3 && r.divisions == 5 && r.step_count == 5);
  CHECK(!r.steps[0].backward && r.steps[0].multiplier == 0.5 && r.steps[2].backward && r.steps[2].row == 2);
  datamunge_algorithms_ThomasRun_free(&r);
  datamunge_algorithms_ThomasRun_free(NULL);

  CHECK_OK(datamunge_algorithms_thomas_run(NULL, NULL, NULL, NULL, 0, NULL, &r));
  CHECK(r.n == 0 && r.x == NULL);

  const double zero[3] = {0, 2, 2};
  CHECK_STATUS(datamunge_algorithms_thomas_run(sub, zero, super, rhs, 3, NULL, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Thomas zero pivot");
  const double nan_rhs[3] = {4, NAN, 8};
  CHECK_STATUS(datamunge_algorithms_thomas_run(sub, diag, super, nan_rhs, 3, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Thomas finite inputs");
  const double tiny[3] = {1e-300, 2, 2}, big_sub[3] = {0, 1e300, 1};
  CHECK_STATUS(datamunge_algorithms_thomas_run(big_sub, tiny, super, rhs, 3, NULL, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Thomas arithmetic");
  datamunge_algorithms_ThomasOptions o = datamunge_algorithms_ThomasOptions_default();
  o.max_records = 4;
  CHECK_STATUS(datamunge_algorithms_thomas_trace(sub, diag, super, rhs, 3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Thomas history");
  o = datamunge_algorithms_ThomasOptions_default();
  o.max_rows = 2;
  CHECK_STATUS(datamunge_algorithms_thomas_run(sub, diag, super, rhs, 3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Thomas rows");

  datamunge_algorithms_ThomasGrid g;
  CHECK_OK(datamunge_algorithms_thomas_poisson_example(49, &g));
  CHECK(g.n == 49 && g.sub[0] == 0 && g.super[48] == 0 && g.coordinates[0] == 1.0 / 50);
  CHECK_OK(datamunge_algorithms_thomas_run(g.sub, g.diagonal, g.super, g.rhs, g.n, NULL, &r));
  CHECK(fabs(r.x[24] - g.exact[24]) < 1e-3); /* second-order discretization error */
  datamunge_algorithms_ThomasRun_free(&r);
  datamunge_algorithms_ThomasGrid_free(&g);
  CHECK_STATUS(datamunge_algorithms_thomas_poisson_example(1000001, &g), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Thomas fixture rows");
  return check_finish();
}
