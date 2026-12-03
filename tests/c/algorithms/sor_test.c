/* C tests for datamunge/algorithms/sor.h. */
#include <datamunge/algorithms/sor.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SOROptions o = datamunge_algorithms_SOROptions_default();
  CHECK(o.omega == 1 && o.max_iterations == 1000 && o.tolerance == 1e-10 && o.max_cells == 1000000);
  const double r0[] = {2};
  const double* rows1[] = {r0};
  const size_t w1[] = {1};
  const double b1[] = {4};
  datamunge_algorithms_SORRun r;
  CHECK_OK(datamunge_algorithms_sor_run(rows1, w1, 1, b1, 1, &o, false, &r));
  CHECK(r.converged && r.x[0] == 2 && r.iterations == 1 && r.residual == 0 && r.initial_residual == 4);
  CHECK(r.coordinate_updates == 1 && r.off_diagonal_visits == 0 && r.residual_products == 2 && r.sweep_count == 0);
  datamunge_algorithms_SORRun_free(&r);
  CHECK(r.x == NULL);

  /* SPD system [[4,1],[1,3]] x = [1,2]: x = (1/11, 7/11). */
  const double a0[] = {4, 1}, a1[] = {1, 3};
  const double* rows[] = {a0, a1};
  const size_t w[] = {2, 2};
  const double b[] = {1, 2};
  o.omega = 1.1;
  CHECK_OK(datamunge_algorithms_sor_run(rows, w, 2, b, 2, &o, true, &r));
  CHECK(r.converged && r.residual <= 1e-10 && r.sweep_count == (size_t)r.iterations);
  CHECK_NEAR(r.x[0], 1.0 / 11, 1e-10);
  CHECK_NEAR(r.x[1], 7.0 / 11, 1e-10);
  CHECK(r.sweep_iterations[0] == 1 && r.sweep_x[2 * (r.sweep_count - 1) + 1] == r.x[1]);
  CHECK(r.sweep_residuals[r.sweep_count - 1] == r.residual);
  CHECK(r.coordinate_updates == 2 * (size_t)r.iterations && r.off_diagonal_visits == (size_t)r.iterations * 2);
  datamunge_algorithms_SORRun_free(&r);

  /* Zero RHS converges before any sweep; empty system too. */
  const double z[] = {0, 0};
  CHECK_OK(datamunge_algorithms_sor_run(rows, w, 2, z, 2, &o, false, &r));
  CHECK(r.converged && r.iterations == 0 && r.residual == 0);
  datamunge_algorithms_SORRun_free(&r);
  CHECK_OK(datamunge_algorithms_sor_run(NULL, NULL, 0, NULL, 0, &o, false, &r));
  CHECK(r.converged && r.n == 0);
  datamunge_algorithms_SORRun_free(&r);

  o.max_iterations = 0;
  CHECK_OK(datamunge_algorithms_sor_run(rows, w, 2, b, 2, &o, false, &r));
  CHECK(!r.converged && r.iterations == 0 && r.x[0] == 0);
  datamunge_algorithms_SORRun_free(&r);
  o.max_iterations = 1000;

  o.omega = 2;
  CHECK_STATUS(datamunge_algorithms_sor_run(rows, w, 2, b, 2, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SOR: shape/controls");
  o.omega = 1;
  const size_t ragged[] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_sor_run(rows, ragged, 2, b, 2, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SOR: shape/RHS");
  const double d0[] = {0, 1};
  const double* zrows[] = {d0, a1};
  CHECK_STATUS(datamunge_algorithms_sor_run(zrows, w, 2, b, 2, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SOR: diagonal");
  o.max_cells = 3;
  CHECK_STATUS(datamunge_algorithms_sor_run(rows, w, 2, b, 2, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SOR: matrix policy");
  o.max_cells = 0;
  o.max_coefficient_visits = 5;
  CHECK_STATUS(datamunge_algorithms_sor_run(rows, w, 2, b, 2, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SOR: coefficient visits");
  o.max_coefficient_visits = 0;
  o.max_history_values = 5;
  CHECK_STATUS(datamunge_algorithms_sor_run(rows, w, 2, b, 2, &o, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SOR: history");
  CHECK(r.x == NULL && r.sweep_count == 0);
  return check_finish();
}
