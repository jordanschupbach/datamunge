/* C tests for datamunge/algorithms/alopex.h. */
#include <datamunge/algorithms/alopex.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static datamunge_status sphere(const double* w, size_t dim, void* user, double* out) {
  int* calls = (int*)user;
  ++*calls;
  double s = 0.0;
  for (size_t i = 0; i < dim; ++i) s += (w[i] - 1.0) * (w[i] - 1.0);
  *out = s;
  return DATAMUNGE_OK;
}

static datamunge_status failing(const double* w, size_t dim, void* user, double* out) {
  (void)w;
  (void)dim;
  (void)user;
  (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cost failed");
}

int main(void) {
  const double init[] = {3.0, -2.0};
  datamunge_algorithms_AlopexParameters p = {0.05, 1.0, 0.995, 2000, 7, true};
  datamunge_algorithms_AlopexResult r;
  int calls = 0;
  CHECK_OK(datamunge_algorithms_alopex_minimize(sphere, &calls, 2, init, 2, &p, &r));
  CHECK(calls == 2001);
  CHECK(r.iterations == 2000 && r.path_rows == 2000 && r.dim == 2);
  CHECK(r.initial_cost == 13.0);
  CHECK(r.best_cost < 0.5);
  CHECK(r.temperature_history[0] == 1.0);
  CHECK_NEAR(r.temperature_history[1], 0.995, 1e-15);
  /* Every move is +-step in each coordinate. */
  CHECK_NEAR(fabs(r.parameter_history[0] - 3.0), 0.05, 1e-12);
  CHECK_NEAR(fabs(r.parameter_history[2] - r.parameter_history[0]), 0.05, 1e-12);

  const double** rows = datamunge_alloc(r.path_rows * sizeof *rows);
  double* C = datamunge_alloc(r.path_rows * 2 * sizeof *C);
  for (size_t n = 0; n < r.path_rows; ++n) rows[n] = r.parameter_history + 2 * n;
  CHECK_OK(datamunge_algorithms_alopex_correlations(rows, r.path_rows, r.cost_history, r.iterations, r.initial_cost,
                                                    init, 2, C));
  CHECK(C[0] == 0.0 && C[1] == 0.0);
  const double dE = r.cost_history[0] - r.initial_cost;
  CHECK(C[2] == (r.parameter_history[0] - init[0]) * dE);
  datamunge_free(rows);
  datamunge_free(C);
  datamunge_algorithms_AlopexResult_free(&r);
  CHECK(r.cost_history == NULL);

  /* Auto temperature and no path. */
  p.temperature = 0.0;
  p.record_path = false;
  p.iterations = 10;
  CHECK_OK(datamunge_algorithms_alopex_minimize(sphere, &calls, 2, init, 2, &p, &r));
  CHECK(r.temperature_history[0] == 1.0); /* the first move has C = 0 */
  CHECK(r.parameter_history == NULL && r.path_rows == 0);
  datamunge_algorithms_AlopexResult_free(&r);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_alopex_minimize(sphere, &calls, 3, init, 2, &p, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "alopex_minimize: init must have length dim");
  CHECK_STATUS(datamunge_algorithms_alopex_minimize(failing, NULL, 2, init, 2, &p, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "cost failed");
  const double hist[] = {1.0};
  CHECK_STATUS(datamunge_algorithms_alopex_correlations(NULL, 0, hist, 1, 0.0, init, 2, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "alopex_correlations: run was made without record_path");
  return check_finish();
}
