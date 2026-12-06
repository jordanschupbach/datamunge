/** @file gauss_seidel_test.c
 *  @brief Check actual mixed state and sweep ordering of the native solver. */
#include <datamunge/algorithms/gauss_seidel.h>

#include "../check.h"

static datamunge_status observe(void* userdata, const datamunge_algorithms_GaussSeidelEvent* event) {
  size_t* calls = userdata;
  if (*calls == 0) {
    CHECK(event->kind == DATAMUNGE_GAUSS_SEIDEL_INITIAL && event->x.data[0] == 0);
  } else if (*calls < 3) {
    CHECK(event->kind == DATAMUNGE_GAUSS_SEIDEL_COORDINATE && event->row == *calls - 1);
    if (*calls == 2)
      CHECK(event->before.data[0] == 0.5 && event->before.data[1] == 0 && event->x.data[1] == 0.75);
  } else {
    CHECK(event->kind == DATAMUNGE_GAUSS_SEIDEL_SWEEP && event->residual == 0.75);
  }
  ++*calls;
  return DATAMUNGE_OK;
}

int main(void) {
  const double first[] = {2, -1}, second[] = {-1, 2}, rhs[] = {1, 1};
  const datamunge_cvec_f64 rows[] = {{first, 2, 1}, {second, 2, 1}};
  const datamunge_algorithms_IterativeMatrix matrix = {rows, 2};
  const datamunge_cvec_f64 b = datamunge_cvec_f64_of(rhs, 2);
  size_t entries = 0, calls = 0;
  CHECK_OK(datamunge_algorithms_gauss_seidel_history_entries(2, 1, &entries));
  CHECK(entries == 16);
  datamunge_algorithms_GaussSeidelRun run = {0};
  CHECK_OK(datamunge_algorithms_gauss_seidel_run(matrix, b, 1, 0.75, DATAMUNGE_GAUSS_SEIDEL_HISTORY,
                                                 entries, observe, &calls, &run));
  CHECK(calls == 4 && run.captured_entries == entries && run.solution.converged);
  CHECK(run.work.coordinate_updates == 2 && run.work.residual_products == 4 && run.work.residual_evaluations == 2);
  datamunge_algorithms_IterativeSolution_free(&run.solution);
  CHECK_STATUS(datamunge_algorithms_gauss_seidel_run(matrix, b, 1, 0.75, DATAMUNGE_GAUSS_SEIDEL_HISTORY,
                                                     entries - 1, observe, &calls, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK(calls == 4);
  return check_finish();
}
