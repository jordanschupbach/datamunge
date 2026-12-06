#include <datamunge/algorithms/inverse_iteration.h>

#include "../check.h"

typedef struct {
  size_t count;
  double last_value;
  bool   reject;
} Trace;

static datamunge_status step(
    void*                                   user,
    size_t                                  iteration,
    datamunge_cvec_f64                      vector,
    datamunge_algorithms_InverseDiagnostics d) {
  Trace* trace = user;
  CHECK(iteration == trace->count++);
  CHECK(vector.size == 2);
  CHECK_NEAR(hypot(vector.data[0], vector.data[1]), 1, 1e-15);
  CHECK(d.relative_residual >= 0);
  trace->last_value = d.value;
  return trace->reject ? DATAMUNGE_INVALID_ARGUMENT : DATAMUNGE_OK;
}

int main(void) {
  const double                                 source[] = {0, 99, 2, 5, 99, 0};
  const double                                 start[]  = {2, 99, 3};
  const datamunge_cvec_f64                     rows[] = {{source + 2, 2, -2}, {source + 5, 2, -2}};
  const datamunge_algorithms_IterativeMatrix   matrix = {rows, 2};
  const datamunge_cvec_f64                     direction = {start, 2, 2};
  datamunge_algorithms_InverseIterationOptions options   = {8, 2, 18};
  datamunge_algorithms_InverseIterationRun     run       = {0};
  Trace                                        trace     = {0};

  CHECK_OK(
      datamunge_algorithms_inverse_iteration(matrix, 2.1, options, direction, step, &trace, &run));
  CHECK(run.size == 2 && run.factorizations == 1 && run.solves == 8);
  CHECK(trace.count == 9 && trace.last_value == run.diagnostics.value);
  CHECK_NEAR(run.diagnostics.value, 2, 1e-13);
  CHECK(run.diagnostics.residual < 1e-10);
  datamunge_algorithms_InverseIterationRun_free(&run);

  options.max_history_values = 17;
  trace                      = (Trace){0};
  CHECK_STATUS(
      datamunge_algorithms_inverse_iteration(matrix, 2.1, options, direction, step, &trace, &run),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(!trace.count && !run.vector);
  CHECK_OK(
      datamunge_algorithms_inverse_iteration(matrix, 2.1, options, direction, NULL, NULL, &run));
  datamunge_algorithms_InverseIterationRun_free(&run);

  trace.reject = true;
  CHECK_STATUS(
      datamunge_algorithms_inverse_iteration(matrix, 2.1, options, direction, step, &trace, &run),
      DATAMUNGE_LENGTH_ERROR);
  options.max_history_values = 18;
  CHECK_STATUS(
      datamunge_algorithms_inverse_iteration(matrix, 2.1, options, direction, step, &trace, &run),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(trace.count == 1 && !run.vector);
  CHECK_STATUS(
      datamunge_algorithms_inverse_iteration(matrix, 2, options, direction, NULL, NULL, &run),
      DATAMUNGE_DOMAIN_ERROR);
  options.iterations = 0;
  CHECK_OK(datamunge_algorithms_inverse_iteration(matrix, 2, options, direction, NULL, NULL, &run));
  CHECK(!run.factorizations && !run.solves);
  datamunge_algorithms_InverseIterationRun_free(&run);

  double legacy[2];
  CHECK_OK(datamunge_algorithms_eig_matvec(matrix, direction, legacy));
  CHECK(legacy[0] == 4 && legacy[1] == 15);
  CHECK_OK(datamunge_algorithms_eig_solve(matrix, direction, legacy));
  CHECK(legacy[0] == 1 && legacy[1] == 0.6);
  CHECK_NEAR(
      datamunge_algorithms_eig_normalize(datamunge_vec_f64_of(legacy, 2)), hypot(1, 0.6), 1e-15);
  return check_finish();
}
