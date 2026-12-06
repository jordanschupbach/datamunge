#include <datamunge/algorithms/rayleigh_quotient_iteration.h>
#include <float.h>

#include "../check.h"

typedef struct {
  size_t count;
  double last_value;
} Trace;

static datamunge_status step(void* user, const datamunge_algorithms_RayleighStep* state) {
  Trace* trace = user;
  CHECK(state->iteration == trace->count++);
  CHECK(state->vector.size == 2);
  CHECK(state->shift == trace->last_value);
  trace->last_value = state->diagnostics.value;
  return DATAMUNGE_OK;
}

int main(void) {
  const double             matrix[] = {2, DBL_EPSILON, 0, 5};
  const double             start[]  = {1, 0.1};
  const datamunge_cvec_f64 rows[]   = {
      datamunge_cvec_f64_of(matrix, 2), datamunge_cvec_f64_of(matrix + 2, 2)};
  const datamunge_algorithms_IterativeMatrix a       = {rows, 2};
  const datamunge_cvec_f64                   x       = datamunge_cvec_f64_of(start, 2);
  datamunge_algorithms_RayleighOptions       options = {10, 1e-14, 2, 0};
  datamunge_algorithms_RayleighRun           run     = {0};
  Trace                                      trace   = {0};
  CHECK_OK(datamunge_algorithms_rayleigh_iteration(a, x, options, step, &trace, &run));
  CHECK(run.converged && run.solves > 0 && run.solves == run.factorizations);
  CHECK(run.matrix_vector_products == 1 + 2 * run.solves);
  CHECK(run.diagnostics.value == trace.last_value && trace.count == run.solves + 1);
  CHECK_NEAR(run.diagnostics.value, 2, 1e-13);
  options.max_trace_entries = 3 * trace.count - 1;
  datamunge_algorithms_RayleighRun_free(&run);
  trace = (Trace){0};
  CHECK_STATUS(
      datamunge_algorithms_rayleigh_iteration(a, x, options, step, &trace, &run),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(trace.count == options.max_trace_entries / 3 && !run.vector);
  CHECK_OK(datamunge_algorithms_rayleigh_iteration(a, x, options, NULL, NULL, &run));
  datamunge_algorithms_RayleighRun_free(&run);

  const double             diag[]  = {2, 0, 0, 5};
  const datamunge_cvec_f64 exact[] = {
      datamunge_cvec_f64_of(diag, 2), datamunge_cvec_f64_of(diag + 2, 2)};
  const double eigenvector[] = {1, 0};
  options.max_trace_entries  = 3;
  trace                      = (Trace){0};
  CHECK_OK(datamunge_algorithms_rayleigh_iteration(
      (datamunge_algorithms_IterativeMatrix){exact, 2},
      datamunge_cvec_f64_of(eigenvector, 2),
      options,
      step,
      &trace,
      &run));
  CHECK(run.converged && !run.solves && run.matrix_vector_products == 1 && trace.count == 1);
  datamunge_algorithms_RayleighRun_free(&run);

  const datamunge_cmat_f64 example = datamunge_algorithms_rayleigh_example_matrix();
  CHECK(example.rows == 3 && example.cols == 3);
  CHECK(datamunge_cmat_f64_get(example, 0, 1) == datamunge_cmat_f64_get(example, 1, 0));
  return check_finish();
}
