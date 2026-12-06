/** @file conjugate_gradient_test.c
 *  @brief Check actual iterations, callback work, and the Dirichlet stencil in C. */
#include <datamunge/algorithms/conjugate_gradient.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static datamunge_status observe(void* userdata, const datamunge_algorithms_ConjugateGradientStep* step) {
  size_t* calls = userdata;
  CHECK(step->iteration == 1 && step->x.size == 2);
  CHECK(step->alpha == 1 && step->true_residual == 0 && !step->has_next_direction);
  CHECK(step->x.data[0] == 1 && step->x.data[1] == 1);
  ++*calls;
  return DATAMUNGE_OK;
}

static datamunge_status stencil(void* userdata, const double* x, size_t n, double* y, size_t* count) {
  size_t* calls = userdata;
  ++*calls;
  *count = n;
  return datamunge_algorithms_laplacian_1d_apply(datamunge_cvec_f64_of(x, n), y);
}

int main(void) {
  const double first[] = {2, -1}, second[] = {-1, 2}, rhs[] = {1, 1};
  const datamunge_cvec_f64 rows[] = {{first, 2, 1}, {second, 2, 1}};
  const datamunge_algorithms_IterativeMatrix matrix = {rows, 2};
  const datamunge_cvec_f64 b = datamunge_cvec_f64_of(rhs, 2);
  datamunge_algorithms_ConjugateGradientOptions options = {3, 0, 8};
  datamunge_algorithms_ConjugateGradientRun run = {0};
  size_t observed = 0, products = 0;
  CHECK_OK(datamunge_algorithms_conjugate_gradient_dense(matrix, b, options, observe, &observed, &run));
  CHECK(observed == 1 && run.products == 2 && run.stop == DATAMUNGE_CG_CONVERGED);
  CHECK(run.solution.residual == 0 && run.solution.x[0] == 1 && run.solution.x[1] == 1);
  datamunge_algorithms_IterativeSolution_free(&run.solution);
  CHECK_OK(datamunge_algorithms_conjugate_gradient_operator(stencil, &products, b, options, NULL, NULL, &run));
  CHECK(products == 2 && run.solution.converged);
  datamunge_algorithms_IterativeSolution_free(&run.solution);
  options.max_trace_values = 7;
  CHECK_STATUS(datamunge_algorithms_conjugate_gradient_dense(matrix, b, options, observe, &observed, &run),
               DATAMUNGE_LENGTH_ERROR);
  CHECK(observed == 1);
  double row[3], exact[3];
  datamunge_algorithms_laplacian_1d_row(3, 1, row);
  CHECK(row[0] == -1 && row[1] == 2 && row[2] == -1);
  CHECK_OK(datamunge_algorithms_laplacian_1d_unit_solution(3, 3, exact));
  CHECK(exact[0] == 1.5 && exact[1] == 2 && exact[2] == 1.5);
  return check_finish();
}
