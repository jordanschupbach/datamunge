/** @file fem1d_test.c
 *  @brief C tests for datamunge/fem/fem1d.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/fem/fem1d.h>

#include <math.h>

static datamunge_status failing(void* self, double x, double* out) {
  (void)self;
  (void)x;
  *out = 0;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "source failed");
}

int main(void) {
  /* -u'' = 2 on [0, 1], u(0) = u(1) = 0: exact u = x (1 - x), which P1 reproduces at nodes. */
  const double nodes[5] = {0, .25, .5, .75, 1};
  const double one = 1, zero = 0, two = 2;
  const datamunge_fem_BoundaryCondition1D d0 = {DATAMUNGE_FEM_BCTYPE_DIRICHLET, 0, 0};
  datamunge_fem_BuiltinSource1D src;
  CHECK_OK(datamunge_fem_builtin_source1d("constant", 8, &two, 1, &src));
  double* u = NULL;
  CHECK_OK(datamunge_fem_fem1d_solve(nodes, 5, &one, 1, &zero, 1, datamunge_fem_builtin_source1d_evaluate, &src, &d0,
                                     &d0, &u));
  for (int i = 0; i < 5; ++i) CHECK_NEAR(u[i], nodes[i] * (1 - nodes[i]), 1e-12);
  datamunge_free(u);

  /* Neumann right end: -u'' = 0, u(0) = 1, u'(1) = 2 gives u = 1 + 2x. */
  const datamunge_fem_BoundaryCondition1D d1 = {DATAMUNGE_FEM_BCTYPE_DIRICHLET, 1, 0},
                                          n2 = {DATAMUNGE_FEM_BCTYPE_NEUMANN, 2, 0};
  CHECK_OK(datamunge_fem_builtin_source1d("zero", 4, NULL, 0, &src));
  CHECK_OK(datamunge_fem_fem1d_solve(nodes, 5, &one, 1, &zero, 1, datamunge_fem_builtin_source1d_evaluate, &src, &d1,
                                     &n2, &u));
  CHECK_NEAR(u[4], 3, 1e-12);
  CHECK_NEAR(u[2], 2, 1e-12);
  datamunge_free(u);

  /* named sources */
  double v = 0;
  const double poly[3] = {1, 2, 3};
  CHECK_OK(datamunge_fem_builtin_source1d("polynomial", 10, poly, 3, &src));
  CHECK_OK(datamunge_fem_builtin_source1d_evaluate(&src, 2, &v));
  CHECK(v == 17);
  CHECK_OK(datamunge_fem_builtin_source1d("linear", 6, NULL, 0, &src));
  CHECK_OK(datamunge_fem_builtin_source1d_evaluate(&src, 5, &v));
  CHECK(v == 5);
  CHECK_OK(datamunge_fem_builtin_source1d("sine", 4, NULL, 0, &src));
  CHECK_OK(datamunge_fem_builtin_source1d_evaluate(&src, 1, &v));
  CHECK(v == sin(1.0));
  CHECK_STATUS(datamunge_fem_builtin_source1d("cosine", 6, NULL, 0, &src), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FEM1D: unknown source 'cosine'");

  /* errors */
  const double pp[2] = {1, 1};
  CHECK_STATUS(datamunge_fem_fem1d_solve(nodes, 5, pp, 2, &zero, 1, datamunge_fem_builtin_source1d_evaluate, &src, &d0,
                                         &d0, &u),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FEM1D: p must have size 1 (constant) or mesh.num_elements()");
  CHECK_STATUS(datamunge_fem_fem1d_solve(nodes, 5, &one, 1, NULL, 0, datamunge_fem_builtin_source1d_evaluate, &src, &d0,
                                         &d0, &u),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_fem_fem1d_solve(nodes, 0, &one, 1, &one, 1, datamunge_fem_builtin_source1d_evaluate, &src, &d0,
                                         &d0, &u),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_fem_fem1d_solve(nodes, 5, &one, 1, &one, 1, failing, NULL, &d0, &d0, &u),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK(u == NULL);

  /* transient: zero source, Dirichlet zero ends, frames at 0, .4, .8, 1 */
  const double u0[5] = {0, 1, 1, 1, 0};
  double* times = NULL;
  size_t frames = 0;
  CHECK_OK(datamunge_fem_builtin_source1d("zero", 4, NULL, 0, &src));
  CHECK_OK(datamunge_fem_fem1d_solve_transient(nodes, 5, &one, 1, &zero, 1, datamunge_fem_builtin_source1d_evaluate,
                                               &src, &d0, &d0, u0, 5, 1.0, 0.4, &times, &u, &frames));
  CHECK(frames == 4 && times[0] == 0 && times[3] == 1.0);
  CHECK(u[0 * 5 + 2] == 1 && u[3 * 5 + 0] == 0);
  CHECK(u[3 * 5 + 2] > 0 && u[3 * 5 + 2] < u[1 * 5 + 2]);
  datamunge_free(times);
  datamunge_free(u);
  CHECK_STATUS(datamunge_fem_fem1d_solve_transient(nodes, 5, &one, 1, &zero, 1,
                                                   datamunge_fem_builtin_source1d_evaluate, &src, &d0, &d0, u0, 4, 1.0,
                                                   0.4, &times, &u, &frames),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FEM1D::solve_transient: u0 must have one value per mesh node");
  CHECK_STATUS(datamunge_fem_fem1d_solve_transient(nodes, 5, &one, 1, &zero, 1,
                                                   datamunge_fem_builtin_source1d_evaluate, &src, &d0, &d0, u0, 5, -1.0,
                                                   0.4, &times, &u, &frames),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_fem_fem1d_solve_transient(nodes, 5, &one, 1, &zero, 1,
                                                   datamunge_fem_builtin_source1d_evaluate, &src, &d0, &d0, u0, 5, 1e300,
                                                   1e-310, &times, &u, &frames),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_fem_fem1d_solve_transient(nodes, 5, &one, 1, &zero, 1, failing, NULL, &d0, &d0, u0, 5, 1.0,
                                                   0.4, &times, &u, &frames),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK(times == NULL && u == NULL && frames == 0);
  return check_finish();
}
