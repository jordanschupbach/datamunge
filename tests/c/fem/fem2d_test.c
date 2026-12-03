/** @file fem2d_test.c
 *  @brief C tests for datamunge/fem/fem2d.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/fem/fem2d.h>
#include <datamunge/fem/mesh2d.h>

#include <math.h>

/** @brief Counts calls and returns 0. */
static datamunge_status counting(void* self, double x, double y, double* out) {
  (void)x;
  (void)y;
  ++*(int*)self;
  *out = 0;
  return DATAMUNGE_OK;
}

/** @brief Always fails. */
static datamunge_status failing(void* self, double x, double y, double* out) {
  (void)self;
  (void)x;
  (void)y;
  (void)out;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "source failed");
}

int main(void) {
  datamunge_geometry_Point2D* nodes = NULL;
  datamunge_geometry_Triangle* tris = NULL;
  size_t n = 0, t = 0, b = 0;
  int* boundary = NULL;
  double* u = NULL;
  double values[64];
  datamunge_fem_BuiltinSource2D src;
  int calls = 0;

  CHECK_OK(datamunge_fem_make_rectangular_mesh2d(0, 0, 1, 1, 4, 4, &nodes, &n, &tris, &t));
  CHECK_OK(datamunge_fem_boundary_nodes(tris, t, &boundary, &b));
  CHECK(n == 25 && t == 32 && b == 16);

  /* P1 elements reproduce a harmonic linear field exactly (to the CG tolerance). */
  for (size_t i = 0; i < b; ++i) values[i] = nodes[boundary[i]].x + 2 * nodes[boundary[i]].y;
  CHECK_OK(datamunge_fem_fem2d_solve(nodes, n, tris, t, 1.0, counting, &calls, boundary, b, values, b, &u));
  CHECK(calls == 3 * 32);
  {
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
      const double e = fabs(u[i] - (nodes[i].x + 2 * nodes[i].y));
      worst = worst < e ? e : worst;
    }
    CHECK(worst < 1e-7);
  }
  datamunge_free(u);

  /* Constant source, zero boundary: positive interior, symmetric, centre near the series value
   * u(1/2, 1/2) = 0.0736713... for -Laplacian u = 1 on the unit square. */
  for (size_t i = 0; i < b; ++i) values[i] = 0;
  CHECK_OK(datamunge_fem_builtin_source2d("constant", 8, NULL, 0, &src));
  CHECK(src.a == 1);
  CHECK_OK(datamunge_fem_fem2d_solve(nodes, n, tris, t, 1.0, datamunge_fem_builtin_source2d_evaluate, &src, boundary,
                                     b, values, b, &u));
  CHECK(u[12] > 0);
  CHECK_NEAR(u[12], 0.0736713, 0.01);
  CHECK_NEAR(u[6], u[18], 1e-7);
  CHECK(u[0] == 0);
  datamunge_free(u);

  /* Built-in sources. */
  {
    const double p[] = {2, 3};
    double v = 0;
    CHECK_OK(datamunge_fem_builtin_source2d("sine", 4, p, 2, &src));
    CHECK(src.a == 2 && src.b == 3 && src.c == 1);
    CHECK_OK(datamunge_fem_builtin_source2d_evaluate(&src, 0.5, 0.25, &v));
    CHECK(v == 2 * sin(3 * 0.5) * sin(1 * 0.25));
    CHECK_OK(datamunge_fem_builtin_source2d("zero", 4, p, 2, &src));
    CHECK_OK(datamunge_fem_builtin_source2d_evaluate(&src, 0.5, 0.25, &v));
    CHECK(v == 0);
    CHECK_STATUS(datamunge_fem_builtin_source2d("cosine", 6, p, 2, &src), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "FEM2D::solve_builtin: unknown source 'cosine'");
  }

  /* Errors. */
  CHECK_STATUS(datamunge_fem_fem2d_solve(nodes, n, tris, t, 1.0, counting, &calls, boundary, b, values, b - 1, &u),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FEM2D::solve: dirichlet_nodes and dirichlet_values must have the same size");
  {
    const int bad[] = {0, 25};
    CHECK_STATUS(datamunge_fem_fem2d_solve(nodes, n, tris, t, 1.0, counting, &calls, bad, 2, values, 2, &u),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "FEM2D::solve: dirichlet_nodes contains an out-of-range index");
  }
  {
    int all[25];
    for (int i = 0; i < 25; ++i) all[i] = i;
    CHECK_STATUS(datamunge_fem_fem2d_solve(nodes, n, tris, t, 1.0, counting, &calls, all, 25, values, 25, &u),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "FEM2D::solve: at least one node must be free (unconstrained)");
  }
  CHECK_STATUS(datamunge_fem_fem2d_solve(nodes, n, tris, t, 1.0, failing, NULL, boundary, b, values, b, &u),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK(u == NULL);

  datamunge_free(nodes);
  datamunge_free(tris);
  datamunge_free(boundary);
  return check_finish();
}
