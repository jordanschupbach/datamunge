#include <datamunge/base/alloc.h>
#include <datamunge/cad/math.h>
#include <stdint.h>

#include "../check.h"

static void check_fixed_geometry(void) {
  const datamunge_cad_Vec3d x = {1, 0, 0}, y = {0, 1, 0}, z = {0, 0, 1};
  const datamunge_cad_Vec3d cross = datamunge_cad_Vec3d_cross(x, y);
  CHECK(cross.x == 0.0 && cross.y == 0.0 && cross.z == 1.0);
  const datamunge_cad_Vec3d perpendicular = datamunge_cad_Vec3d_any_perpendicular(z);
  CHECK(datamunge_cad_Vec3d_dot(perpendicular, z) == 0.0);
  CHECK_NEAR(datamunge_cad_Vec3d_length(perpendicular), 1.0, 1e-15);
  const datamunge_cad_Vec4d weighted  = datamunge_cad_Vec4d_from_weighted(y, 2.0);
  const datamunge_cad_Vec3d projected = datamunge_cad_Vec4d_project(weighted);
  CHECK(projected.x == 0.0 && projected.y == 1.0 && projected.z == 0.0);
  const datamunge_cad_Interval interval = datamunge_cad_Interval_multiply(
      (datamunge_cad_Interval){-3, 2}, (datamunge_cad_Interval){-5, -1});
  CHECK(interval.lo == -10 && interval.hi == 15);
  datamunge_cad_Box3d box = datamunge_cad_Box3d_empty();
  CHECK(datamunge_cad_Box3d_is_empty(box));
  datamunge_cad_Box3d_expand_point(&box, (datamunge_cad_Vec3d){-1, 0, 2});
  datamunge_cad_Box3d_expand_point(&box, (datamunge_cad_Vec3d){4, 2, 3});
  CHECK(!datamunge_cad_Box3d_is_empty(box));
  CHECK(datamunge_cad_Box3d_min(box).x == -1.0 && datamunge_cad_Box3d_max(box).y == 2.0);
  CHECK(datamunge_cad_Box3d_center(box).z == 2.5);
  CHECK_NEAR(datamunge_cad_Box3d_diagonal(box), sqrt(30.0), 1e-14);
  const datamunge_cad_Box3d neighbor = {{5, 6}, {0, 1}, {2, 3}};
  CHECK(!datamunge_cad_Box3d_overlaps(box, neighbor));
  CHECK(datamunge_cad_Box3d_overlaps_padded(box, neighbor, 1.0));
  datamunge_cad_Box3d_expand(&box, neighbor);
  CHECK(datamunge_cad_Box3d_max(box).x == 6.0);

  const datamunge_cad_Mat3d a = datamunge_cad_Mat3d_from_rows(
      (datamunge_cad_Vec3d){4, 1, 0},
      (datamunge_cad_Vec3d){0, 2, 0},
      (datamunge_cad_Vec3d){0, 1, 8});
  CHECK(datamunge_cad_Mat3d_determinant(a) == 64);
  datamunge_cad_Vec3d solution = {0};
  CHECK(datamunge_cad_Mat3d_solve(a, (datamunge_cad_Vec3d){6, 4, 26}, &solution, 1e-7));
  CHECK(solution.x == 1 && solution.y == 2 && solution.z == 3);
  datamunge_cad_Mat3d inverse = a;
  CHECK(!datamunge_cad_Mat3d_inverse(datamunge_cad_Mat3d_zero(), &inverse, 1e-7));
  CHECK(inverse.m[0][0] == 4 && inverse.m[2][2] == 8);

  const datamunge_cad_Mat4d general = {
      .m = {{2, 0, 0, 5}, {0, 3, 0, 3}, {0, 0, 4, 4}, {0.25, 0, 0, 1}}};
  datamunge_cad_Mat4d invert4 = {0};
  CHECK(datamunge_cad_Mat4d_inverse(general, &invert4, 1e-7));
  const datamunge_cad_Mat4d identity = datamunge_cad_Mat4d_multiply(general, invert4);
  for (size_t i = 0; i < 4; ++i) {
    for (size_t j = 0; j < 4; ++j)
      CHECK_NEAR(identity.m[i][j], i == j ? 1.0 : 0.0, 1e-13);
  }
  const datamunge_cad_Mat4d scaling = datamunge_cad_Mat4d_scaling((datamunge_cad_Vec3d){2, 4, 8});
  const datamunge_cad_Vec3d normal =
      datamunge_cad_Mat4d_transform_normal(scaling, (datamunge_cad_Vec3d){1, 1, 1});
  CHECK(normal.x == 0.5 && normal.y == 0.25 && normal.z == 0.125);
}

static datamunge_status residual(double x, void* context, double* out) {
  *out = x * x - *(const double*)context;
  return DATAMUNGE_OK;
}

static datamunge_status derivative(double x, void* context, double* out, double* df) {
  *df = 2.0 * x;
  return residual(x, context, out);
}

static datamunge_status objective(double x, void* context, double* out) {
  const double dx = x - *(const double*)context;
  *out            = dx * dx + 0.25;
  return DATAMUNGE_OK;
}

static datamunge_status integrand(double x, void* context, double* out) {
  *out = *(const double*)context * x * x;
  return DATAMUNGE_OK;
}

static datamunge_status refused(double x, void* context, double* out) {
  (void)x;
  (void)out;
  ++*(int*)context;
  return DATAMUNGE_DOMAIN_ERROR;
}

static void check_scalar_methods(void) {
  double                     two    = 2.0;
  double                     root   = -99.0;
  datamunge_cad_SolveOptions opt    = datamunge_cad_solve_options();
  datamunge_cad_SolveResult  result = {0};
  CHECK_OK(datamunge_cad_newton_bracketed(derivative, &two, 0, 2, &root, opt, &result));
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_CONVERGED && result.iterations > 0);
  CHECK_NEAR(root, sqrt(2.0), 1e-12);
  CHECK_OK(datamunge_cad_brent_root(residual, &two, 2, 0, &root, opt, &result));
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_CONVERGED);
  CHECK_NEAR(root, sqrt(2.0), 1e-12);
  root = -99;
  CHECK_OK(datamunge_cad_brent_root(residual, &two, 2, 3, &root, opt, &result));
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_DIVERGED && root == -99);
  CHECK_OK(
      datamunge_cad_brent_minimize(objective, &two, -2, 7, &root, &result.residual, opt, &result));
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_CONVERGED);
  CHECK_NEAR(root, 2.0, 1e-7);
  CHECK_NEAR(result.residual, 0.25, 1e-15);
  int called = 0;
  root       = -99;
  CHECK_STATUS(
      datamunge_cad_brent_root(refused, &called, 0, 2, &root, opt, &result),
      DATAMUNGE_DOMAIN_ERROR);
  CHECK(called == 1 && root == -99 && result.status == DATAMUNGE_CAD_SOLVE_CONVERGED);

  double nodes[33], weights[33], value = 0.0;
  int    orders[] = {1, 16, 33};
  for (size_t i = 0; i < sizeof(orders) / sizeof(orders[0]); ++i) {
    int n = orders[i];
    CHECK_OK(datamunge_cad_gauss_legendre_rule(n, nodes, weights));
    double sum = 0.0;
    for (int k = 0; k < n; ++k) {
      CHECK_NEAR(nodes[k], -nodes[n - 1 - k], 1e-15);
      CHECK(weights[k] == weights[n - 1 - k]);
      sum += weights[k];
    }
    CHECK_NEAR(sum, 2.0, 1e-13);
  }
  CHECK_OK(datamunge_cad_gauss_legendre(integrand, &two, 1, 0, 33, &value));
  CHECK_NEAR(value, -2.0 / 3.0, 1e-13);
  double error = 0.0;
  CHECK_OK(datamunge_cad_adaptive_quadrature(integrand, &two, 0, 1, 1e-12, 7, &value, &error));
  CHECK_NEAR(value, 2.0 / 3.0, 1e-13);
  CHECK(error >= 0.0 && error <= 1e-12);
  value  = -99;
  error  = -88;
  called = 0;
  CHECK_STATUS(
      datamunge_cad_adaptive_quadrature(refused, &called, 0, 1, 1e-12, 7, &value, &error),
      DATAMUNGE_DOMAIN_ERROR);
  CHECK(called == 1 && value == -99 && error == -88);
}

static void check_dense_matrices(void) {
  const double       square[]       = {4., 1., 1., 3.};
  const double       tall[]         = {1., 0., 1., 1., 1., 2.};
  const double       observations[] = {1., 3., 5.};
  double             rhs[] = {6., 7.}, solution[] = {12., 13.};
  datamunge_cmat_f64 a      = datamunge_cmat_f64_of(square, 2, 2);
  datamunge_vec_f64  x      = datamunge_vec_f64_of(solution, 2);
  int                solved = 0;
  CHECK(
      datamunge_cad_matrix_solve_lu(a, datamunge_cvec_f64_of(rhs, 2), x, 1e-14, &solved) ==
      DATAMUNGE_OK);
  CHECK(solved && solution[0] == 1.0 && solution[1] == 2.0);

  const datamunge_cvec_f64 reverse_rhs    = {rhs + 1, 2, -1};
  datamunge_vec_f64        reverse_output = {rhs + 1, 2, -1};
  datamunge_cad_matrix_multiply_vector(
      a, (datamunge_cvec_f64){solution + 1, 2, -1}, reverse_output);
  CHECK(rhs[1] == 9.0 && rhs[0] == 5.0);
  CHECK(
      datamunge_cad_matrix_solve_cholesky(a, reverse_rhs, reverse_output, 1e-14, &solved) ==
      DATAMUNGE_OK);
  CHECK(solved);
  CHECK_NEAR(rhs[1], 2.0, 1e-14);
  CHECK_NEAR(rhs[0], 1.0, 1e-14);

  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(tall, 3, 2);
  CHECK(
      datamunge_cad_matrix_solve_least_squares(
          design, datamunge_cvec_f64_of(observations, 3), x, 1e-14, &solved) == DATAMUNGE_OK);
  CHECK(solved);
  CHECK_NEAR(solution[0], 1.0, 1e-14);
  CHECK_NEAR(solution[1], 2.0, 1e-14);

  double transposed[6];
  datamunge_cad_matrix_transpose(design, datamunge_mat_f64_of(transposed, 2, 3));
  double product[4];
  datamunge_cad_matrix_multiply(
      datamunge_cmat_f64_of(transposed, 2, 3), design, datamunge_mat_f64_of(product, 2, 2));
  CHECK(product[0] == 3.0 && product[1] == 3.0 && product[2] == 3.0 && product[3] == 5.0);
  datamunge_cad_matrix_identity(datamunge_mat_f64_of(transposed, 2, 3));
  CHECK(
      transposed[0] == 1.0 && transposed[1] == 0.0 && transposed[4] == 1.0 && transposed[5] == 0.0);

  const double singular[] = {1., 1., 1., 1.};
  solution[0]             = 12.0;
  a.data                  = singular;
  CHECK(
      datamunge_cad_matrix_solve_lu(a, datamunge_cvec_f64_of(rhs, 2), x, 1e-14, &solved) ==
      DATAMUNGE_OK);
  CHECK(!solved && solution[0] == 12.0);
  CHECK(
      datamunge_cad_matrix_solve_cholesky(a, datamunge_cvec_f64_of(rhs, 2), x, 1e-14, &solved) ==
      DATAMUNGE_OK);
  CHECK(!solved && solution[0] == 12.0);

  a.rows = a.cols = SIZE_MAX;
  CHECK(
      datamunge_cad_matrix_solve_lu(
          a,
          (datamunge_cvec_f64){rhs, SIZE_MAX, 1},
          (datamunge_vec_f64){solution, SIZE_MAX, 1},
          1e-14,
          &solved) == DATAMUNGE_LENGTH_ERROR);
  CHECK(!solved && solution[0] == 12.0);
}

static void check_svd(void) {
  const double             data[] = {0, 3, 0, 4, 0, 0};
  const datamunge_cmat_f64 a      = datamunge_cmat_f64_of(data, 2, 3);
  double                   left_data[4], right_data[6], s[2];
  datamunge_mat_f64        u = datamunge_mat_f64_of(left_data, 2, 2);
  datamunge_mat_f64        v = {right_data, 3, 2, 1, 3};
  CHECK(datamunge_cad_matrix_svd(a, &u, datamunge_vec_f64_of(s, 2), &v) == DATAMUNGE_OK);
  CHECK(s[0] == 4.0 && s[1] == 3.0);
  for (size_t i = 0; i < a.rows; ++i) {
    for (size_t j = 0; j < a.cols; ++j) {
      const double restored =
          left_data[i * 2] * s[0] * right_data[j] + left_data[i * 2 + 1] * s[1] * right_data[3 + j];
      CHECK(restored == data[i * 3 + j]);
    }
  }
  size_t  rank = 99, count = 99;
  double* basis = NULL;
  CHECK(datamunge_cad_matrix_rank(a, 1e-10, &rank) == DATAMUNGE_OK && rank == 2);
  CHECK(datamunge_cad_matrix_nullspace(a, 1e-10, &basis, &count) == DATAMUNGE_OK);
  CHECK(count == 1);
  CHECK(basis && basis[0] == 0.0 && basis[1] == 0.0 && basis[2] == 1.0);
  datamunge_free(basis);

  // Tied values retain source column order for both factors, including above
  // the size at which the legacy sort could reorder equivalent entries.
  double            identity[18 * 18], factors[18 * 18], tied[18];
  datamunge_mat_f64 square = datamunge_mat_f64_of(identity, 18, 18);
  datamunge_cad_matrix_identity(square);
  v = datamunge_mat_f64_of(factors, 18, 18);
  CHECK(
      datamunge_cad_matrix_svd(
          datamunge_mat_f64_const(square), NULL, datamunge_vec_f64_of(tied, 18), &v) ==
      DATAMUNGE_OK);
  for (size_t i = 0; i < 18; ++i) {
    CHECK(tied[i] == 1.0);
    CHECK(factors[i * 18 + i] == 1.0);
  }
  CHECK(
      datamunge_cad_matrix_nullspace(datamunge_mat_f64_const(square), 1e-10, &basis, &count) ==
      DATAMUNGE_OK);
  CHECK(count == 0 && !basis);
  CHECK(
      datamunge_cad_matrix_svd(a, NULL, datamunge_vec_f64_of(s, 1), NULL) ==
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(s[0] == 4.0 && s[1] == 3.0);
}

static datamunge_status
sum_system(datamunge_cvec_f64 x, void* context, datamunge_vec_f64 r, datamunge_mat_f64 j) {
  int* calls = context;
  ++*calls;
  const double a = datamunge_cvec_f64_get(x, 0), b = datamunge_cvec_f64_get(x, 1);
  *datamunge_vec_f64_at(r, 0)    = a + b - 2.0;
  *datamunge_mat_f64_at(j, 0, 0) = 1.0;
  *datamunge_mat_f64_at(j, 0, 1) = 1.0;
  if (r.size == 2) {
    *datamunge_vec_f64_at(r, 1)    = a - b;
    *datamunge_mat_f64_at(j, 1, 0) = 1.0;
    *datamunge_mat_f64_at(j, 1, 1) = -1.0;
  }
  return DATAMUNGE_OK;
}

static datamunge_status
reject_trial(datamunge_cvec_f64 x, void* context, datamunge_vec_f64 r, datamunge_mat_f64 j) {
  datamunge_status status = sum_system(x, context, r, j);
  if (*(int*)context == 2)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "test callback");
  return status;
}

static datamunge_status
constant_system(datamunge_cvec_f64 x, void* context, datamunge_vec_f64 r, datamunge_mat_f64 j) {
  (void)x;
  (void)context;
  (void)j;
  *datamunge_vec_f64_at(r, 0) = 1.0;
  return DATAMUNGE_OK;
}

static datamunge_status
diagonal_system(datamunge_cvec_f64 x, void* context, datamunge_vec_f64 r, datamunge_mat_f64 j) {
  (void)context;
  for (size_t i = 0; i < x.size; ++i) {
    *datamunge_vec_f64_at(r, i)    = datamunge_cvec_f64_get(x, i) - (double)i;
    *datamunge_mat_f64_at(j, i, i) = 1.0;
  }
  return DATAMUNGE_OK;
}

static void check_systems(void) {
  double                     storage[] = {0.0, 123.0, 0.0};
  datamunge_vec_f64          x         = {storage + 2, 2, -2};
  datamunge_cad_SolveOptions options   = datamunge_cad_solve_options();
  datamunge_cad_SolveResult  result;
  int                        calls = 0;
  CHECK(datamunge_cad_newton_solve(sum_system, &calls, x, options, &result) == DATAMUNGE_OK);
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_CONVERGED && result.iterations == 2 && calls == 2);
  CHECK(storage[0] == 1.0 && storage[2] == 1.0 && storage[1] == 123.0);
  storage[0] = storage[2] = 0.0;
  calls                   = 0;
  CHECK(
      datamunge_cad_levenberg_marquardt(sum_system, &calls, x, 1, options, 1e-3, &result) ==
      DATAMUNGE_OK);
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_CONVERGED && calls > 1);
  CHECK_NEAR(storage[0] + storage[2], 2.0, 1e-12);
  CHECK(storage[1] == 123.0);

  storage[0] = storage[2] = 0.0;
  calls                   = 0;
  CHECK(
      datamunge_cad_levenberg_marquardt(reject_trial, &calls, x, 1, options, 1e-3, &result) ==
      DATAMUNGE_RUNTIME_ERROR);
  CHECK(storage[0] == 0.0 && storage[2] == 0.0 && calls == 2);
  CHECK(datamunge_cad_newton_solve(constant_system, NULL, x, options, &result) == DATAMUNGE_OK);
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_SINGULAR && result.iterations == 1);
  CHECK(
      datamunge_cad_newton_solve(NULL, NULL, datamunge_vec_f64_of(NULL, 0), options, &result) ==
      DATAMUNGE_OK);
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_CONVERGED && result.iterations == 0);
  options.max_iterations = 0;
  calls                  = 0;
  CHECK(
      datamunge_cad_levenberg_marquardt(sum_system, &calls, x, 1, options, 1e-3, &result) ==
      DATAMUNGE_OK);
  CHECK(
      result.status == DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS && result.iterations == 0 &&
      result.residual == 2.0 && calls == 1);

  double larger_parameters[13] = {0};
  options                      = datamunge_cad_solve_options();
  datamunge_vec_f64 large      = datamunge_vec_f64_of(larger_parameters, 13);
  CHECK(datamunge_cad_newton_solve(diagonal_system, NULL, large, options, &result) == DATAMUNGE_OK);
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_CONVERGED);
  for (size_t i = 0; i < large.size; ++i) {
    CHECK(larger_parameters[i] == (double)i);
    larger_parameters[i] = 0.0;
  }
  CHECK(
      datamunge_cad_levenberg_marquardt(diagonal_system, NULL, large, 16, options, 1e-3, &result) ==
      DATAMUNGE_OK);
  CHECK(result.status == DATAMUNGE_CAD_SOLVE_CONVERGED);
  for (size_t i = 0; i < large.size; ++i)
    CHECK_NEAR(larger_parameters[i], (double)i, 1e-12);
}

int main(void) {
  check_fixed_geometry();
  check_scalar_methods();
  check_dense_matrices();
  check_svd();
  check_systems();
  return check_finish();
}
