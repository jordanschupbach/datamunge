#include <datamunge/nn/linalg.h>

#include "../check.h"
#include "../../../src/datamunge/nn/linalg_dispatch.h"
#include "../../../src/datamunge/nn/linalg_lapack.h"

static void qr(void) {
  const double a[] = {1, 1, 2, -1, 3, 4};
  double       q[9], r[6];
  CHECK_OK(datamunge_nn_qr_f64(a, 3, 2, true, q, r));
  CHECK(r[2] == 0 && r[4] == 0 && r[5] == 0);
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 2; ++j) {
      double reconstructed = 0;
      for (size_t k = 0; k < 3; ++k)
        reconstructed += q[i * 3 + k] * r[k * 2 + j];
      CHECK(fabs(reconstructed - a[i * 2 + j]) < 1e-13);
    }
  CHECK_OK(datamunge_nn_qr_f64(NULL, 3, 0, true, q, NULL));
  CHECK(q[0] == 1 && q[4] == 1 && q[8] == 1 && q[7] == 0);
}

static void eigh(void) {
  const double a[] = {2, NAN, 1, 2};
  double       values[2], vectors[4];
  CHECK_OK(datamunge_nn_eigh_f64(a, 2, values, vectors));
  CHECK(fabs(values[0] - 1) < 1e-14 && fabs(values[1] - 3) < 1e-14);
  for (size_t j = 0; j < 2; ++j) {
    const double x = vectors[j], y = vectors[2 + j];
    CHECK(fabs(2 * x + y - values[j] * x) < 1e-14);
    CHECK(fabs(x + 2 * y - values[j] * y) < 1e-14);
    CHECK(fabs(x * x + y * y - 1) < 1e-14);
  }
  CHECK_OK(datamunge_nn_eigh_f64(a, 2, values, NULL));
  CHECK(fabs(values[0] - 1) < 1e-14 && fabs(values[1] - 3) < 1e-14);
}

static void svd(void) {
  const double a[] = {2, 4, 6, 1, 2, 3}; /* rank deficient and wide */
  double       values[2], u[4], v[9];
  CHECK_OK(datamunge_nn_svd_f64(a, 2, 3, true, values, u, v));
  CHECK(fabs(values[0] - sqrt(70)) < 1e-13 && values[1] < 1e-14);
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 3; ++j) {
      double reconstructed = 0;
      for (size_t k = 0; k < 2; ++k)
        reconstructed += u[i * 2 + k] * values[k] * v[j * 3 + k];
      CHECK(fabs(reconstructed - a[i * 3 + j]) < 1e-13);
    }
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j) {
      double dot = 0;
      for (size_t k = 0; k < 3; ++k)
        dot += v[k * 3 + i] * v[k * 3 + j];
      CHECK(fabs(dot - (i == j ? 1 : 0)) < 1e-14);
    }
  CHECK_OK(datamunge_nn_svd_f64(a, 2, 3, false, values, NULL, NULL));
  CHECK(fabs(values[0] - sqrt(70)) < 1e-13);
  CHECK_OK(datamunge_nn_svd_f64(NULL, 0, 3, true, NULL, NULL, v));
  CHECK(v[0] == 1 && v[4] == 1 && v[8] == 1 && v[7] == 0);
}

static void triangular(void) {
  const double lower[] = {2, NAN, 1, 3};
  double       b[]     = {2, 4, 7, 11};
  CHECK_OK(datamunge_nn_triangular_solve_f64(lower, b, b, 2, 2, true, false, false, NULL));
  CHECK(b[0] == 1 && b[1] == 2 && b[2] == 2 && b[3] == 3);

  const double rhs[] = {5, 9};
  double       out[2];
  CHECK_OK(datamunge_nn_triangular_solve_f64(lower, rhs, out, 2, 1, true, true, false, NULL));
  CHECK(out[0] == 1 && out[1] == 3);

  const double unit_upper[] = {NAN, 4, NAN, NAN}, unit_b[] = {13, 3};
  CHECK_OK(
      datamunge_nn_triangular_solve_f64(unit_upper, unit_b, out, 2, 1, false, false, true, NULL));
  CHECK(out[0] == 1 && out[1] == 3);
}

static void lu(void) {
  const double a[] = {0, 2, 3, 4}, singular[] = {1, 2, 2, 4};
  double       packed[4];
  memcpy(packed, a, sizeof packed);
  int64_t perm[2];
  int     sign = 0;
  CHECK_OK(datamunge_nn_lu_factor_f64(packed, perm, 2, &sign));
  CHECK(sign == -1 && perm[0] == 1 && perm[1] == 0);
  const datamunge_nn_DeterminantF64 det = datamunge_nn_lu_determinant_f64(packed, 2, sign);
  CHECK(det.sign == -1 && det.value == -6 && fabs(det.logabs - log(6)) < 1e-15);
  double rhs[] = {4, 8, 11, 22};
  CHECK_OK(datamunge_nn_lu_solve_factored_f64(packed, perm, rhs, rhs, 2, 2, NULL));
  CHECK(rhs[0] == 1 && rhs[1] == 2 && rhs[2] == 2 && rhs[3] == 4);
  const double adjoint_b[] = {6, 10};
  double       out[2];
  CHECK_OK(datamunge_nn_solve_f64(a, adjoint_b, out, 2, 1, true));
  CHECK(out[0] == 1 && out[1] == 2);
  CHECK_STATUS(
      datamunge_nn_solve_f64(singular, adjoint_b, out, 2, 1, false), DATAMUNGE_RUNTIME_ERROR);
  const int64_t invalid[] = {-1, 0};
  CHECK_STATUS(
      datamunge_nn_lu_permute_f64(invalid, adjoint_b, out, 2, 1), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_nn_lu_factor_f64(NULL, NULL, 0, &sign));
  CHECK(sign == 1 && datamunge_nn_lu_determinant_f64(NULL, 0, sign).value == 1);
  const datamunge_nn_DeterminantF64 zero = datamunge_nn_lu_determinant_f64(NULL, 2, 0);
  CHECK(zero.sign == 0 && zero.value == 0 && isinf(zero.logabs) && zero.logabs < 0);
}

static void lu_panel(void) {
  enum { n = 12 };
  double  ordinary[n * n], panel[n * n];
  int64_t direct_perm[n], panel_perm[n], pivots[n];
  int     direct_sign = 0, panel_sign = 1;
  for (size_t row = 0; row < n; ++row) {
    panel_perm[row] = (int64_t)row;
    for (size_t col = 0; col < n; ++col) {
      const double value      = ((row + 1) % n == col ? 24. : 0.) + (double)((row * 5 + col) % 7);
      ordinary[row * n + col] = panel[col * n + row] = value;
    }
  }
  CHECK_OK(datamunge_nn_lu_factor_f64(ordinary, direct_perm, n, &direct_sign));
  CHECK_OK(datamunge_nn_lu_panel_f64(panel, n, n, 0, n, pivots, panel_perm, &panel_sign, NULL));
  CHECK(direct_sign && direct_sign == panel_sign);
  CHECK(memcmp(direct_perm, panel_perm, sizeof direct_perm) == 0);
  for (size_t row = 0; row < n; ++row)
    for (size_t col = 0; col < n; ++col)
      CHECK(fabs(ordinary[row * n + col] - panel[col * n + row]) < 1e-13);
}

static void cholesky(void) {
  double lower[] = {4, NAN, 2, 10};
  CHECK_OK(datamunge_nn_cholesky_f64(lower, 2, lower));
  CHECK(lower[0] == 2 && lower[1] == 0 && lower[2] == 1 && lower[3] == 3);
  const double not_spd[] = {1, 2, 2, 1};
  CHECK_STATUS(datamunge_nn_cholesky_f64(not_spd, 2, lower), DATAMUNGE_RUNTIME_ERROR);
  CHECK(lower[0] == 2 && lower[2] == 1 && lower[3] == 3);
}

/** @brief Run one item at a time in reverse to exercise independent block task ranges. */
static datamunge_status split_reverse(int64_t n, datamunge_nn_BlockTask task, void* data) {
  for (int64_t i = n; i > 0; --i)
    DATAMUNGE_TRY(task(i - 1, i, data));
  return DATAMUNGE_OK;
}

/** @brief Make the native scheduler choose the LU look-ahead path. */
static datamunge_status two_threads(int* count) {
  *count = 2;
  return DATAMUNGE_OK;
}

/** @brief Simulate a failed matrix update after scratch has been allocated. */
static datamunge_status fail_gemm(
    bool ta, bool tb, int64_t m, int64_t n, int64_t k, const double* a, int64_t lda,
    const double* b, int64_t ldb, double* c, int64_t ldc) {
  (void)ta;
  (void)tb;
  (void)m;
  (void)n;
  (void)k;
  (void)a;
  (void)lda;
  (void)b;
  (void)ldb;
  (void)c;
  (void)ldc;
  return DATAMUNGE_DOMAIN_ERROR;
}

/** @brief Check transposed and reversed triangular leaves with an aliased wide RHS. */
static void blocked_triangular(void) {
  enum { n = 71, cols = 131 };
  static double a[n * n], x[n * cols];
  const datamunge_nn_BlockOpsF64 ops = {.run = split_reverse};
  for (int lower = 0; lower <= 1; ++lower) {
    for (int transpose = 0; transpose <= 1; ++transpose) {
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
          const bool stored = lower ? j < i : i < j;
          a[i * n + j] = i == j ? (transpose ? NAN : 3) : (stored ? .25 : NAN);
        }
      for (int i = 0; i < n; ++i) {
        const int offdiag = lower != transpose ? i : n - i - 1;
        for (int j = 0; j < cols; ++j)
          x[i * cols + j] = (j - 1) * ((transpose ? 1 : 3) + .25 * offdiag);
      }
      CHECK_OK(datamunge_nn_triangular_solve_blocked_f64(
          a, x, x, n, cols, lower, transpose, transpose, &ops));
      bool exact = true;
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < cols; ++j)
          exact = exact && x[i * cols + j] == j - 1;
      CHECK(exact);
    }
  }
  CHECK_OK(datamunge_nn_triangular_solve_blocked_f64(NULL, NULL, NULL, 1, 0, true, false, false, NULL));
  CHECK_STATUS(datamunge_nn_triangular_solve_blocked_f64(
      a, x, x, SIZE_MAX, 1, true, false, false, NULL), DATAMUNGE_LENGTH_ERROR);
  const datamunge_nn_BlockOpsF64 fail = {.subtract_product = fail_gemm};
  CHECK_STATUS(datamunge_nn_triangular_solve_blocked_f64(
      a, x, x, n, cols, false, true, true, &fail), DATAMUNGE_DOMAIN_ERROR);
}

/** @brief Check recursive right-solves and symmetric updates against a known dense factor. */
static void blocked_cholesky(void) {
  enum { n = 257 };
  static double a[n * n];
  const datamunge_nn_BlockOpsF64 ops = {.run = split_reverse};
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      a[i * n + j] = i == j ? 4 + j * .0625 : (j < i ? .5 + j * .0625 : NAN);
  bool ok = false;
  CHECK_OK(datamunge_nn_cholesky_blocked_f64(a, n, a, &ok, &ops));
  CHECK(ok);
  bool exact = true;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      exact = exact && a[i * n + j] == (i == j ? 2 : (j < i ? .25 : 0));
  CHECK(exact);

  memset(a, 0, sizeof a);
  for (int i = 0; i < n - 1; ++i)
    a[i * n + i] = 2;
  CHECK_OK(datamunge_nn_cholesky_blocked_f64(a, n, a, &ok, &ops));
  CHECK(!ok);
  CHECK_OK(datamunge_nn_cholesky_blocked_f64(NULL, 0, NULL, &ok, NULL));
  CHECK(ok);
}

/** @brief Check pivoted LU look-ahead, singularity, and update failure propagation. */
static void blocked_lu(void) {
  enum { n = 257 };
  static double a[n * n];
  int64_t perm[n];
  int parity = 0;
  const datamunge_nn_BlockOpsF64 ops = {.run = split_reverse, .threads = two_threads};
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const int row = (i + 1) % n;
      a[i * n + j] = (row == j ? 384 : 0) + ((row + j * 13) % 11 - 5) * .125;
    }
  }
  const datamunge_nn_BlockOpsF64 fail = {.subtract_product = fail_gemm};
  CHECK_STATUS(datamunge_nn_lu_blocked_f64(a, n, perm, &parity, &fail), DATAMUNGE_DOMAIN_ERROR);
  CHECK_OK(datamunge_nn_lu_blocked_f64(a, n, perm, &parity, &ops));
  CHECK(parity == 1);
  bool accurate = true;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double sum = 0;
      for (int k = 0; k < i && k <= j; ++k)
        sum += a[i * n + k] * a[k * n + j];
      if (i <= j)
        sum += a[i * n + j];
      const int row = (int)((perm[i] + 1) % n);
      const double expected = (row == j ? 384 : 0) + ((row + j * 13) % 11 - 5) * .125;
      accurate = accurate && fabs(sum - expected) < 1e-12;
    }
  CHECK(accurate);

  memset(a, 0, sizeof a);
  for (int i = 0; i < n - 1; ++i)
    a[i * n + i] = 1;
  CHECK_OK(datamunge_nn_lu_blocked_f64(a, n, perm, &parity, &ops));
  CHECK(parity == 0);
}

/** @brief Run complete packed drivers with the portable execution policy. */
static void dispatch(void) {
  const int backend = datamunge_nn_linalg_backend_get();
  datamunge_nn_linalg_backend_set(DATAMUNGE_NN_LINALG_BUILTIN);
  const double a[] = {2, 1, 0, 4};
  const double b[] = {2, 1, 4, 6};
  double x[4];
  bool solved;
  CHECK_OK(datamunge_nn_lu_solve_dispatch(a, b, x, 2, 2, true, &solved, NULL));
  CHECK(solved && x[0] == 1 && x[1] == 0.5 && x[2] == 0.75 && x[3] == 1.375);
  datamunge_nn_SharedLu* factors;
  CHECK_OK(datamunge_nn_shared_lu(a, 2, true, &factors, NULL));
  CHECK(factors != NULL);
  if (factors) {
    double shared_x[4];
    CHECK(datamunge_nn_shared_lu_scratch(factors, 2) == 0);
    CHECK_OK(datamunge_nn_shared_lu_apply(factors, b, shared_x, NULL, 2, &solved, NULL));
    CHECK(solved && memcmp(x, shared_x, sizeof x) == 0);
  }
  datamunge_nn_shared_lu_free(factors);

  const double singular[] = {1, 2, 2, 4};
  CHECK_OK(datamunge_nn_shared_lu(singular, 2, false, &factors, NULL));
  CHECK(factors == NULL);
  double sign, logabs, det;
  CHECK_OK(datamunge_nn_lu_det_dispatch(singular, 2, &sign, &logabs, &det, NULL));
  CHECK(sign == 0 && det == 0 && logabs == -INFINITY);

  enum { order = 49 };
  double diagonal[order * order] = {0}, q[order * order], r[order * order], values[order];
  for (int i = 0; i < order; ++i)
    diagonal[i * order + i] = i + 1;
  CHECK_OK(datamunge_nn_qr_dispatch(diagonal, q, r, order, order, false, NULL));
  CHECK(q[0] * r[0] == 1 && q[order * order - 1] * r[order * order - 1] == order);
  CHECK_OK(datamunge_nn_eigh_dispatch(diagonal, values, q, order, NULL));
  CHECK_NEAR(values[0], 1, 1e-12);
  CHECK_NEAR(values[order - 1], order, 1e-12);
  CHECK_OK(datamunge_nn_svd_dispatch(diagonal, values, q, r, order, order, false, NULL));
  CHECK_NEAR(values[0], order, 1e-12);
  CHECK_NEAR(values[order - 1], 1, 1e-12);
  CHECK_OK(datamunge_nn_cholesky_dispatch(NULL, NULL, 0, &solved, NULL));
  CHECK(solved);
  datamunge_nn_linalg_backend_set(backend);
}

int main(void) {
  const double rotation[] = {0, -1, 0, 1, 0, 0, 0, 0, 2};
  double       er[3], ei[3], vr[9], vi[9];
  CHECK_OK(datamunge_nn_eig_f64(rotation, 3, er, ei, vr, vi));
  CHECK(er[0] == 0 && er[1] == 0 && er[2] == 2);
  CHECK(ei[0] == -1 && ei[1] == 1 && ei[2] == 0);
  for (size_t j = 0; j < 3; ++j) {
    double norm2 = 0;
    for (size_t i = 0; i < 3; ++i) {
      const double r = vr[3 * i + j], im = vi[3 * i + j];
      double       ar = 0, ai = 0;
      for (size_t k = 0; k < 3; ++k) {
        ar += rotation[3 * i + k] * vr[3 * k + j];
        ai += rotation[3 * i + k] * vi[3 * k + j];
      }
      CHECK(fabs(ar - (er[j] * r - ei[j] * im)) < 1e-14);
      CHECK(fabs(ai - (er[j] * im + ei[j] * r)) < 1e-14);
      norm2 += r * r + im * im;
    }
    CHECK(fabs(norm2 - 1) < 1e-14);
  }
  const double zero[4] = {0};
  CHECK_OK(datamunge_nn_eig_f64(zero, 2, er, ei, vr, vi));
  CHECK(er[0] == 0 && er[1] == 0 && ei[0] == 0 && ei[1] == 0);
  CHECK(vr[0] == 1 && vr[1] == 0 && vr[2] == 0 && vr[3] == 1);
  CHECK_OK(datamunge_nn_eig_f64(rotation, 3, er, ei, NULL, NULL));
  CHECK(ei[0] == -1 && ei[1] == 1 && er[2] == 2);
  CHECK_STATUS(datamunge_nn_eig_f64(rotation, 3, er, ei, vr, NULL), DATAMUNGE_INVALID_ARGUMENT);
  qr();
  eigh();
  svd();
  triangular();
  lu();
  lu_panel();
  cholesky();
  blocked_triangular();
  blocked_cholesky();
  blocked_lu();
  dispatch();
  return check_finish();
}
