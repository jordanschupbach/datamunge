#include <datamunge/nn/linalg_householder.h>

#include "../check.h"

/** @brief Check a padded transpose with a short edge tile. */
static void transpose_tiles(void) {
  double a[9 * 13], t[11 * 14];
  for (int i = 0; i < 9 * 13; ++i)
    a[i] = i;
  for (int i = 0; i < 11 * 14; ++i)
    t[i] = -1;
  CHECK_OK(datamunge_nn_transpose_into_f64(a, 13, t, 14, 9, 11));
  for (int j = 0; j < 11; ++j) {
    for (int i = 0; i < 9; ++i)
      CHECK(t[j * 14 + i] == i * 13 + j);
    CHECK(t[j * 14 + 9] == -1);
  }
  CHECK_OK(datamunge_nn_transpose_into_f64(NULL, 0, NULL, 0, 4, 0));
  CHECK_STATUS(datamunge_nn_transpose_into_f64(a, 11, t, 8, 9, 11), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_transpose_into_f64(a, INT64_MAX, t, 9, 9, 11), DATAMUNGE_LENGTH_ERROR);
}

/** @brief Check scaled norms and an elementary reflector at ordinary and tiny scales. */
static void elementary_reflector(void) {
  const double x[] = {3, NAN, 4};
  double norm = 0;
  CHECK_OK(datamunge_nn_householder_norm_f64(2, x, 2, &norm, NULL));
  CHECK(norm == 5);
  const double large[] = {3e200, 4e200};
  CHECK_OK(datamunge_nn_householder_norm_f64(2, large, 1, &norm, NULL));
  CHECK_NEAR(norm / 1e200, 5.0, 1e-14);
  double alpha = 3, tail = 4, tau = 0;
  CHECK_OK(datamunge_nn_householder_reflector_f64(2, &alpha, &tail, 1, &tau, NULL));
  CHECK(alpha == -5 && tail == .5 && tau == 1.6);
  alpha = 3e-310;
  tail = 4e-310;
  CHECK_OK(datamunge_nn_householder_reflector_f64(2, &alpha, &tail, 1, &tau, NULL));
  CHECK_NEAR(alpha / 1e-310, -5, 1e-12);
  CHECK_NEAR(tail, .5, 1e-12);
  CHECK_NEAR(tau, 1.6, 1e-12);
  tail = 0;
  CHECK_OK(datamunge_nn_householder_reflector_f64(2, &alpha, &tail, 1, &tau, NULL));
  CHECK(tau == 0 && alpha < 0);
}

/** @brief Check blocked QR across a panel boundary and both orientations and output sizes. */
static void qr_reconstruction(void) {
  enum { cap = 73 };
  double a[cap * cap], q[cap * cap], r[cap * cap];
  for (int wide = 0; wide <= 1; ++wide) {
    const int m = wide ? 39 : cap, n = wide ? cap : 39;
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        a[i * n + j] = (i == j ? 9.0 : 0.0) + ((i * 17 + i * j * 19 + j * 31) % 41 - 20) / 77.0;
    for (int full = 0; full <= 1; ++full) {
      const int k = full || wide ? m : n;
      CHECK_OK(datamunge_nn_qr_householder_f64(a, q, r, m, n, full, NULL));
      bool reconstructs = true, orthogonal = true, upper = true;
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
          double v = 0.0;
          for (int t = 0; t < k; ++t)
            v += q[i * k + t] * r[t * n + j];
          reconstructs = reconstructs && fabs(v - a[i * n + j]) < 1e-12;
        }
      for (int i = 0; i < k; ++i) {
        for (int j = 0; j < i && j < n; ++j)
          upper = upper && r[i * n + j] == 0.0;
        for (int j = 0; j < k; ++j) {
          double v = 0.0;
          for (int t = 0; t < m; ++t)
            v += q[t * k + i] * q[t * k + j];
          orthogonal = orthogonal && fabs(v - (i == j ? 1.0 : 0.0)) < 1e-13;
        }
      }
      CHECK(reconstructs);
      CHECK(orthogonal);
      CHECK(upper);
    }
  }
  CHECK_OK(datamunge_nn_qr_householder_f64(NULL, q, NULL, 3, 0, true, NULL));
  for (int i = 0; i < 9; ++i)
    CHECK(q[i] == (i % 4 == 0 ? 1.0 : 0.0));
  CHECK_OK(datamunge_nn_qr_householder_f64(NULL, NULL, NULL, 3, 0, false, NULL));
  CHECK_OK(datamunge_nn_qr_householder_f64(NULL, NULL, NULL, 0, 3, true, NULL));
}

/** @brief Produce a kernel failure during panel projection. */
static datamunge_status reject_projection(
    bool transpose, int64_t m, int64_t n, double alpha, const double* a, int64_t lda,
    const double* x, int64_t incx, double beta, double* y, int64_t incy) {
  (void)transpose;
  (void)alpha;
  (void)incx;
  (void)beta;
  (void)incy;
  (void)m;
  (void)n;
  (void)a;
  (void)lda;
  (void)x;
  (void)y;
  return DATAMUNGE_DOMAIN_ERROR;
}

/** @brief Try each reflector orientation, including a row-major reflector view. */
static void compact_reflectors(void) {
  enum { rows = 39, cols = 37, lda = 42, nc = 5 };
  double panel[lda * cols], rm[rows * cols], tau[cols], b[rows * nc], original[rows * nc];
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < lda; ++i)
      panel[i + j * lda] = i >= rows ? NAN : ((i * 73 + j * 101 + i * j * 13) % 71 - 35) / 81.0;
  CHECK_OK(datamunge_nn_qr_factor_householder_f64(panel, lda, rows, cols, tau, NULL));
  for (int j = 0; j < cols; ++j) {
    CHECK(isnan(panel[rows + j * lda]));
    for (int i = 0; i < rows; ++i)
      rm[i * cols + j] = panel[i + j * lda];
  }
  for (int i = 0; i < rows * nc; ++i)
    b[i] = original[i] = (i % 37 - 18) * .125;
  CHECK_OK(datamunge_nn_apply_householder_f64(false, rows, nc, cols, panel, 1, lda, tau, b, rows, false, NULL));
  CHECK_OK(datamunge_nn_apply_householder_f64(true, rows, nc, cols, rm, cols, 1, tau, b, rows, false, NULL));
  for (int i = 0; i < rows * nc; ++i)
    CHECK_NEAR(b[i], original[i], 1e-13);
  CHECK_STATUS(datamunge_nn_apply_householder_f64(
      true, rows, nc, cols, rm, INT64_MAX, 1, tau, b, rows, false, NULL), DATAMUNGE_LENGTH_ERROR);
  const datamunge_nn_HouseholderOpsF64 fail = {.gemv = reject_projection};
  double small[] = {3, 4, 0, 1};
  CHECK_STATUS(datamunge_nn_qr_factor_householder_f64(small, 2, 2, 2, tau, &fail), DATAMUNGE_DOMAIN_ERROR);
  CHECK(small[0] == -5 && small[1] == .5);
}

/** @brief Reconstruct a tall matrix from the bidiagonal and both stored reflector families. */
static void bidiagonal_reconstruction(void) {
  enum { rows = 45, cols = 38, lda = 49 };
  double a[lda * cols], original[rows * cols], b[rows * cols], bt[cols * rows];
  double d[cols], e[cols - 1], tq[cols], tp[cols - 1];
  for (int j = 0; j < cols; ++j) {
    for (int i = 0; i < rows; ++i) {
      const double value = (i == j ? 1.0 : 0.0) + ((i * 97 + j * 67 + i * j * 23) % 127 - 63) / 113.0;
      a[i + j * lda] = original[i + j * rows] = value;
    }
    for (int i = rows; i < lda; ++i)
      a[i + j * lda] = NAN;
  }
  CHECK_OK(datamunge_nn_bidiagonalize_f64(a, lda, rows, cols, d, e, tq, tp, NULL));
  memset(bt, 0, sizeof bt);
  for (int j = 0; j < cols; ++j) {
    CHECK(a[j + j * lda] == d[j]);
    CHECK(isnan(a[rows + j * lda]));
    bt[j + j * cols] = d[j];
    if (j + 1 < cols) {
      CHECK(a[j + (j + 1) * lda] == e[j]);
      bt[j + 1 + j * cols] = e[j];
    }
  }
  CHECK_OK(datamunge_nn_apply_householder_f64(
      false, cols - 1, rows, cols - 1, a + lda, lda, 1, tp, bt + 1, cols, false, NULL));
  CHECK_OK(datamunge_nn_transpose_into_f64(bt, cols, b, rows, rows, cols));
  CHECK_OK(datamunge_nn_apply_householder_f64(false, rows, cols, cols, a, 1, lda, tq, b, rows, false, NULL));
  bool reconstructs = true;
  for (int i = 0; i < cols * rows; ++i)
    reconstructs = reconstructs && fabs(b[i] - original[i]) < 1e-12;
  CHECK(reconstructs);
  CHECK_STATUS(datamunge_nn_bidiagonalize_f64(a, lda, cols - 1, cols, d, e, tq, tp, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_bidiagonalize_f64(NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL));
  double vector[] = {3, 4};
  CHECK_OK(datamunge_nn_bidiagonalize_f64(vector, 2, 2, 1, d, NULL, tq, NULL, NULL));
  CHECK(d[0] == -5 && tq[0] == 1.6);
}

/** @brief Run disjoint blocks in reverse order to exercise the reduction's scheduling hooks. */
static datamunge_status run_reverse(
    int64_t count, int64_t grain, datamunge_nn_TridiagonalTask task, void* data) {
  while (count > 0) {
    const int64_t first = count > grain ? count - grain : 0;
    DATAMUNGE_TRY(task(first, count, data));
    count = first;
  }
  return DATAMUNGE_OK;
}

/** @brief Reconstruct a symmetric matrix using the reflector tails and both bands of T. */
static void tridiagonal_reconstruction(void) {
  enum { n = 257, lda = 261 };
  static double a[lda * n], q[n * n];
  double d[n], e[n - 1], tau[n - 1];
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < lda; ++i)
      a[i + j * lda] = (i < j || i >= n) ? NAN
                      : (i == j ? 4.0 : ((i * 53 + j * 89 + i * j * 17) % 103 - 51) / 123.0);
    q[j + j * n] = 1.0;
  }
  const datamunge_nn_TridiagonalOpsF64 ops = {.run = run_reverse};
  CHECK_OK(datamunge_nn_tridiagonalize_f64(a, lda, n, d, e, tau, &ops));
  CHECK_OK(datamunge_nn_apply_householder_f64(false, n - 1, n, n - 1, a + 1, 1, lda,
                                             tau, q + 1, n, false, NULL));
  bool reconstructs = true;
  bool canonical = true;
  for (int i = 0; i < n; ++i) {
    canonical = canonical && isnan(a[n + i * lda]) && a[i + i * lda] == d[i];
    if (i + 1 < n)
      canonical = canonical && a[i + 1 + i * lda] == e[i];
    for (int j = 0; j <= i; ++j) {
      double value = 0.0;
      for (int k = 0; k < n; ++k) {
        double entry = d[k] * q[j + k * n];
        if (k > 0) entry += e[k - 1] * q[j + (k - 1) * n];
        if (k + 1 < n) entry += e[k] * q[j + (k + 1) * n];
        value += q[i + k * n] * entry;
      }
      const double expected = i == j ? 4.0 : ((i * 53 + j * 89 + i * j * 17) % 103 - 51) / 123.0;
      reconstructs = reconstructs && fabs(value - expected) < 3e-13;
    }
  }
  CHECK(canonical);
  CHECK(reconstructs);
  CHECK_OK(datamunge_nn_tridiagonalize_f64(NULL, 0, 0, NULL, NULL, NULL, NULL));
  CHECK_OK(datamunge_nn_tridiagonalize_f64(a, lda, 1, d, NULL, NULL, NULL));
  CHECK(d[0] == a[0]);
  CHECK_STATUS(datamunge_nn_tridiagonalize_f64(a, lda, n, d, NULL, tau, NULL), DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Verify sorted root-free values with both orientations and with scaled eigenvalues. */
static void tridiagonal_iterations(void) {
  const double d0[7] = {1.0, 2.0, 3.0, 7.0, 4.0, 2.0, 1.0};
  const double e0[7] = {0.5, -0.25, 0.0, 0.75, -0.25, 0.5, 0.0};
  double d[7], e[7], vectors[7 * 8] = {0};
  memcpy(d, d0, sizeof d);
  memcpy(e, e0, sizeof e);
  for (int i = 0; i < 7; ++i) {
    vectors[i + i * 8] = 1.0;
    vectors[7 + i * 8] = NAN;
  }
  CHECK_OK(datamunge_nn_tridiagonal_ql_f64(7, d, e, vectors, 8, 7));
  for (int j = 0; j < 7; ++j) {
    CHECK(isnan(vectors[7 + j * 8]));
    for (int i = 0; i < 7; ++i) {
      const double x = vectors[i + j * 8];
      double lhs = d0[i] * x;
      if (i > 0) lhs += e0[i - 1] * vectors[i - 1 + j * 8];
      if (i + 1 < 7) lhs += e0[i] * vectors[i + 1 + j * 8];
      CHECK_NEAR(lhs, d[j] * x, 1e-13);
    }
  }
  for (int scale_case = 0; scale_case < 3; ++scale_case) {
    const double scale = scale_case == 0 ? 1.0 : (scale_case == 1 ? 1e-200 : 1e200);
    double values[7];
    for (int i = 0; i < 7; ++i) {
      values[i] = d0[i] * scale;
      e[i] = e0[i] * scale;
    }
    CHECK_OK(datamunge_nn_tridiagonal_values_f64(7, values, e));
    for (int i = 0; i < 7; ++i) {
      double error = INFINITY;
      for (int j = 0; j < 7; ++j)
        error = fmin(error, fabs(values[i] / scale - d[j]));
      CHECK(error < 2e-13);
      if (i) CHECK(values[i - 1] <= values[i]);
    }
  }
  CHECK_OK(datamunge_nn_tridiagonal_values_f64(0, NULL, NULL));
  CHECK_OK(datamunge_nn_tridiagonal_values_f64(1, d, NULL));
  CHECK_STATUS(datamunge_nn_tridiagonal_values_f64(2, d, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_tridiagonal_ql_f64(2, d, e, vectors, 1, 2), DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Exercise dqds on a spectrum with an analytic reference at very small and large scales. */
static void bidiagonal_singular_values(void) {
  enum { order = 257 };
  const double pi = acos(-1.0);
  double d[order], e[order - 1], s[order];
  const double magnitudes[] = {1.0, 1e-180, 1e170};
  for (size_t k = 0; k < sizeof magnitudes / sizeof magnitudes[0]; ++k) {
    const double scale = magnitudes[k];
    for (int i = 0; i < order; ++i) {
      d[i] = (i % 2 ? -scale : scale);
      if (i < order - 1)
        e[i] = (i % 3 ? scale : -scale);
    }
    CHECK_OK(datamunge_nn_bidiagonal_values_f64(order, d, e, s));
    for (int i = 0; i < order; ++i) {
      const double expected = 2.0 * cos((i + 1) * pi / (2 * order + 1));
      CHECK_NEAR(s[i] / scale, expected, 4e-14);
      if (i)
        CHECK(s[i - 1] >= s[i]);
    }
  }

  double split[] = {3, 0, -2}, off[] = {4, 0};
  CHECK_OK(datamunge_nn_bidiagonal_values_f64(3, split, off, split));
  CHECK_NEAR(split[0], 5, 1e-14);
  CHECK_NEAR(split[1], 2, 1e-14);
  CHECK(split[2] == 0 && !signbit(split[2]));

  const double diagonal[] = {-4, -0.0, 5, -3};
  const double zero[] = {0, 0, 0};
  CHECK_OK(datamunge_nn_bidiagonal_values_f64(4, diagonal, zero, s));
  CHECK(s[0] == 5 && s[1] == 4 && s[2] == 3 && s[3] == 0 && !signbit(s[3]));
  const double zero_diagonal[] = {0, 0, 0, 0};
  const double shifted_diagonal[] = {2, -4, 5};
  CHECK_OK(datamunge_nn_bidiagonal_values_f64(4, zero_diagonal, shifted_diagonal, s));
  CHECK_NEAR(s[0], 5, 1e-14);
  CHECK_NEAR(s[1], 4, 1e-14);
  CHECK_NEAR(s[2], 2, 1e-14);
  CHECK(s[3] == 0);

  const double two[] = {1e150, 1e-150}, one = 1.0;
  CHECK_OK(datamunge_nn_bidiagonal_values_f64(2, two, &one, s));
  CHECK_NEAR(s[0] / two[0], 1.0, 1e-14);
  CHECK_NEAR(s[1] / two[1], 1.0, 1e-14);
  CHECK_OK(datamunge_nn_bidiagonal_values_f64(1, diagonal, NULL, s));
  CHECK(s[0] == 4);
  CHECK_OK(datamunge_nn_bidiagonal_values_f64(0, NULL, NULL, NULL));
  CHECK_STATUS(datamunge_nn_bidiagonal_values_f64(2, d, NULL, s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_bidiagonal_values_f64(INT64_MAX, d, e, s), DATAMUNGE_LENGTH_ERROR);
}

/** @brief Check the shifted secular root and its pole differences against a two-by-two update. */
static void bidiagonal_secular_roots(void) {
  const double poles[] = {0, 2}, z[] = {1, 1};
  double minus[4], plus[4], scratch[4], value[2];
  CHECK_OK(datamunge_nn_bidiagonal_secular_f64(2, 0, 2, poles, z, minus, plus, scratch, value));
  for (int i = 0; i < 2; ++i) {
    const double expected = sqrt(3.0 + (i == 0 ? -sqrt(5.0) : sqrt(5.0)));
    CHECK_NEAR(value[i], expected, 5e-15);
    for (int j = 0; j < 2; ++j) {
      CHECK_NEAR(minus[j + 2 * i], poles[j] - expected, 5e-15);
      CHECK_NEAR(plus[j + 2 * i], poles[j] + expected, 5e-15);
    }
  }
  CHECK_STATUS(datamunge_nn_bidiagonal_secular_f64(2, 2, 3, poles, z, minus, plus, scratch, value),
               DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Exercise rank-one merges and parallel subtree scheduling on an analytic tridiagonal. */
static void tridiagonal_eigenvectors(void) {
  enum { n = 129 };
  static double z[n * n], serial[n * n];
  double d[n], e[n - 1], ds[n];
  const datamunge_nn_TridiagonalOpsF64 ops = {.run = run_reverse};
  for (int j = 0; j < n; ++j) {
    d[j] = ds[j] = 2.0;
    if (j + 1 < n)
      e[j] = j % 2 ? 1.0 : -1.0;
  }
  CHECK_OK(datamunge_nn_tridiagonal_vectors_f64(n, ds, e, serial, 1, NULL));
  CHECK_OK(datamunge_nn_tridiagonal_vectors_f64(n, d, e, z, 8, &ops));
  CHECK(memcmp(d, ds, sizeof d) == 0);
  CHECK(memcmp(z, serial, sizeof z) == 0);

  const double pi = acos(-1.0);
  bool residual = true, orthogonal = true;
  for (int c = 0; c < n; ++c) {
    CHECK_NEAR(d[c], 2.0 - 2.0 * cos((c + 1) * pi / (n + 1)), 7e-14);
    for (int i = 0; i < n; ++i) {
      const double x = z[i + c * n];
      double lhs = 2.0 * x;
      if (i > 0)
        lhs += e[i - 1] * z[i - 1 + c * n];
      if (i + 1 < n)
        lhs += e[i] * z[i + 1 + c * n];
      residual = residual && fabs(lhs - d[c] * x) < 8e-14;
    }
    for (int j = 0; j <= c; ++j) {
      double dot = 0.0;
      for (int i = 0; i < n; ++i)
        dot += z[i + c * n] * z[i + j * n];
      orthogonal = orthogonal && fabs(dot - (c == j ? 1.0 : 0.0)) < 8e-14;
    }
  }
  CHECK(residual);
  CHECK(orthogonal);

  /* The leaf swaps can reorder ties. The complete basis must agree across schedules. */
  memset(e, 0, sizeof e);
  for (int i = 0; i < n; ++i)
    d[i] = ds[i] = i % 2 ? 1.0 : 0.0;
  CHECK_OK(datamunge_nn_tridiagonal_vectors_f64(n, ds, e, serial, 1, NULL));
  CHECK_OK(datamunge_nn_tridiagonal_vectors_f64(n, d, e, z, 8, &ops));
  CHECK(memcmp(d, ds, sizeof d) == 0);
  CHECK(memcmp(z, serial, sizeof z) == 0);
  bool basis = true;
  bool seen[n] = {0};
  const int even = (n + 1) / 2;
  for (int c = 0; c < n; ++c) {
    int row = -1;
    for (int i = 0; i < n; ++i) {
      if (z[i + c * n] == 1.0 && row < 0)
        row = i;
      else
        basis = basis && z[i + c * n] == 0.0;
    }
    const double expected = c < even ? 0.0 : 1.0;
    basis = basis && row >= 0 && !seen[row] && (row % 2) == expected && d[c] == expected;
    if (row >= 0)
      seen[row] = true;
  }
  CHECK(basis);
  double shared[] = {1, 2}, q[4];
  CHECK_OK(datamunge_nn_tridiagonal_vectors_f64(2, shared, shared, q, 1, NULL));
  CHECK_NEAR(shared[0], (3 - sqrt(5.0)) / 2, 1e-14);
  CHECK_NEAR(shared[1], (3 + sqrt(5.0)) / 2, 1e-14);
}

/** @brief Solve a dense symmetric matrix whose upper triangle is intentionally unspecified. */
static void packed_symmetric_eigenvectors(void) {
  enum { n = 97 };
  static double a[n * n], v[n * n];
  double d[n], values_only[n];
  const datamunge_nn_TridiagonalOpsF64 ops = {.run = run_reverse};
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      a[i * n + j] = i >= j ? (i == j ? 4.0 : ((i * 71 + j * 37 + i * j * 11) % 91 - 45) / 111.0)
                            : NAN;
  CHECK_OK(datamunge_nn_eigh_householder_f64(a, d, v, n, 4, &ops));
  CHECK_OK(datamunge_nn_eigh_householder_f64(a, values_only, NULL, n, 4, &ops));
  bool residual = true;
  for (int j = 0; j < n; ++j) {
    CHECK_NEAR(d[j], values_only[j], 1e-12);
    for (int i = 0; i < n; ++i) {
      double sum = 0.0;
      for (int k = 0; k < n; ++k)
        sum += (i >= k ? a[i * n + k] : a[k * n + i]) * v[k * n + j];
      residual = residual && fabs(sum - d[j] * v[i * n + j]) < 2e-13;
    }
  }
  CHECK(residual);
  CHECK_OK(datamunge_nn_eigh_householder_f64(NULL, NULL, NULL, 0, 1, NULL));
  CHECK_STATUS(datamunge_nn_eigh_householder_f64(a, d, v, n, 0, NULL), DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Verify orthonormal columns of a packed square column-major basis. */
static bool orthonormal_basis(const double* q, int n) {
  for (int j = 0; j < n; ++j)
    for (int k = 0; k <= j; ++k) {
      double dot = 0.0;
      for (int i = 0; i < n; ++i)
        dot += q[i + j * n] * q[i + k * n];
      if (!(fabs(dot - (j == k ? 1.0 : 0.0)) < 1e-12))
        return false;
    }
  return true;
}

/** @brief Check rectangular null vectors and secular merges with two execution schedules. */
static void bidiagonal_singular_vectors(void) {
  enum { rows = 61, cap = rows + 1 };
  static double u[rows * rows], v[cap * cap], serial_u[rows * rows], serial_v[cap * cap];
  double original[rows], e[cap - 1], d[rows], serial_d[rows], values[rows];
  const datamunge_nn_TridiagonalOpsF64 ops = {.run = run_reverse};
  for (int extra = 0; extra <= 1; ++extra) {
    const int cols = rows + extra;
    for (int i = 0; i < rows; ++i) {
      d[i] = serial_d[i] = original[i] = (i % 2 ? -1.0 : 1.0) * (1.0 + i / 20.0);
      if (i + 1 < cols)
        e[i] = (i % 3 == 0 ? -0.125 : 0.25);
    }
    CHECK_OK(datamunge_nn_bidiagonal_vectors_f64(rows, extra, serial_d, e, serial_u, serial_v, 1, NULL));
    CHECK_OK(datamunge_nn_bidiagonal_vectors_f64(rows, extra, d, e, u, v, 8, &ops));
    CHECK(memcmp(d, serial_d, sizeof d) == 0);
    CHECK(memcmp(u, serial_u, sizeof u) == 0);
    CHECK(memcmp(v, serial_v, (size_t)(cols * cols) * sizeof *v) == 0);
    CHECK(orthonormal_basis(u, rows));
    CHECK(orthonormal_basis(v, cols));
    bool reconstructs = true, sorted = true;
    for (int i = 0; i < rows; ++i) {
      sorted = sorted && d[i] >= 0 && (i == 0 || d[i] >= d[i - 1]);
      for (int j = 0; j < cols; ++j) {
        double dot = 0.0;
        for (int k = 0; k < rows; ++k)
          dot += u[i + k * rows] * d[k] * v[j + k * cols];
        const double expected = i == j ? original[i] : (j == i + 1 ? e[i] : 0.0);
        reconstructs = reconstructs && fabs(dot - expected) < 3e-13;
      }
    }
    CHECK(sorted);
    CHECK(reconstructs);
    if (!extra) {
      CHECK_OK(datamunge_nn_bidiagonal_values_f64(rows, original, e, values));
      for (int i = 0; i < rows; ++i)
        CHECK_NEAR(values[i], d[rows - i - 1], 1e-13);
    }
  }

  double scalar = 3, off = 4;
  CHECK_OK(datamunge_nn_bidiagonal_vectors_f64(1, true, &scalar, &off, u, v, 1, NULL));
  CHECK_NEAR(scalar, 5, 1e-14);
  CHECK(orthonormal_basis(v, 2));
  CHECK_NEAR(u[0] * scalar * v[0], 3, 1e-14);
  CHECK_NEAR(u[0] * scalar * v[1], 4, 1e-14);
  CHECK_OK(datamunge_nn_bidiagonal_vectors_f64(0, true, NULL, NULL, NULL, v, 1, NULL));
  CHECK(v[0] == 1.0);
  CHECK_STATUS(datamunge_nn_bidiagonal_vectors_f64(3, true, d, NULL, u, v, 1, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Exercise thin and full U and V on both sides of the tall/wide transpose dispatch. */
static void householder_svd_vectors(void) {
  enum { rank = 17, length = 31 };
  double a[rank * length], u[length * length], v[length * length];
  double s[rank], values_only[rank];
  const datamunge_nn_TridiagonalOpsF64 ops = {.run = run_reverse};
  for (int wide = 0; wide <= 1; ++wide) {
    const int m = wide ? rank : length, n = wide ? length : rank;
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        a[i * n + j] = (i == j ? 5 + i / 10.0 : 0.0) + ((i * 97 + j * 71 + i * j * 13) % 113 - 56) / 127.0;
    CHECK_OK(datamunge_nn_svd_householder_f64(a, values_only, NULL, NULL, m, n, false, 4, &ops));
    for (int full = 0; full <= 1; ++full) {
      const int uc = full ? m : rank, vc = full ? n : rank;
      CHECK_OK(datamunge_nn_svd_householder_f64(a, s, u, v, m, n, full, 4, &ops));
      bool reconstructs = true, orthogonal = true;
      for (int i = 0; i < rank; ++i)
        CHECK_NEAR(s[i], values_only[i], 2e-13);
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
          double sum = 0.0;
          for (int k = 0; k < rank; ++k)
            sum += u[i * uc + k] * s[k] * v[j * vc + k];
          reconstructs = reconstructs && fabs(sum - a[i * n + j]) < 1e-12;
        }
      for (int i = 0; i < uc; ++i)
        for (int j = 0; j <= i; ++j) {
          double dot = 0.0;
          for (int k = 0; k < m; ++k)
            dot += u[k * uc + i] * u[k * uc + j];
          orthogonal = orthogonal && fabs(dot - (i == j ? 1.0 : 0.0)) < 1e-12;
        }
      for (int i = 0; i < vc; ++i)
        for (int j = 0; j <= i; ++j) {
          double dot = 0.0;
          for (int k = 0; k < n; ++k)
            dot += v[k * vc + i] * v[k * vc + j];
          orthogonal = orthogonal && fabs(dot - (i == j ? 1.0 : 0.0)) < 1e-12;
        }
      CHECK(reconstructs);
      CHECK(orthogonal);
    }
  }
  CHECK_OK(datamunge_nn_svd_householder_f64(NULL, NULL, NULL, NULL, 0, 4, true, 1, NULL));
  CHECK_STATUS(datamunge_nn_svd_householder_f64(a, s, u, NULL, 3, 3, false, 1, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  transpose_tiles();
  elementary_reflector();
  qr_reconstruction();
  compact_reflectors();
  bidiagonal_reconstruction();
  tridiagonal_reconstruction();
  tridiagonal_iterations();
  bidiagonal_singular_values();
  bidiagonal_secular_roots();
  tridiagonal_eigenvectors();
  packed_symmetric_eigenvectors();
  bidiagonal_singular_vectors();
  householder_svd_vectors();
  return check_finish();
}
