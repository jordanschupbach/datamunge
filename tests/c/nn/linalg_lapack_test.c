#include "../../../src/datamunge/nn/linalg_lapack.h"

#include "../check.h"

#if defined(DATAMUNGE_HAVE_LAPACK)
#include <datamunge/base/alloc.h>
#include <stdlib.h>

/** @brief Check both matrix orientations and both output sizes for QR and SVD. */
static void test_rectangular(void) {
  const double a[] = {1, 3, 2, 4, 1, -3};
  for (int64_t m = 2; m <= 3; ++m) {
    const int64_t n = 5 - m;
    for (int full = 0; full <= 1; ++full) {
      const int64_t uc = full ? m : 2, vc = full ? n : 2;
      double        q[9], r[9], s[2], u[9], v[9];
      bool          done = false;
      CHECK_OK(datamunge_nn_lapack_qr(a, q, r, m, n, full, &done));
      CHECK(done);
      CHECK_OK(datamunge_nn_lapack_svd(a, s, u, v, m, n, full, &done));
      CHECK(done && s[0] >= s[1] && s[1] > 0.0);
      for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j) {
          double qr = 0.0, svd = 0.0;
          for (int64_t k = 0; k < uc; ++k)
            qr += q[i * uc + k] * r[k * n + j];
          for (int64_t k = 0; k < 2; ++k)
            svd += u[i * uc + k] * s[k] * v[j * vc + k];
          CHECK(fabs(qr - a[i * n + j]) < 1e-13);
          CHECK(fabs(svd - a[i * n + j]) < 1e-13);
        }
      double values[2];
      CHECK_OK(datamunge_nn_lapack_svd(a, values, NULL, NULL, m, n, full, &done));
      CHECK(done && fabs(values[0] - s[0]) < 1e-13 && fabs(values[1] - s[1]) < 1e-13);
    }
  }
}

/** @brief Verify lower-triangle conventions and real GEEV layout. */
static void test_spectral(void) {
  const double spd[] = {2, NAN, 1, 2};
  double       values[2], vectors[4], lower[4];
  bool         done = false;
  CHECK(datamunge_nn_lapack_cholesky(spd, lower, 2));
  CHECK(fabs(lower[0] * lower[0] - 2.0) < 1e-14 && lower[1] == 0.0);
  CHECK(fabs(lower[0] * lower[2] - 1.0) < 1e-14);
  CHECK_OK(datamunge_nn_lapack_eigh(spd, values, vectors, 2, &done));
  CHECK(done && fabs(values[0] - 1.0) < 1e-14 && fabs(values[1] - 3.0) < 1e-14);
  for (int j = 0; j < 2; ++j)
    CHECK(fabs(2 * vectors[j] + vectors[2 + j] - values[j] * vectors[j]) < 1e-14);
  const double a[] = {0, -2, 2, 0};
  double       imag[2];
  CHECK_OK(datamunge_nn_lapack_eig(a, values, imag, vectors, 2, &done));
  CHECK(done && fabs(values[0]) < 1e-14 && fabs(values[1]) < 1e-14);
  CHECK(fabs(imag[0] - 2.0) < 1e-14 && fabs(imag[1] + 2.0) < 1e-14);
  CHECK(fabs(vectors[0] + vectors[3]) < 1e-14 && fabs(vectors[1] - vectors[2]) < 1e-14);
}

/** @brief Verify pivoting, adjoint solves, reuse and singular results. */
static void test_lu(void) {
  const double           a[] = {0, 2, 3, 4}, b[] = {4, 8, 11, 22}, bt[] = {6, 12, 10, 20};
  double                 x[4], scratch[4];
  datamunge_nn_LapackLu* factors = NULL;
  CHECK_OK(datamunge_nn_lapack_lu(a, 2, &factors));
  CHECK(factors != NULL);
  CHECK(datamunge_nn_lapack_lu_apply(factors, b, x, scratch, 2, false));
  CHECK(x[0] == 1 && x[1] == 2 && x[2] == 2 && x[3] == 4);
  CHECK(datamunge_nn_lapack_lu_apply(factors, bt, x, scratch, 2, true));
  CHECK(x[0] == 1 && x[1] == 2 && x[2] == 2 && x[3] == 4);
  datamunge_nn_lapack_lu_free(factors);

  const double singular[] = {1, 2, 2, 4};
  bool         done       = true;
  CHECK_OK(datamunge_nn_lapack_solve(singular, b, x, 2, 2, false, &done));
  CHECK(!done);
  double sign, logabs, det;
  CHECK_OK(datamunge_nn_lapack_determinant(singular, 2, &sign, &logabs, &det));
  CHECK(sign == 0 && det == 0 && logabs == -INFINITY);
  CHECK_OK(datamunge_nn_lapack_determinant(a, 2, &sign, &logabs, &det));
  CHECK(sign == -1 && det == -6 && fabs(logabs - log(6.0)) < 1e-14);
#if !defined(__APPLE__)
  const double lower[] = {2, NAN, 1, 3};
  const double rhs[]   = {2, 4, 7, 11};
  datamunge_nn_lapack_trsm(lower, rhs, x, 2, 2, true, false);
  CHECK(x[0] == 1 && x[1] == 2 && x[2] == 2 && x[3] == 3);
#endif
}

/** @brief Allocations allowed before a synthetic failure, and live allocations. */
typedef struct AllocationCheck {
  unsigned remaining, live;
} AllocationCheck;

static void* allocate(size_t size, void* data) {
  AllocationCheck* counts = data;
  if (!counts->remaining)
    return NULL;
  --counts->remaining;
  void* p = malloc(size);
  if (p)
    ++counts->live;
  return p;
}

static void* reallocate(void* p, size_t size, void* data) {
  (void)data;
  return realloc(p, size);
}

static void release(void* p, void* data) {
  AllocationCheck* counts = data;
  --counts->live;
  free(p);
}

/** @brief Fail each allocation in the SVD driver and check its cleanup. */
static void test_allocation_failure(void) {
  const double a[] = {1, 2, 3, 4, 5, 6};
  for (unsigned allowed = 0; allowed <= 4; ++allowed) {
    AllocationCheck     counts    = {allowed, 0};
    datamunge_allocator allocator = {allocate, reallocate, release, &counts};
    bool                done      = false;
    double              s[2], u[4], v[9];
    datamunge_set_allocator(&allocator);
    const datamunge_status status = datamunge_nn_lapack_svd(a, s, u, v, 2, 3, true, &done);
    datamunge_set_allocator(NULL);
    CHECK(counts.live == 0);
    CHECK(status == (allowed == 4 ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY));
    CHECK(done == (allowed == 4));
  }
}
#endif

int main(void) {
  CHECK(datamunge_nn_linalg_backend_get() == DATAMUNGE_NN_LINALG_AUTO);
  CHECK(!datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_EIG, 0));
  datamunge_nn_linalg_backend_set(DATAMUNGE_NN_LINALG_BUILTIN);
  CHECK(!datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_EIG, 10));
  datamunge_nn_linalg_backend_set(DATAMUNGE_NN_LINALG_LAPACK);
  CHECK(datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_EIG, 10) == datamunge_nn_lapack_available());
  datamunge_nn_linalg_backend_set(DATAMUNGE_NN_LINALG_AUTO);
#if defined(DATAMUNGE_HAVE_LAPACK)
  CHECK(datamunge_nn_lapack_available());
  test_rectangular();
  test_spectral();
  test_lu();
  test_allocation_failure();
#else
  CHECK(!datamunge_nn_lapack_available());
#endif
  return check_finish();
}
