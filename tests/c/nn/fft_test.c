/** @file fft_test.c
 *  @brief Native Stockham and Bluestein transforms, real adjoints and cache behavior. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/fft.h>
#include <datamunge/nn/parallel.h>
#include <stdlib.h>

#include "../check.h"

/** @brief Number of successful allocations before a single-threaded failure injection. */
static int allocations_left = -1;

static void* test_alloc(size_t bytes, void* unused) {
  (void)unused;
  if (allocations_left == 0)
    return NULL;
  if (allocations_left > 0)
    --allocations_left;
  return malloc(bytes);
}

static void* test_realloc(void* p, size_t bytes, void* unused) {
  (void)unused;
  return realloc(p, bytes);
}

static void test_free(void* p, void* unused) {
  (void)unused;
  free(p);
}

/** @brief Compare both signs of the raw DFT with an independent direct sum. */
static void verify_raw(int64_t n, bool inverse) {
  double data[2 * 218], input[2 * 218];
  for (int64_t j = 0; j < n; ++j) {
    input[2 * j]     = sin(0.13 * (double)j);
    input[2 * j + 1] = cos(0.32 * (double)j);
  }
  memcpy(data, input, (size_t)(2 * n) * sizeof(double));
  CHECK_OK(datamunge_nn_fft_inplace(data, n, inverse));
  const double sign = inverse ? 1.0 : -1.0;
  for (int64_t k = 0; k < n; ++k) {
    double re = 0, im = 0;
    for (int64_t j = 0; j < n; ++j) {
      const double angle = sign * 6.28318530717958647692 * (double)(j * k % n) / (double)n;
      re += input[2 * j] * cos(angle) - input[2 * j + 1] * sin(angle);
      im += input[2 * j] * sin(angle) + input[2 * j + 1] * cos(angle);
    }
    CHECK_NEAR(data[2 * k], re, 1e-10);
    CHECK_NEAR(data[2 * k + 1], im, 1e-10);
  }
}

/** @brief Stress plan eviction and concurrent use with lengths from multiple algorithms. */
static datamunge_status check_cache_range(void* unused, int64_t lo, int64_t hi) {
  (void)unused;
  for (int64_t i = lo; i < hi; ++i) {
    const int64_t n             = 2 + (i * 83 % 223);
    double        data[2 * 225] = {1.0};
    DATAMUNGE_TRY(datamunge_nn_fft_inplace(data, n, false));
    for (int64_t k = 0; k < n; ++k) {
      if (fabs(data[2 * k] - 1.0) > 1e-12 || fabs(data[2 * k + 1]) > 1e-12)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "FFT plan changed while in use");
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Test even packed and odd real DFTs, ignored imaginary endpoints, and adjointness. */
static void verify_real(int64_t n) {
  const int64_t m = n / 2 + 1;
  float         x[20], re[12], im[12], back[20];
  for (int64_t j = 0; j < 2 * n; ++j)
    x[j] = (float)((j % 7) - 3);
  CHECK_OK(datamunge_nn_rdft_rows(DATAMUNGE_NN_FLOAT32, x, re, im, 2, n));
  for (int64_t r = 0; r < 2; ++r) {
    CHECK_NEAR(im[r * m], 0, 1e-6);
    im[r * m] = NAN;
    if (n % 2 == 0) {
      CHECK_NEAR(im[r * m + n / 2], 0, 1e-6);
      im[r * m + n / 2] = NAN;
    }
    for (int64_t k = 0; k < m; ++k) {
      double sum = 0;
      for (int64_t j = 0; j < n; ++j)
        sum += x[r * n + j] * cos(6.28318530717958647692 * (double)(j * k % n) / (double)n);
      CHECK_NEAR(re[r * m + k], sum, 1e-6);
    }
  }
  CHECK_OK(datamunge_nn_rdft_adjoint_rows(DATAMUNGE_NN_FLOAT32, re, im, back, 2, n));
  double lhs = 0, rhs = 0;
  for (int64_t j = 0; j < 2 * n; ++j)
    lhs += (double)x[j] * back[j];
  for (int64_t r = 0; r < 2; ++r)
    for (int64_t k = 0; k < m; ++k) {
      rhs += (double)re[r * m + k] * re[r * m + k];
      if (k != 0 && (n % 2 || k != n / 2))
        rhs += (double)im[r * m + k] * im[r * m + k];
    }
  CHECK_NEAR(lhs, rhs, 5e-5);
}

int main(void) {
  const datamunge_allocator allocator = {test_alloc, test_realloc, test_free, NULL};
  datamunge_set_allocator(&allocator);

  double re[] = {3, 2, 12, 4}, im[] = {0, 0, 1, 3}, out_re[4], out_im[4];
  CHECK_OK(datamunge_nn_dft_rows(DATAMUNGE_NN_FLOAT64, re, im, out_re, out_im, 2, 2, false));
  CHECK(memcmp(out_re, (double[]){5, 1, 16, 8}, sizeof out_re) == 0);
  CHECK(out_im[0] == 0 && out_im[1] == 0 && out_im[2] == 4 && out_im[3] == -2);
  CHECK_OK(datamunge_nn_dft_rows(DATAMUNGE_NN_FLOAT64, NULL, NULL, NULL, NULL, 1, 0, false));
  CHECK_STATUS(
      datamunge_nn_rdft_rows(DATAMUNGE_NN_INT32, re, out_re, out_im, 1, 2),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_rdft_rows(DATAMUNGE_NN_FLOAT64, re, out_re, out_im, 1, 0),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_rdft_rows(DATAMUNGE_NN_FLOAT64, re, out_re, out_im, INT64_MAX, 2),
      DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_fft_inplace(re, INT64_MAX, false), DATAMUNGE_OVERFLOW);

  double bluestein[2 * 257] = {1};
  for (int fail_after = 0; fail_after < 7; ++fail_after) {
    allocations_left = fail_after;
    CHECK_STATUS(datamunge_nn_fft_inplace(bluestein, 257, false), DATAMUNGE_NO_MEMORY);
    CHECK(bluestein[0] == 1 && bluestein[2] == 0);
  }
  allocations_left = -1;
  CHECK_OK(datamunge_nn_fft_inplace(bluestein, 257, false));
  CHECK_NEAR(bluestein[2], 1, 1e-12);

  const int64_t lengths[] = {1, 2, 3, 4, 5, 12, 21, 103, 107, 218};
  for (size_t i = 0; i < sizeof lengths / sizeof lengths[0]; ++i) {
    verify_raw(lengths[i], false);
    verify_raw(lengths[i], true);
  }
  verify_real(1);
  verify_real(7);
  verify_real(10);
  CHECK_OK(datamunge_nn_set_num_threads(4));
  CHECK_OK(datamunge_nn_parallel_for(0, 512, 1, check_cache_range, NULL));

  double f[5];
  CHECK_OK(datamunge_nn_fft_frequencies(4, 1, false, f));
  CHECK(memcmp(f, (double[]){0, 0.25, -0.5, -0.25}, 4 * sizeof(double)) == 0);
  CHECK_OK(datamunge_nn_fft_frequencies(5, 1, true, f));
  CHECK(memcmp(f, (double[]){0, 0.2, 0.4}, 3 * sizeof(double)) == 0);
  CHECK_OK(datamunge_nn_irfft_weights(4, f));
  CHECK(memcmp(f, (double[]){0.25, 0.5, 0.25}, 3 * sizeof(double)) == 0);
  int64_t power;
  CHECK_OK(datamunge_nn_next_power_of_two(7, &power));
  CHECK(power == 8);
  CHECK_STATUS(datamunge_nn_next_power_of_two(INT64_MAX, &power), DATAMUNGE_OVERFLOW);
  CHECK(power == 8);
  return check_finish();
}
