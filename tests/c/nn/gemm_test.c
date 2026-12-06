#include <datamunge/base/alloc.h>
#include <datamunge/nn/blas.h>
#include <stdlib.h>

#include "../check.h"

typedef struct Dispatch {
  int  ranges, calls;
  bool fail;
} Dispatch;

/** @brief Exercise reversed task order and range sizes that differ from the suggested grain. */
static datamunge_status
reverse(int64_t count, int64_t grain, datamunge_nn_BlasRange task, void* data, void* userdata) {
  Dispatch* d = userdata;
  CHECK(grain > 0);
  ++d->calls;
  if (d->fail)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "test executor failure");
  while (count > 0) {
    const int64_t start = count < 3 ? 0 : count - 3;
    ++d->ranges;
    DATAMUNGE_TRY(task(data, start, count));
    count = start;
  }
  return DATAMUNGE_OK;
}

static void product(int64_t m, int64_t n, int64_t k, int dispatches) {
  const int64_t lda = m + 1, ldb = k + 1, ldc = n + 2;
  double*       a = malloc((size_t)k * lda * sizeof *a);
  double*       b = malloc((size_t)n * ldb * sizeof *b);
  double*       c = malloc((size_t)m * ldc * sizeof *c);
  double*       d = malloc((size_t)m * ldc * sizeof *d);
  CHECK(a && b && c && d);
  if (a && b && c && d) {
    for (int64_t i = 0; i < k * lda; ++i)
      a[i] = (i % 29 - 15) / 11.0;
    for (int64_t i = 0; i < n * ldb; ++i)
      b[i] = (i % 19 - 8) / 17.0;
    for (int64_t i = 0; i < m * ldc; ++i)
      c[i] = d[i] = -123.0;
    Dispatch                        plan     = {0};
    const datamunge_nn_BlasExecutor executor = {reverse, &plan, 8};
    CHECK_OK(datamunge_nn_dgemm(true, true, m, n, k, 0.7, a, lda, b, ldb, 0.3, c, ldc, NULL));
    CHECK_OK(datamunge_nn_dgemm(true, true, m, n, k, 0.7, a, lda, b, ldb, 0.3, d, ldc, &executor));
    CHECK(dispatches < 0 ? plan.calls > 0 : plan.calls == dispatches);
    CHECK(memcmp(c, d, (size_t)m * ldc * sizeof *c) == 0);
    for (int64_t row = 0; row < m; row += m > 16 ? m / 8 : 1) {
      for (int64_t col = 0; col < n; col += n > 16 ? n / 8 : 1) {
        double ref = 0;
        for (int64_t depth = 0; depth < k; ++depth)
          ref += a[depth * lda + row] * b[col * ldb + depth];
        CHECK_NEAR(c[row * ldc + col], 0.7 * ref - 36.9, 1e-11);
      }
      CHECK(d[row * ldc + n] == -123.0 && d[row * ldc + n + 1] == -123.0);
    }
  }
  free(a);
  free(b);
  free(c);
  free(d);
}

static void* fail_allocate(size_t size, void* userdata) {
  (void)size;
  (void)userdata;
  return NULL;
}

static void* fail_reallocate(void* pointer, size_t size, void* userdata) {
  (void)pointer;
  return fail_allocate(size, userdata);
}

static void release_unused(void* pointer, void* userdata) {
  (void)pointer;
  (void)userdata;
}

/** @brief Depth scratch allocation fails before reading inputs or modifying output. */
static void allocation_failure(void) {
  const datamunge_allocator fail         = {fail_allocate, fail_reallocate, release_unused, NULL};
  double                    a[17 * 1050] = {0}, b[1050 * 33] = {0}, c[17 * 33] = {0};
  c[0] = 7;
  datamunge_set_allocator(&fail);
  CHECK_STATUS(
      datamunge_nn_dgemm(false, false, 17, 33, 1050, 1, a, 1050, b, 33, 0, c, 33, NULL),
      DATAMUNGE_NO_MEMORY);
  datamunge_set_allocator(NULL);
  CHECK(c[0] == 7);
}

int main(void) {
  product(2000, 9, 32, 1);
  product(48, 512, 24, 1);
  product(17, 33, 1050, 2);
  product(128, 192, 197, -1);
  float a[] = {2}, b[] = {3}, c[] = {NAN};
  CHECK_OK(datamunge_nn_sgemm(false, false, 1, 1, 1, 1, a, 1, b, 1, 0, c, 1, NULL));
  CHECK(c[0] == 6);
  CHECK_OK(datamunge_nn_sgemm(false, false, 1, 1, 0, 1, NULL, 1, NULL, 1, 2, c, 1, NULL));
  CHECK(c[0] == 12);
  allocation_failure();
  return check_finish();
}
