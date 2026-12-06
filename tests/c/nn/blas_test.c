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

static void level_one(void) {
  const int64_t n = 33017;
  double*       x = malloc((size_t)n * sizeof *x);
  double*       y = malloc((size_t)n * sizeof *y);
  CHECK(x && y);
  if (!x || !y) {
    free(x);
    free(y);
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    x[i] = (i % 37 - 19) / 13.0;
    y[i] = (i % 21 - 7) / 5.0;
  }
  Dispatch                        plan     = {0};
  const datamunge_nn_BlasExecutor executor = {reverse, &plan, 8};
  double                          inline_dot, reversed_dot;
  CHECK_OK(datamunge_nn_ddot(n, x + n - 1, -1, y, 1, &inline_dot, NULL));
  CHECK_OK(datamunge_nn_ddot(n, x + n - 1, -1, y, 1, &reversed_dot, &executor));
  CHECK(inline_dot == reversed_dot);
  CHECK(plan.calls == 1 && plan.ranges == 2);
  CHECK_OK(datamunge_nn_daxpy(n, 2, x, 1, y, 1, &executor));
  CHECK_OK(datamunge_nn_dscal(n, 0.5, y + n - 1, -1, &executor));
  CHECK_NEAR(y[0], (2 * x[0] - 1.4) * 0.5, 1e-14);
  const double tail = ((n - 1) % 21 - 7) / 5.0;
  CHECK_NEAR(y[n - 1], x[n - 1] + tail * 0.5, 1e-14);
  CHECK(plan.calls == 3);

  float small_x[] = {2, 3}, small_y[] = {1, 2}, dot;
  CHECK_OK(datamunge_nn_sdot(2, small_x, 1, small_y, 1, &dot, NULL));
  CHECK(dot == 8);
  CHECK_STATUS(datamunge_nn_sdot(0, NULL, 1, NULL, 1, NULL, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_saxpy(2, 2, small_x, 1, small_y, 1, NULL));
  CHECK(small_y[0] == 5 && small_y[1] == 8);
  CHECK_OK(datamunge_nn_sscal(2, 2, small_x, 1, NULL));
  CHECK(small_x[0] == 4 && small_x[1] == 6);

  plan.fail    = true;
  reversed_dot = -123;
  CHECK_STATUS(datamunge_nn_ddot(n, x, 1, y, 1, &reversed_dot, &executor), DATAMUNGE_RUNTIME_ERROR);
  CHECK(reversed_dot == -123);
  free(x);
  free(y);
}

static void matrix_vector(void) {
  enum { M = 333, N = 401, LDA = N + 5 };
  float* a = malloc(M * LDA * sizeof *a);
  CHECK(a);
  if (!a)
    return;
  float x[N], y[N], z[N];
  for (int i = 0; i < M * LDA; ++i)
    a[i] = (i % 29 - 15) / 11.0f;
  for (int i = 0; i < N; ++i)
    x[i] = (i % 19 - 8) / 17.0f;
  Dispatch                        plan     = {0};
  const datamunge_nn_BlasExecutor executor = {reverse, &plan, 8};
  for (int trans = 0; trans <= 1; ++trans) {
    for (int i = 0; i < N; ++i)
      y[i] = z[i] = NAN;
    CHECK_OK(datamunge_nn_sgemv(trans, M, N, 0.7f, a, LDA, x, 1, 0, y, 1, NULL));
    CHECK_OK(datamunge_nn_sgemv(trans, M, N, 0.7f, a, LDA, x, 1, 0, z, 1, &executor));
    CHECK(memcmp(y, z, sizeof y) == 0);
  }
  CHECK(plan.calls == 2);
  double da[] = {2, 3}, dx[] = {1, 2}, dy[] = {NAN};
  CHECK_OK(datamunge_nn_dgemv(false, 1, 2, 1, da, 2, dx, 1, 0, dy, 1, NULL));
  CHECK(dy[0] == 8);
  free(a);
}

int main(void) {
  CHECK(datamunge_nn_blas_isa_name(0));
  CHECK(datamunge_nn_blas_set_isa("generic"));
  CHECK_STR(datamunge_nn_blas_isa(), "generic");
  CHECK(datamunge_nn_blas_set_isa("auto"));
  level_one();
  matrix_vector();
  return check_finish();
}
