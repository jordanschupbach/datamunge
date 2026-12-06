#include <stdlib.h>

#include "../../../src/datamunge/nn/blas_dispatch.h"
#include "../check.h"

enum { BUFFER_BYTES = 256 * 1024 };
_Alignas(64) static unsigned char panels[BLAS_SLOT_COUNT][BUFFER_BYTES];
static int fail_slot = -1;
static int tasks_called;

/** @brief Provide aligned workspace and simulate allocation failure for one chosen slot. */
static datamunge_status
workspace(datamunge_nn_BlasSlot slot, size_t bytes, void** out, void* userdata) {
  (void)userdata;
  if ((int)slot == fail_slot || bytes > BUFFER_BYTES)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "test panel unavailable");
  *out = panels[slot];
  return DATAMUNGE_OK;
}

/** @brief Visit all tasks in reverse order to exercise independent packing and output tiles. */
static datamunge_status reverse_tasks(
    int64_t                count,
    int64_t                grain,
    datamunge_nn_BlasRange task,
    void*                  data,
    void*                  userdata) {
  (void)grain;
  int* calls = userdata;
  while (count > 0) {
    ++*calls;
    const int64_t end = count--;
    DATAMUNGE_TRY(task(data, count, end));
  }
  return DATAMUNGE_OK;
}

static const datamunge_nn_BlasMemory   memory   = {workspace, NULL, NULL};
static const datamunge_nn_BlasExecutor executor = {reverse_tasks, &tasks_called, 8};

/** @brief Check shared packing, short panels, strides and multi-block accumulations. */
static void products(const datamunge_nn_BlasKernels* kernels) {
  enum { M = 27, N = 33, K = 517, LDA = M + 1, LDB = K + 2, LDC = N + 3 };
  double* a = malloc(K * LDA * sizeof *a);
  double* b = malloc(N * LDB * sizeof *b);
  CHECK(a && b);
  if (!a || !b) {
    free(a);
    free(b);
    return;
  }
  double serial[M * LDC], shared[M * LDC];
  for (int p = 0; p < K; ++p)
    for (int i = 0; i < M; ++i)
      a[p * LDA + i] = (p % 5 - i % 3) / 4.0;
  for (int j = 0; j < N; ++j)
    for (int p = 0; p < K; ++p)
      b[j * LDB + p] = (j % 4 - p % 3) / 8.0;
  for (int i = 0; i < M * LDC; ++i)
    serial[i] = shared[i] = -7.0;

  CHECK_OK(kernels->dgemm(true, true, M, N, K, 0.75, a, LDA, b, LDB, 0.5, serial, LDC, &memory));
  const int previous_count = tasks_called;
  CHECK_OK(kernels->dgemm_mt(
      true, true, M, N, K, 0.75, a, LDA, b, LDB, 0.5, shared, LDC, 8, &executor, &memory));
  CHECK(tasks_called > previous_count);
  CHECK(memcmp(serial, shared, sizeof serial) == 0);
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      double sum = 0.0;
      for (int p = 0; p < K; ++p)
        sum += a[p * LDA + i] * b[j * LDB + p];
      CHECK(serial[i * LDC + j] == 0.75 * sum - 3.5);
    }
    CHECK(serial[i * LDC + N] == -7.0);
  }

  const double hold = serial[0];
  fail_slot         = BLAS_SERIAL_B;
  CHECK_STATUS(
      kernels->dgemm(true, true, M, 1, K, 1, a, LDA, b, LDB, 0, serial, LDC, &memory),
      DATAMUNGE_NO_MEMORY);
  CHECK(serial[0] == hold);
  fail_slot = BLAS_WORKER_A;
  CHECK_STATUS(
      kernels->dgemm_mt(
          true, true, M, N, K, 1, a, LDA, b, LDB, 0, serial, LDC, 8, &executor, &memory),
      DATAMUNGE_NO_MEMORY);
  CHECK(serial[0] == hold);
  fail_slot = -1;

  const float af[] = {1, 2, 3, 4}, bf[] = {3, 4};
  float       cf[] = {NAN, NAN};
  CHECK_OK(kernels->sgemm(false, false, 2, 1, 2, 1, af, 2, bf, 1, 0, cf, 1, &memory));
  CHECK(cf[0] == 11.0f && cf[1] == 25.0f);
  CHECK_OK(kernels->sgemm(false, false, 2, 1, 0, 1, NULL, 2, NULL, 1, -1, cf, 1, NULL));
  CHECK(cf[0] == -11.0f && cf[1] == -25.0f);
  free(a);
  free(b);
}

/** @brief Exercise strided vector arithmetic, fused matrix-vector products and factorization. */
static void vectors(const datamunge_nn_BlasKernels* kernels) {
  const double input[] = {2, 999, 4, 999, 6};
  double       y[]     = {1, -1, 1, -1, 1};
  CHECK(kernels->ddot(3, input + 4, -2, input, 2) == 40.0);
  kernels->daxpy(3, -2, input, 2, y, 2);
  kernels->dscal(3, 0.5, y + 4, -2);
  CHECK(y[0] == -1.5 && y[2] == -3.5 && y[4] == -5.5 && y[1] == -1.0);

  enum { M = 5, N = 19 };
  double a[M * N], x[M], z[N], at[N] = {0}, az[M] = {0}, separate[N];
  for (int i = 0; i < M * N; ++i)
    a[i] = (i % 11 - 5) / 8.0;
  for (int i = 0; i < M; ++i)
    x[i] = i - 2.0;
  for (int j = 0; j < N; ++j)
    z[j] = j % 3 - 1.0;
  kernels->dgemv_pair(M, N, 0.5, a, N, x, z, at, az);
  kernels->dgemv(true, M, N, 0.5, a, N, x, 1, 0.0, separate, 1);
  for (int j = 0; j < N; ++j)
    CHECK(at[j] == separate[j]);
  kernels->dgemv(false, M, N, 0.5, a, N, z, 1, 0.0, separate, 1);
  for (int i = 0; i < M; ++i)
    CHECK(az[i] == separate[i]);

  const double spd[] = {4.0, NAN, 2.0, 2.0};
  double       l[]   = {NAN, NAN, NAN, NAN}, work[28];
  CHECK(kernels->dpotrf_small(2, spd, 2, l, 2, work));
  CHECK(l[0] == 2 && l[2] == 1 && l[3] == 1 && isnan(l[1]));
  double rhs[] = {2.0, 4.0, 6.0, 8.0, 11.0, 14.0};
  kernels->dtrsm_rows(2, 3, l, 2, 1, false, rhs, 3);
  CHECK(rhs[0] == 1 && rhs[1] == 2 && rhs[2] == 3);
  CHECK(rhs[3] == 7 && rhs[4] == 9 && rhs[5] == 11);
}

int main(void) {
  CHECK(datamunge_nn_blas_kernels());
  CHECK(!datamunge_nn_blas_set_isa("missing"));
  CHECK(!datamunge_nn_blas_set_isa(NULL));
  bool baseline_tested = false;
  for (size_t i = 0;; ++i) {
    const char* name = datamunge_nn_blas_isa_name(i);
    if (!name)
      break;
    CHECK(datamunge_nn_blas_set_isa(name));
    const datamunge_nn_BlasKernels* kernels = datamunge_nn_blas_kernels();
    CHECK_STR(name, kernels->name);
    baseline_tested |= strcmp(name, "generic") == 0;
    products(kernels);
    vectors(kernels);
  }
  CHECK(baseline_tested);
  CHECK(datamunge_nn_blas_set_isa("auto"));
  return check_finish();
}
