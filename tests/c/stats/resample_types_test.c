/* C tests for datamunge/stats/resample_types.h (callback signatures). */
#include <datamunge/stats/resample_types.h>

#include "../check.h"

static datamunge_status mean(const double* x, size_t n, double* out, void* userdata) {
  (void)userdata;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mean of nothing");
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += x[i];
  *out = s / (double)n;
  return DATAMUNGE_OK;
}

static datamunge_status half_square(const double* a, size_t m, double* out, void* userdata) {
  *(int*)userdata += 1;
  if (m != 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "degree 2");
  *out = (a[0] - a[1]) * (a[0] - a[1]) / 2;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_stats_SampleStatistic s = mean;
  datamunge_stats_SymmetricKernel k = half_square;
  const double x[] = {1, 2, 3, 6};
  double v = 0;
  CHECK_OK(s(x, 4, &v, NULL));
  CHECK(v == 3.0);
  CHECK_STATUS(s(x, 0, &v, NULL), DATAMUNGE_INVALID_ARGUMENT);
  /* Sample variance as the U-statistic of h(a, b) = (a - b)^2 / 2. */
  int calls = 0;
  double sum = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = i + 1; j < 4; ++j) {
      const double pair[2] = {x[i], x[j]};
      CHECK_OK(k(pair, 2, &v, &calls));
      sum += v;
    }
  CHECK(calls == 6);
  CHECK_NEAR(sum / 6, 14.0 / 3.0, 1e-15);
  return check_finish();
}
