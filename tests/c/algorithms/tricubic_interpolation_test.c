/** @file tricubic_interpolation_test.c
 *  @brief C tests for tricubic interpolation. */
#include <datamunge/algorithms/tricubic_interpolation.h>
#include "../check.h"

int main(void) {
  const double axis[2] = {0, 1};
  double v[8];
  for (int i = 0; i < 8; ++i) v[i] = 3;
  size_t idx[DATAMUNGE_ALGORITHMS_TRICUBIC_SAMPLES];
  double w[DATAMUNGE_ALGORITHMS_TRICUBIC_SAMPLES];
  double value = 0;
  CHECK_OK(datamunge_algorithms_tricubic_work(axis, 2, axis, 2, axis, 2, v, 8, .5, .5, .5, idx, w, &value));
  CHECK_NEAR(value, 3, 1e-14);
  double sum = 0;
  for (int k = 0; k < 64; ++k) {
    sum += w[k];
    CHECK(idx[k] < 8);
  }
  CHECK_NEAR(sum, 1, 1e-14);

  /* a trilinear field is reproduced at interior queries of a 5^3 grid */
  double ax[5], vol[125];
  for (int i = 0; i < 5; ++i) ax[i] = 2 * i;
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 5; ++j)
      for (int k = 0; k < 5; ++k) vol[(i * 5 + j) * 5 + k] = ax[i] + 2 * ax[j] - ax[k];
  CHECK_OK(datamunge_algorithms_tricubic_work(ax, 5, ax, 5, ax, 5, vol, 125, 3.3, 4.1, 3.9, NULL, NULL, &value));
  CHECK_NEAR(value, 3.3 + 8.2 - 3.9, 1e-12);

  CHECK_STATUS(datamunge_algorithms_tricubic_work(axis, 2, axis, 2, axis, 2, v, 7, .5, .5, .5, NULL, NULL, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tricubic: volume shape");
  CHECK_STATUS(datamunge_algorithms_tricubic_work(axis, 2, axis, 2, axis, 2, v, 8, 2, .5, .5, NULL, NULL, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tricubic: query outside volume");
  CHECK_STATUS(datamunge_algorithms_tricubic_work(axis, 1, axis, 2, axis, 2, v, 4, .5, .5, .5, NULL, NULL, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tricubic: axis size");
  v[3] = 1e308;
  v[4] = -1e308;
  CHECK_STATUS(datamunge_algorithms_tricubic_work(axis, 2, axis, 2, axis, 2, v, 8, .5, .5, .5, NULL, NULL, &value),
               DATAMUNGE_OK);

  double x[101], truth[101], cubic[101], linear[101];
  CHECK_OK(datamunge_algorithms_tricubic_example(x, truth, cubic, linear));
  CHECK_NEAR(x[0], -2.5, 1e-15);
  CHECK_NEAR(x[100], 2.5, 1e-12);
  double ec = 0, el = 0;
  for (int p = 0; p < 101; ++p) {
    ec = fmax(ec, fabs(cubic[p] - truth[p]));
    el = fmax(el, fabs(linear[p] - truth[p]));
  }
  CHECK(ec < el);
  return check_finish();
}
