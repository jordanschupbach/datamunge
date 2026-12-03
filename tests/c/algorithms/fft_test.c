/** @file fft_test.c
 *  @brief C tests for datamunge/algorithms/fft.h. */
#include <datamunge/algorithms/fft.h>
#include <math.h>

#include "../check.h"

typedef datamunge_algorithms_c128 c128;

int main(void) {
  CHECK(datamunge_algorithms_is_power_of_two(8) && !datamunge_algorithms_is_power_of_two(0) &&
        !datamunge_algorithms_is_power_of_two(6));
  c128 x[4] = {{1, 0}, {2, 0}, {3, 0}, {4, 0}};
  CHECK_OK(datamunge_algorithms_fft(x, 4, false));
  CHECK_NEAR(x[0].re, 10, 1e-12);
  CHECK_NEAR(x[1].re, -2, 1e-12);
  CHECK_NEAR(x[1].im, 2, 1e-12);
  CHECK_NEAR(x[2].re, -2, 1e-12);
  CHECK_OK(datamunge_algorithms_fft(x, 4, true));
  for (int i = 0; i < 4; ++i) CHECK_NEAR(x[i].re, i + 1, 1e-12);
  CHECK_STATUS(datamunge_algorithms_fft(x, 3, false), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fft: length must be a power of two");
  CHECK_OK(datamunge_algorithms_fft(NULL, 0, false));

  const double r[4] = {1, 0, -1, 0};
  c128 out[4];
  CHECK_OK(datamunge_algorithms_fft_real(r, 4, out));
  CHECK_NEAR(out[1].re, 2, 1e-12);
  CHECK_NEAR(out[3].re, 2, 1e-12);
  CHECK_STATUS(datamunge_algorithms_fft_real(r, 3, out), DATAMUNGE_INVALID_ARGUMENT);

  c128 y[3] = {{1, 0}, {2, 0}, {3, 0}};
  CHECK_OK(datamunge_algorithms_dft_any_length(y, 3, false));
  CHECK_NEAR(y[0].re, 6, 1e-12);
  CHECK_NEAR(y[1].re, -1.5, 1e-12);
  CHECK_NEAR(y[1].im, sqrt(3.0) / 2, 1e-12);
  CHECK_OK(datamunge_algorithms_dft_any_length(y, 3, true));
  for (int i = 0; i < 3; ++i) {
    CHECK_NEAR(y[i].re, i + 1, 1e-12);
    CHECK_NEAR(y[i].im, 0, 1e-12);
  }
  /* Parseval on a length-7 random-ish signal. */
  c128 z[7];
  double e = 0, f = 0;
  for (int i = 0; i < 7; ++i) {
    z[i].re = sin(i * 1.3);
    z[i].im = cos(i * 0.7);
    e += z[i].re * z[i].re + z[i].im * z[i].im;
  }
  CHECK_OK(datamunge_algorithms_dft_any_length(z, 7, false));
  for (int i = 0; i < 7; ++i) f += z[i].re * z[i].re + z[i].im * z[i].im;
  CHECK_NEAR(f / 7, e, 1e-12);
  return check_finish();
}
