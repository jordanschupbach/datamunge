/** @file fft_diagnostics_test.c
 *  @brief C tests for direct DFTs, FFT diagnostics, spectra and convolution. */
#include <datamunge/algorithms/fft_diagnostics.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_c128 x[4] = {{1, 0}, {2, 0}, {3, 0}, {4, 0}};
  datamunge_algorithms_c128 X[4], back[4];
  CHECK_OK(datamunge_algorithms_dft_reference(x, 4, false, X));
  CHECK_NEAR(X[0].re, 10, 1e-14);
  CHECK_NEAR(X[1].re, -2, 1e-14);
  CHECK_NEAR(X[1].im, 2, 1e-14);
  CHECK_NEAR(X[2].re, -2, 1e-14);
  CHECK_OK(datamunge_algorithms_dft_reference(X, 4, true, back));
  for (int i = 0; i < 4; ++i) CHECK_NEAR(back[i].re, x[i].re, 1e-14);

  datamunge_algorithms_FftDiagnostics d;
  CHECK_OK(datamunge_algorithms_fft_diagnostics(x, 4, &d));
  CHECK(d.length == 4 && d.max_dft_error < 1e-13 && d.max_inverse_error < 1e-14);
  CHECK_NEAR(d.time_energy, 30, 0);
  CHECK_NEAR(d.frequency_energy_over_n, 30, 1e-12);
  CHECK(d.relative_energy_error < 1e-15);
  CHECK_STATUS(datamunge_algorithms_fft_diagnostics(x, 3, &d), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_algorithms_c128 bad[1] = {{INFINITY, 0}};
  CHECK_STATUS(datamunge_algorithms_dft_reference(bad, 1, false, X), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FFT diagnostics: nonfinite or unrepresentable value");

  /* A unit cosine at bin 2 of 8: one-sided amplitude 1 with a rectangular window. */
  double s[8];
  for (int i = 0; i < 8; ++i) s[i] = cos(2 * 3.141592653589793 * 2 * i / 8);
  datamunge_algorithms_FftSpectrum sp;
  CHECK_OK(datamunge_algorithms_fft_spectrum(s, 8, 8, 0, DATAMUNGE_ALGORITHMS_FFT_WINDOW_RECTANGULAR, &sp));
  CHECK(sp.bins == 5 && sp.bin[4] == 4 && sp.frequency[2] == 2);
  CHECK_NEAR(sp.amplitude[2], 1, 1e-14);
  CHECK_NEAR(sp.mean_square[2], 0.5, 1e-14);
  CHECK_NEAR(sp.amplitude[1], 0, 1e-14);
  datamunge_algorithms_FftSpectrum_clear(&sp);
  CHECK(sp.bin == NULL);
  CHECK_OK(datamunge_algorithms_fft_spectrum(s, 8, 8, 16, DATAMUNGE_ALGORITHMS_FFT_WINDOW_PERIODIC_HANN, &sp));
  CHECK(sp.bins == 9);
  CHECK_NEAR(sp.amplitude[4], 1, 1e-14);
  datamunge_algorithms_FftSpectrum_clear(&sp);
  CHECK_STATUS(datamunge_algorithms_fft_spectrum(s, 8, 8, 12, DATAMUNGE_ALGORITHMS_FFT_WINDOW_RECTANGULAR, &sp),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fft_spectrum: power-of-two length at least the observed length required");
  CHECK_STATUS(datamunge_algorithms_fft_spectrum(s, 1, 8, 0, DATAMUNGE_ALGORITHMS_FFT_WINDOW_PERIODIC_HANN, &sp),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fft_spectrum: Hann requires at least two observations");

  const double a[3] = {1, 2, 3}, b[2] = {1, -1};
  double* c = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_fft_linear_convolution(a, 3, b, 2, &c, &n));
  CHECK(n == 4);
  CHECK_NEAR(c[0], 1, 1e-14);
  CHECK_NEAR(c[1], 1, 1e-14);
  CHECK_NEAR(c[2], 1, 1e-14);
  CHECK_NEAR(c[3], -3, 1e-14);
  datamunge_free(c);
  CHECK_OK(datamunge_algorithms_fft_linear_convolution(a, 0, b, 2, &c, &n));
  CHECK(n == 0 && c == NULL);
  return check_finish();
}
