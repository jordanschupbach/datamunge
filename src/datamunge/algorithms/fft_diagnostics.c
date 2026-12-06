/** @file fft_diagnostics.c
 *  @brief Direct DFT, FFT diagnostics, one-sided spectra and FFT convolution. */
#include <datamunge/algorithms/fft_diagnostics.h>

#include <datamunge/base/alloc.h>

#include "../base/platform/complex.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

static const long double PI_L = 3.141592653589793238462643383279502884L;
static const double PI = 3.141592653589793;

static datamunge_status finite_value(long double x, double* out) {
  const double result = (double)x;
  if (!isfinite(result))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FFT diagnostics: nonfinite or unrepresentable value");
  if (out) *out = result;
  return DATAMUNGE_OK;
}

static datamunge_status check_complex(const datamunge_algorithms_c128* x, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    DATAMUNGE_TRY(finite_value(x[i].re, NULL));
    DATAMUNGE_TRY(finite_value(x[i].im, NULL));
  }
  return DATAMUNGE_OK;
}

static long double square_magnitude(datamunge_algorithms_c128 x) {
  return (long double)x.re * x.re + (long double)x.im * x.im;
}

static long double maxl_(long double a, long double b) { return a < b ? b : a; }

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "FFT diagnostics: out of memory"); }

datamunge_status datamunge_algorithms_dft_reference(const datamunge_algorithms_c128* x, size_t n, bool inverse,
                                                    datamunge_algorithms_c128* out) {
  DATAMUNGE_TRY(check_complex(x, n));
  for (size_t k = 0; k < n; ++k) {
    datamunge_complex_long sum = datamunge_complex_long_make(0.L, 0.L);
    for (size_t t = 0; t < n; ++t) {
      const long double angle = (inverse ? 2.L : -2.L) * PI_L * (long double)k * (long double)t / (long double)n;
      const datamunge_complex_long a = datamunge_complex_long_make(x[t].re, x[t].im);
      const datamunge_complex_long b = datamunge_complex_long_make(cosl(angle), sinl(angle));
      sum = datamunge_complex_long_add(sum, datamunge_complex_long_mul(a, b));
    }
    if (inverse) sum = datamunge_complex_long_div_real(sum, (long double)n);
    DATAMUNGE_TRY(finite_value(datamunge_complex_long_re(sum), &out[k].re));
    DATAMUNGE_TRY(finite_value(datamunge_complex_long_im(sum), &out[k].im));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fft_diagnostics(const datamunge_algorithms_c128* x, size_t n,
                                                      datamunge_algorithms_FftDiagnostics* out) {
  DATAMUNGE_TRY(check_complex(x, n));
  datamunge_algorithms_c128* transformed = (datamunge_algorithms_c128*)datamunge_calloc(n ? n : 1, sizeof *transformed);
  datamunge_algorithms_c128* direct = (datamunge_algorithms_c128*)datamunge_calloc(n ? n : 1, sizeof *direct);
  datamunge_algorithms_c128* restored = (datamunge_algorithms_c128*)datamunge_calloc(n ? n : 1, sizeof *restored);
  datamunge_status s = DATAMUNGE_OK;
  if (!transformed || !direct || !restored) {
    s = oom();
    goto done;
  }
  if (n) memcpy(transformed, x, n * sizeof *x);
  if ((s = datamunge_algorithms_fft(transformed, n, false)) != DATAMUNGE_OK) goto done;
  if ((s = datamunge_algorithms_dft_reference(x, n, false, direct)) != DATAMUNGE_OK) goto done;
  if (n) memcpy(restored, transformed, n * sizeof *x);
  if ((s = datamunge_algorithms_fft(restored, n, true)) != DATAMUNGE_OK) goto done;
  if ((s = check_complex(transformed, n)) != DATAMUNGE_OK) goto done;
  if ((s = check_complex(restored, n)) != DATAMUNGE_OK) goto done;
  {
    long double time = 0, frequency = 0, error = 0, inverse_error = 0, largest = 0, input_largest = 0;
    for (size_t i = 0; i < n; ++i) {
      time += square_magnitude(x[i]);
      frequency += square_magnitude(transformed[i]);
      error = maxl_(error, hypotl((long double)transformed[i].re - direct[i].re,
                                            (long double)transformed[i].im - direct[i].im));
      inverse_error = maxl_(inverse_error, hypotl((long double)restored[i].re - x[i].re,
                                            (long double)restored[i].im - x[i].im));
      largest = maxl_(largest, sqrtl(square_magnitude(direct[i])));
      input_largest = maxl_(input_largest, sqrtl(square_magnitude(x[i])));
    }
    if (n) frequency /= (long double)n;
    const long double energy_scale = maxl_(time, frequency);
    datamunge_algorithms_FftDiagnostics d;
    d.length = (double)n;
    if ((s = finite_value(error, &d.max_dft_error)) != DATAMUNGE_OK ||
        (s = finite_value(largest != 0 ? error / largest : 0, &d.relative_dft_error)) != DATAMUNGE_OK ||
        (s = finite_value(inverse_error, &d.max_inverse_error)) != DATAMUNGE_OK ||
        (s = finite_value(input_largest != 0 ? inverse_error / input_largest : 0, &d.relative_inverse_error)) !=
            DATAMUNGE_OK ||
        (s = finite_value(time, &d.time_energy)) != DATAMUNGE_OK ||
        (s = finite_value(frequency, &d.frequency_energy_over_n)) != DATAMUNGE_OK ||
        (s = finite_value(energy_scale != 0 ? fabsl(time - frequency) / energy_scale : 0, &d.relative_energy_error)) !=
            DATAMUNGE_OK)
      goto done;
    *out = d;
  }
done:
  datamunge_free(transformed);
  datamunge_free(direct);
  datamunge_free(restored);
  return s;
}

void datamunge_algorithms_FftSpectrum_clear(datamunge_algorithms_FftSpectrum* s) {
  if (!s) return;
  datamunge_free(s->bin);
  datamunge_free(s->frequency);
  datamunge_free(s->real);
  datamunge_free(s->imaginary);
  datamunge_free(s->magnitude);
  datamunge_free(s->amplitude);
  datamunge_free(s->mean_square);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_algorithms_fft_spectrum(const double* x, size_t size, double fs, size_t n,
                                                   datamunge_algorithms_FftWindow window,
                                                   datamunge_algorithms_FftSpectrum* out) {
  if (size == 0 || !isfinite(fs) || fs <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fft_spectrum: nonempty samples and positive finite rate required");
  if (n == 0) n = size;
  if (n < size || !datamunge_algorithms_is_power_of_two(n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fft_spectrum: power-of-two length at least the observed length required");
  if (window != DATAMUNGE_ALGORITHMS_FFT_WINDOW_RECTANGULAR && window != DATAMUNGE_ALGORITHMS_FFT_WINDOW_PERIODIC_HANN)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fft_spectrum: invalid window");
  if (window == DATAMUNGE_ALGORITHMS_FFT_WINDOW_PERIODIC_HANN && size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fft_spectrum: Hann requires at least two observations");
  datamunge_status s = DATAMUNGE_OK;
  datamunge_algorithms_FftSpectrum r;
  memset(&r, 0, sizeof r);
  double* w = (double*)datamunge_calloc(size, sizeof(double));
  double* padded = (double*)datamunge_calloc(n, sizeof(double));
  datamunge_algorithms_c128* transformed = (datamunge_algorithms_c128*)datamunge_calloc(n, sizeof *transformed);
  if (!w || !padded || !transformed) {
    s = oom();
    goto done;
  }
  for (size_t i = 0; i < size; ++i)
    w[i] = window == DATAMUNGE_ALGORITHMS_FFT_WINDOW_PERIODIC_HANN ? .5 - .5 * cos(2 * PI * (double)i / (double)size)
                                                                     : 1;
  long double sum = 0, squares = 0;
  for (size_t i = 0; i < size; ++i) {
    if ((s = finite_value(x[i], NULL)) != DATAMUNGE_OK) goto done;
    if ((s = finite_value((long double)x[i] * w[i], &padded[i])) != DATAMUNGE_OK) goto done;
    sum += w[i];
    squares += (long double)w[i] * w[i];
  }
  if ((s = datamunge_algorithms_fft_real(padded, n, transformed)) != DATAMUNGE_OK) goto done;
  if ((s = check_complex(transformed, n)) != DATAMUNGE_OK) goto done;
  {
    const size_t bins = n / 2 + 1;
    r.bins = bins;
    r.bin = (double*)datamunge_calloc(bins, sizeof(double));
    r.frequency = (double*)datamunge_calloc(bins, sizeof(double));
    r.real = (double*)datamunge_calloc(bins, sizeof(double));
    r.imaginary = (double*)datamunge_calloc(bins, sizeof(double));
    r.magnitude = (double*)datamunge_calloc(bins, sizeof(double));
    r.amplitude = (double*)datamunge_calloc(bins, sizeof(double));
    r.mean_square = (double*)datamunge_calloc(bins, sizeof(double));
    if (!r.bin || !r.frequency || !r.real || !r.imaginary || !r.magnitude || !r.amplitude || !r.mean_square) {
      s = oom();
      goto done;
    }
    for (size_t k = 0; k < bins; ++k) {
      const long double a = (k == 0 || (n > 1 && k == n / 2)) ? 1 : 2;
      const long double magnitude = sqrtl(square_magnitude(transformed[k]));
      r.bin[k] = (double)k;
      if ((s = finite_value((long double)k / (long double)n * fs, &r.frequency[k])) != DATAMUNGE_OK) goto done;
      r.real[k] = transformed[k].re;
      r.imaginary[k] = transformed[k].im;
      if ((s = finite_value(magnitude, &r.magnitude[k])) != DATAMUNGE_OK ||
          (s = finite_value(a * magnitude / sum, &r.amplitude[k])) != DATAMUNGE_OK ||
          (s = finite_value(a * square_magnitude(transformed[k]) / ((long double)n * squares), &r.mean_square[k])) !=
              DATAMUNGE_OK)
        goto done;
    }
  }
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_algorithms_FftSpectrum_clear(&r);
  datamunge_free(w);
  datamunge_free(padded);
  datamunge_free(transformed);
  return s;
}

datamunge_status datamunge_algorithms_fft_linear_convolution(const double* a, size_t na, const double* b, size_t nb,
                                                             double** out, size_t* count) {
  *out = NULL;
  *count = 0;
  if (na == 0 || nb == 0) return DATAMUNGE_OK;
  if (na > SIZE_MAX - nb + 1) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FFT convolution length overflow");
  const size_t length = na + nb - 1;
  size_t n = 1;
  while (n < length) {
    if (n > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FFT padded length overflow");
    n *= 2;
  }
  datamunge_status s = DATAMUNGE_OK;
  double* x = (double*)datamunge_calloc(n, sizeof(double));
  double* y = (double*)datamunge_calloc(n, sizeof(double));
  datamunge_algorithms_c128* X = (datamunge_algorithms_c128*)datamunge_calloc(n, sizeof *X);
  datamunge_algorithms_c128* Y = (datamunge_algorithms_c128*)datamunge_calloc(n, sizeof *Y);
  double* result = NULL;
  if (!x || !y || !X || !Y) {
    s = oom();
    goto done;
  }
  for (size_t i = 0; i < na; ++i)
    if ((s = finite_value(a[i], &x[i])) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < nb; ++i)
    if ((s = finite_value(b[i], &y[i])) != DATAMUNGE_OK) goto done;
  if ((s = datamunge_algorithms_fft_real(x, n, X)) != DATAMUNGE_OK) goto done;
  if ((s = datamunge_algorithms_fft_real(y, n, Y)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_complex p = datamunge_complex_mul(
        datamunge_complex_make(X[i].re, X[i].im), datamunge_complex_make(Y[i].re, Y[i].im));
    X[i].re = datamunge_complex_re(p);
    X[i].im = datamunge_complex_im(p);
  }
  if ((s = datamunge_algorithms_fft(X, n, true)) != DATAMUNGE_OK) goto done;
  if ((s = check_complex(X, n)) != DATAMUNGE_OK) goto done;
  result = (double*)datamunge_calloc(length, sizeof(double));
  if (!result) {
    s = oom();
    goto done;
  }
  for (size_t i = 0; i < length; ++i)
    if ((s = finite_value(X[i].re, &result[i])) != DATAMUNGE_OK) goto done;
  *out = result;
  *count = length;
  result = NULL;
done:
  datamunge_free(result);
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(X);
  datamunge_free(Y);
  return s;
}
