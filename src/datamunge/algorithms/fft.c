/** @file fft.c
 *  @brief Radix-2 FFT and Bluestein's any-length DFT on {re, im} pairs.
 */
#include <datamunge/algorithms/fft.h>
#include <datamunge/base/alloc.h>

#include <math.h>

typedef datamunge_algorithms_c128 c128;

static const double fft_pi = 3.141592653589793238462643383279502884;

/** @brief Complex product with C Annex G recovery of infinities (as std::complex<double>). */
static c128 fft_mul(c128 x, c128 y) {
  double a = x.re, b = x.im, c = y.re, d = y.im;
  const double ac = a * c, bd = b * d, ad = a * d, bc = b * c;
  c128 r;
  r.re = ac - bd;
  r.im = ad + bc;
  if (isnan(r.re) && isnan(r.im)) {
    int recalc = 0;
    if (isinf(a) || isinf(b)) {
      a = copysign(isinf(a) ? 1.0 : 0.0, a);
      b = copysign(isinf(b) ? 1.0 : 0.0, b);
      if (isnan(c)) c = copysign(0.0, c);
      if (isnan(d)) d = copysign(0.0, d);
      recalc = 1;
    }
    if (isinf(c) || isinf(d)) {
      c = copysign(isinf(c) ? 1.0 : 0.0, c);
      d = copysign(isinf(d) ? 1.0 : 0.0, d);
      if (isnan(a)) a = copysign(0.0, a);
      if (isnan(b)) b = copysign(0.0, b);
      recalc = 1;
    }
    if (!recalc && (isinf(ac) || isinf(bd) || isinf(ad) || isinf(bc))) {
      if (isnan(a)) a = copysign(0.0, a);
      if (isnan(b)) b = copysign(0.0, b);
      if (isnan(c)) c = copysign(0.0, c);
      if (isnan(d)) d = copysign(0.0, d);
      recalc = 1;
    }
    if (recalc) {
      r.re = INFINITY * (a * c - b * d);
      r.im = INFINITY * (a * d + b * c);
    }
  }
  return r;
}

static void fft_radix2(c128* a, size_t n, bool inverse) {
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const c128 tmp = a[i];
      a[i] = a[j];
      a[j] = tmp;
    }
  }
  const double sign = inverse ? 1.0 : -1.0;
  for (size_t len = 2; len <= n; len <<= 1) {
    const double theta = sign * 2.0 * fft_pi / (double)len;
    c128 wlen;
    wlen.re = cos(theta);
    wlen.im = sin(theta);
    for (size_t i = 0; i < n; i += len) {
      c128 w = {1.0, 0.0};
      for (size_t k = 0; k < len / 2; ++k) {
        const c128 u = a[i + k];
        const c128 v = fft_mul(a[i + k + len / 2], w);
        a[i + k].re = u.re + v.re;
        a[i + k].im = u.im + v.im;
        a[i + k + len / 2].re = u.re - v.re;
        a[i + k + len / 2].im = u.im - v.im;
        w = fft_mul(w, wlen);
      }
    }
    if (len == n) break;
  }
  if (inverse)
    for (size_t i = 0; i < n; ++i) {
      a[i].re /= (double)n;
      a[i].im /= (double)n;
    }
}

datamunge_status datamunge_algorithms_fft(c128* data, size_t n, bool inverse) {
  if (n == 0) return DATAMUNGE_OK;
  if (!datamunge_algorithms_is_power_of_two(n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fft: length must be a power of two");
  fft_radix2(data, n, inverse);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fft_real(const double* x, size_t n, c128* out) {
  if (n != 0 && !datamunge_algorithms_is_power_of_two(n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fft: length must be a power of two");
  for (size_t i = 0; i < n; ++i) {
    out[i].re = x[i];
    out[i].im = 0.0;
  }
  return datamunge_algorithms_fft(out, n, false);
}

datamunge_status datamunge_algorithms_dft_any_length(c128* a, size_t n, bool inverse) {
  if (n == 0 || datamunge_algorithms_is_power_of_two(n)) return datamunge_algorithms_fft(a, n, inverse);
  size_t m = 1;
  while (m < 2 * n - 1) m <<= 1;
  const double sign = inverse ? 1.0 : -1.0;
  c128* chirp = (c128*)datamunge_alloc(n * sizeof *chirp);
  c128* u = (c128*)datamunge_calloc(m, sizeof *u);
  c128* v = (c128*)datamunge_calloc(m, sizeof *v);
  if (!chirp || !u || !v) {
    datamunge_free(chirp);
    datamunge_free(u);
    datamunge_free(v);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "dft_any_length: out of memory");
  }
  for (size_t k = 0; k < n; ++k) {
    const size_t k2 = (size_t)(((unsigned long long)k * k) % (2ULL * n));
    const double theta = sign * fft_pi * (double)k2 / (double)n;
    chirp[k].re = cos(theta);
    chirp[k].im = sin(theta);
  }
  for (size_t k = 0; k < n; ++k) u[k] = fft_mul(a[k], chirp[k]);
  v[0].re = chirp[0].re;
  v[0].im = -chirp[0].im;
  for (size_t k = 1; k < n; ++k) {
    v[m - k].re = chirp[k].re;
    v[m - k].im = -chirp[k].im;
    v[k] = v[m - k];
  }
  fft_radix2(u, m, false);
  fft_radix2(v, m, false);
  for (size_t k = 0; k < m; ++k) u[k] = fft_mul(u[k], v[k]);
  fft_radix2(u, m, true);
  for (size_t k = 0; k < n; ++k) {
    a[k] = fft_mul(u[k], chirp[k]);
    if (inverse) {
      a[k].re /= (double)n;
      a[k].im /= (double)n;
    }
  }
  datamunge_free(chirp);
  datamunge_free(u);
  datamunge_free(v);
  return DATAMUNGE_OK;
}
