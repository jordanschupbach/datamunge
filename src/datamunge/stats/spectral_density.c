/** @file spectral_density.c
 *  @brief Segment periodograms, Slepian tapers by bisection and inverse iteration, and adaptive
 *         multitaper weights.
 */
#include <datamunge/stats/spectral_density.h>

#include <datamunge/algorithms/fft.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_c128 sd_c128;

/** @brief pi (std::numbers::pi). */
static const double sd_pi = 3.141592653589793238462643383279502884;

/** @brief Allocates @p count elements of @p size bytes (NULL for zero). */
static datamunge_status sd_alloc(size_t count, size_t size, void** out) {
  *out = NULL;
  if (count == 0) return DATAMUNGE_OK;
  if (count > SIZE_MAX / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "spectral density: out of memory");
  *out = datamunge_alloc(count * size);
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "spectral density: out of memory");
  return DATAMUNGE_OK;
}

/** @brief Squared modulus re^2 + im^2 (std::norm). */
static double sd_norm(sd_c128 z) { return z.re * z.re + z.im * z.im; }

/** @brief Complex product with C Annex G recovery of infinities (as std::complex<double>). */
static sd_c128 sd_mul(sd_c128 x, sd_c128 y) {
  double a = x.re, b = x.im, c = y.re, d = y.im;
  const double ac = a * c, bd = b * d, ad = a * d, bc = b * c;
  sd_c128 r;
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

/** @brief Periodic window of length n. */
static void sd_make_window(datamunge_stats_SpectralWindow window, size_t n, double* w) {
  const double step = 2 * sd_pi / (double)n;
  for (size_t k = 0; k < n; ++k) {
    w[k] = 1.0;
    const double c = cos(step * (double)k);
    switch (window) {
    case DATAMUNGE_STATS_SPECTRAL_WINDOW_HANN: w[k] = .5 - .5 * c; break;
    case DATAMUNGE_STATS_SPECTRAL_WINDOW_HAMMING: w[k] = .54 - .46 * c; break;
    case DATAMUNGE_STATS_SPECTRAL_WINDOW_BLACKMAN: w[k] = .42 - .5 * c + .08 * cos(2 * step * (double)k); break;
    case DATAMUNGE_STATS_SPECTRAL_WINDOW_RECTANGULAR: break;
    }
  }
}

/** @brief Squared moduli of the first nfft/2+1 DFT bins of x (length <= nfft) zero-padded;
 *  @p a is an nfft-element scratch buffer. */
static datamunge_status sd_power(const double* x, size_t length, size_t nfft, sd_c128* a, double* p) {
  for (size_t t = 0; t < nfft; ++t) a[t].re = a[t].im = 0.0;
  for (size_t t = 0; t < length; ++t) a[t].re = x[t];
  DATAMUNGE_TRY(datamunge_algorithms_dft_any_length(a, nfft, false));
  for (size_t k = 0; k < nfft / 2 + 1; ++k) p[k] = sd_norm(a[k]);
  return DATAMUNGE_OK;
}

/** @brief Removes the segment mean or least-squares line in place. */
static void sd_detrend(double* seg, size_t length, datamunge_stats_SegmentDetrend detrend) {
  if (detrend == DATAMUNGE_STATS_SEGMENT_DETREND_CONSTANT) {
    double mean = 0;
    for (size_t t = 0; t < length; ++t) mean += seg[t];
    mean /= (double)length;
    for (size_t t = 0; t < length; ++t) seg[t] -= mean;
  } else if (detrend == DATAMUNGE_STATS_SEGMENT_DETREND_LINEAR) {
    const double tbar = ((double)length - 1) / 2;
    double ybar = 0, sxy = 0, sxx = 0;
    for (size_t t = 0; t < length; ++t) ybar += seg[t];
    ybar /= (double)length;
    for (size_t t = 0; t < length; ++t) {
      const double dt = (double)t - tbar;
      sxy += dt * (seg[t] - ybar);
      sxx += dt * dt;
    }
    const double slope = sxy / sxx;
    for (size_t t = 0; t < length; ++t) seg[t] -= ybar + slope * ((double)t - tbar);
  }
}

/** @brief Whether bin k is self-conjugate (0, or nfft/2 for even nfft). */
static int sd_self_conjugate(size_t k, size_t nfft) { return k == 0 || (nfft % 2 == 0 && 2 * k == nfft); }

/** @brief Fills the chi-square bands of an estimate. */
static datamunge_status sd_bands(datamunge_stats_SpectralEstimate* s, double confidence) {
  const double a = 1 - confidence;
  for (size_t k = 0; k < s->bins; ++k) {
    const double nu = s->degrees_of_freedom[k];
    if (!(nu > 0) || !isfinite(nu)) {
      s->lower[k] = s->upper[k] = NAN;
      continue;
    }
    double q_hi = 0, q_lo = 0;
    DATAMUNGE_TRY(datamunge_random_chi_squared_quantile(1 - a / 2, nu, &q_hi));
    s->lower[k] = nu * s->density[k] / q_hi;
    DATAMUNGE_TRY(datamunge_random_chi_squared_quantile(a / 2, nu, &q_lo));
    s->upper[k] = nu * s->density[k] / q_lo;
  }
  return DATAMUNGE_OK;
}

/** @brief Checks sampling rate and confidence. */
static datamunge_status sd_check_common(double rate, double confidence, const char* name) {
  if (!(rate > 0) || !isfinite(rate))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: sampling rate must be positive", name);
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: confidence must be in (0, 1)", name);
  return DATAMUNGE_OK;
}

/** @brief Allocates the five arrays of an estimate with @p bins entries. */
static datamunge_status sd_estimate_alloc(datamunge_stats_SpectralEstimate* s, size_t bins) {
  memset(s, 0, sizeof *s);
  datamunge_status status = sd_alloc(bins, sizeof(double), (void**)&s->frequencies);
  if (status == DATAMUNGE_OK) status = sd_alloc(bins, sizeof(double), (void**)&s->density);
  if (status == DATAMUNGE_OK) status = sd_alloc(bins, sizeof(double), (void**)&s->lower);
  if (status == DATAMUNGE_OK) status = sd_alloc(bins, sizeof(double), (void**)&s->upper);
  if (status == DATAMUNGE_OK) status = sd_alloc(bins, sizeof(double), (void**)&s->degrees_of_freedom);
  if (status != DATAMUNGE_OK) {
    datamunge_stats_SpectralEstimate_free(s);
    return status;
  }
  s->bins = bins;
  return DATAMUNGE_OK;
}

void datamunge_stats_SpectralEstimate_free(datamunge_stats_SpectralEstimate* estimate) {
  if (!estimate) return;
  datamunge_free(estimate->frequencies);
  datamunge_free(estimate->density);
  datamunge_free(estimate->lower);
  datamunge_free(estimate->upper);
  datamunge_free(estimate->degrees_of_freedom);
  memset(estimate, 0, sizeof *estimate);
}

void datamunge_stats_DpssTapers_free(datamunge_stats_DpssTapers* tapers) {
  if (!tapers) return;
  datamunge_free(tapers->tapers);
  datamunge_free(tapers->concentrations);
  memset(tapers, 0, sizeof *tapers);
}

void datamunge_stats_Coherence_free(datamunge_stats_Coherence* coherence) {
  if (!coherence) return;
  datamunge_free(coherence->frequencies);
  datamunge_free(coherence->coherence);
  datamunge_free(coherence->phase);
  memset(coherence, 0, sizeof *coherence);
}

/** @brief Number of eigenvalues of the symmetric tridiagonal matrix below x (Sturm count). */
static size_t sd_sturm_count(const double* d, const double* e, size_t n, double x) {
  size_t count = 0;
  double q = d[0] - x;
  const double tiny = DBL_MIN;
  if (q < 0) ++count;
  for (size_t i = 1; i < n; ++i) {
    if (fabs(q) < tiny) q = -tiny;
    q = d[i] - x - e[i - 1] * e[i - 1] / q;
    if (q < 0) ++count;
  }
  return count;
}

/** @brief Solves (T - mu I) y = b for symmetric tridiagonal T by LU with partial pivoting
 *  (LAPACK dgttrf/dgttrs); @p work holds 4n doubles and @p swapped n flags. */
static void sd_shifted_solve(const double* d, const double* e, size_t n, double mu, double* b, double* work,
                             unsigned char* swapped) {
  double *dl = work, *dd = work + n, *du = work + 2 * n, *du2 = work + 3 * n;
  for (size_t i = 0; i + 1 < n; ++i) dl[i] = du[i] = e[i];
  for (size_t i = 0; i < n; ++i) {
    du2[i] = 0.0;
    swapped[i] = 0;
    dd[i] = d[i] - mu;
  }
  for (size_t i = 0; i + 1 < n; ++i) {
    if (fabs(dd[i]) >= fabs(dl[i])) {
      if (dd[i] == 0) dd[i] = DBL_EPSILON * (fabs(mu) + 1);
      const double fact = dl[i] / dd[i];
      dl[i] = fact;
      dd[i + 1] -= fact * du[i];
    } else {
      const double fact = dd[i] / dl[i];
      dd[i] = dl[i];
      dl[i] = fact;
      const double temp = du[i];
      du[i] = dd[i + 1];
      dd[i + 1] = temp - fact * dd[i + 1];
      if (i + 2 < n) {
        du2[i] = du[i + 1];
        du[i + 1] = -fact * du[i + 1];
      }
      swapped[i] = 1;
    }
  }
  if (dd[n - 1] == 0) dd[n - 1] = DBL_EPSILON * (fabs(mu) + 1);
  for (size_t i = 0; i + 1 < n; ++i) {
    if (!swapped[i]) {
      b[i + 1] -= dl[i] * b[i];
    } else {
      const double temp = b[i];
      b[i] = b[i + 1];
      b[i + 1] = temp - dl[i] * b[i];
    }
  }
  b[n - 1] /= dd[n - 1];
  if (n >= 2) b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / dd[n - 2];
  for (size_t i = n - 2; i-- > 0;) b[i] = (b[i] - du[i] * b[i + 1] - du2[i] * b[i + 2]) / dd[i];
}

/** @brief Validated Welch segmentation. */
typedef struct sd_Segments {
  size_t length;   /**< Segment length. */
  size_t step;     /**< Distance between segment starts. */
  size_t segments; /**< Number of segments. */
  size_t nfft;     /**< Transform length. */
} sd_Segments;

/** @brief Validates the shared Welch controls (after the caller's data checks). */
static datamunge_status sd_segments(size_t n, const datamunge_stats_WelchOptions* o, const char* name,
                                    sd_Segments* s) {
  s->length = n < o->segment_length ? n : o->segment_length;
  if (s->length < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: segment length must be at least 2", name);
  const size_t overlap = o->has_overlap ? o->overlap : s->length / 2;
  if (overlap >= s->length)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: overlap must be smaller than the segment length", name);
  s->nfft = o->fft_length ? o->fft_length : s->length;
  if (s->nfft < s->length)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: FFT length must be at least the segment length", name);
  s->step = s->length - overlap;
  s->segments = (n - s->length) / s->step + 1;
  return DATAMUNGE_OK;
}

/** @brief Ascending order of doubles for qsort. */
static int sd_compare(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

datamunge_status datamunge_stats_welch_spectrum(const double* x, size_t n, const datamunge_stats_WelchOptions* options,
                                                datamunge_stats_SpectralEstimate* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(sd_check_common(options->sampling_rate, options->confidence, "welch_spectrum"));
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "welch_spectrum: need at least two values");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "welch_spectrum: values must be finite");
  sd_Segments g = {0};
  DATAMUNGE_TRY(sd_segments(n, options, "welch_spectrum", &g));
  const size_t length = g.length, step = g.step, segments = g.segments, nfft = g.nfft, bins = nfft / 2 + 1;
  double *w = NULL, *periodograms = NULL, *seg = NULL, *p = NULL;
  sd_c128* a = NULL;
  datamunge_stats_SpectralEstimate est;
  memset(&est, 0, sizeof est);
  datamunge_status status = sd_alloc(length, sizeof(double), (void**)&w);
  if (status == DATAMUNGE_OK && bins > SIZE_MAX / segments)
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "spectral density: out of memory");
  if (status == DATAMUNGE_OK) status = sd_alloc(bins * segments, sizeof(double), (void**)&periodograms);
  if (status == DATAMUNGE_OK) status = sd_alloc(length, sizeof(double), (void**)&seg);
  if (status == DATAMUNGE_OK) status = sd_alloc(bins, sizeof(double), (void**)&p);
  if (status == DATAMUNGE_OK) status = sd_alloc(nfft, sizeof(sd_c128), (void**)&a);
  if (status != DATAMUNGE_OK) goto done;
  sd_make_window(options->window, length, w);
  double sum = 0, sumsq = 0;
  for (size_t t = 0; t < length; ++t) {
    sum += w[t];
    sumsq += w[t] * w[t];
  }
  const double scale = options->scaling == DATAMUNGE_STATS_SPECTRAL_SCALING_DENSITY
                           ? 1 / (options->sampling_rate * sumsq)
                           : 1 / (sum * sum);
  for (size_t s = 0; s < segments; ++s) {
    memcpy(seg, x + s * step, length * sizeof(double));
    sd_detrend(seg, length, options->detrend);
    for (size_t t = 0; t < length; ++t) seg[t] *= w[t];
    if ((status = sd_power(seg, length, nfft, a, p)) != DATAMUNGE_OK) goto done;
    for (size_t k = 0; k < bins; ++k)
      periodograms[k * segments + s] = p[k] * scale * (sd_self_conjugate(k, nfft) ? 1.0 : 2.0);
  }
  if ((status = sd_estimate_alloc(&est, bins)) != DATAMUNGE_OK) goto done;
  est.averaged = segments;
  double nu = NAN;
  if (options->average == DATAMUNGE_STATS_SEGMENT_AVERAGE_MEAN) {
    /* Percival and Walden (1993), eq. 292b, with the unit-energy window. */
    double denominator = 1;
    for (size_t m = 1; m < segments && m * step < length; ++m) {
      double rho = 0;
      for (size_t t = 0; t + m * step < length; ++t) rho += w[t] * w[t + m * step];
      rho /= sumsq;
      denominator += 2 * (1 - (double)m / (double)segments) * rho * rho;
    }
    nu = 2 * (double)segments / denominator;
  }
  double bias = 1;
  if (options->average == DATAMUNGE_STATS_SEGMENT_AVERAGE_MEDIAN)
    for (size_t i = 1; i <= (segments - 1) / 2; ++i) bias += 1 / (2.0 * (double)i + 1) - 1 / (2.0 * (double)i);
  for (size_t k = 0; k < bins; ++k) {
    est.frequencies[k] = (double)k * options->sampling_rate / (double)nfft;
    double* pk = periodograms + k * segments;
    double value = 0;
    if (options->average == DATAMUNGE_STATS_SEGMENT_AVERAGE_MEAN) {
      for (size_t s = 0; s < segments; ++s) value += pk[s];
      value /= (double)segments;
    } else {
      qsort(pk, segments, sizeof(double), sd_compare);
      value = segments % 2 ? pk[segments / 2] : .5 * (pk[segments / 2 - 1] + pk[segments / 2]);
      value /= bias;
    }
    est.density[k] = value;
    est.degrees_of_freedom[k] = sd_self_conjugate(k, nfft) ? nu / 2 : nu;
  }
  if ((status = sd_bands(&est, options->confidence)) != DATAMUNGE_OK) goto done;
  *out = est;
  memset(&est, 0, sizeof est);
done:
  datamunge_stats_SpectralEstimate_free(&est);
  datamunge_free(w);
  datamunge_free(periodograms);
  datamunge_free(seg);
  datamunge_free(p);
  datamunge_free(a);
  return status;
}

datamunge_status datamunge_stats_dpss_tapers(size_t n, double time_bandwidth, size_t count,
                                             datamunge_stats_DpssTapers* out) {
  memset(out, 0, sizeof *out);
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dpss_tapers: length must be at least 2");
  if (!(time_bandwidth > 0) || !(time_bandwidth < (double)n / 2))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dpss_tapers: time-bandwidth must be in (0, n/2)");
  if (count < 1 || count > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dpss_tapers: taper count must be between 1 and n");
  const double w = time_bandwidth / (double)n;
  size_t padded = 1;
  while (padded < 2 * n) padded <<= 1;
  datamunge_stats_DpssTapers r;
  memset(&r, 0, sizeof r);
  double *d = NULL, *e = NULL, *v = NULL, *work = NULL;
  unsigned char* swapped = NULL;
  sd_c128* a2 = NULL;
  datamunge_status status = sd_alloc(n, sizeof(double), (void**)&d);
  if (status == DATAMUNGE_OK) status = sd_alloc(n - 1, sizeof(double), (void**)&e);
  if (status == DATAMUNGE_OK) status = sd_alloc(n, sizeof(double), (void**)&v);
  if (status == DATAMUNGE_OK && n > SIZE_MAX / 4) status = datamunge_error(DATAMUNGE_NO_MEMORY, "dpss_tapers: out of memory");
  if (status == DATAMUNGE_OK) status = sd_alloc(4 * n, sizeof(double), (void**)&work);
  if (status == DATAMUNGE_OK) status = sd_alloc(n, 1, (void**)&swapped);
  if (status == DATAMUNGE_OK) status = sd_alloc(padded, sizeof(sd_c128), (void**)&a2);
  if (status == DATAMUNGE_OK && count > SIZE_MAX / n)
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "dpss_tapers: out of memory");
  if (status == DATAMUNGE_OK) status = sd_alloc(n * count, sizeof(double), (void**)&r.tapers);
  if (status == DATAMUNGE_OK) status = sd_alloc(count, sizeof(double), (void**)&r.concentrations);
  if (status != DATAMUNGE_OK) goto done;
  r.n = n;
  r.count = count;
  for (size_t t = 0; t < n; ++t) {
    const double c = ((double)n - 1 - 2 * (double)t) / 2;
    d[t] = c * c * cos(2 * sd_pi * w);
  }
  for (size_t t = 1; t < n; ++t) e[t - 1] = (double)t * ((double)n - (double)t) / 2;
  /* Gershgorin interval. */
  double lo = INFINITY, hi = -lo;
  for (size_t t = 0; t < n; ++t) {
    const double radius = (t ? fabs(e[t - 1]) : 0) + (t + 1 < n ? fabs(e[t]) : 0);
    const double low = d[t] - radius, high = d[t] + radius;
    lo = low < lo ? low : lo;
    hi = hi < high ? high : hi;
  }
  for (size_t k = 0; k < count; ++k) {
    /* The (k+1)-th largest eigenvalue: the smallest x with at least n-k eigenvalues below it. */
    double a = lo, b = hi;
    for (int it = 0; it < 200; ++it) {
      const double fa = fabs(a), fb = fabs(b);
      if (!(b - a > 4 * DBL_EPSILON * (fa < fb ? fb : fa))) break;
      const double mid = .5 * (a + b);
      if (sd_sturm_count(d, e, n, mid) >= n - k) b = mid;
      else a = mid;
    }
    const double mu = .5 * (a + b);
    for (size_t t = 0; t < n; ++t) v[t] = 1 + .01 * sin((double)(t * (k + 1)));
    for (int it = 0; it < 4; ++it) {
      sd_shifted_solve(d, e, n, mu, v, work, swapped);
      double norm = 0;
      for (size_t t = 0; t < n; ++t) norm += v[t] * v[t];
      norm = sqrt(norm);
      for (size_t t = 0; t < n; ++t) v[t] /= norm;
    }
    /* SciPy's sign convention. */
    if (k % 2 == 0) {
      double s = 0;
      for (size_t t = 0; t < n; ++t) s += v[t];
      if (s < 0)
        for (size_t t = 0; t < n; ++t) v[t] = -v[t];
    } else {
      const double inv = 1 / (double)n;
      const double threshold = 1e-7 < inv ? inv : 1e-7;
      for (size_t t = 0; t < n; ++t)
        if (v[t] * v[t] > threshold) {
          if (v[t] < 0)
            for (size_t u = 0; u < n; ++u) v[u] = -v[u];
          break;
        }
    }
    for (size_t t = 0; t < n; ++t) r.tapers[t * count + k] = v[t];
    /* Concentration from the autocorrelation: sum over lags of r_vv(m) sin(2 pi W m)/(pi m). */
    for (size_t t = 0; t < padded; ++t) a2[t].re = a2[t].im = 0.0;
    for (size_t t = 0; t < n; ++t) a2[t].re = v[t];
    if ((status = datamunge_algorithms_fft(a2, padded, false)) != DATAMUNGE_OK) goto done;
    for (size_t t = 0; t < padded; ++t) {
      a2[t].re = sd_norm(a2[t]);
      a2[t].im = 0.0;
    }
    if ((status = datamunge_algorithms_fft(a2, padded, true)) != DATAMUNGE_OK) goto done;
    double lambda = 2 * w * a2[0].re;
    for (size_t m = 1; m < n; ++m)
      lambda += a2[m].re * 2 * sin(2 * sd_pi * w * (double)m) / (sd_pi * (double)m);
    r.concentrations[k] = lambda;
  }
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_stats_DpssTapers_free(&r);
  datamunge_free(d);
  datamunge_free(e);
  datamunge_free(v);
  datamunge_free(work);
  datamunge_free(swapped);
  datamunge_free(a2);
  return status;
}

datamunge_status datamunge_stats_multitaper_spectrum(const double* x, size_t n,
                                                     const datamunge_stats_MultitaperOptions* options,
                                                     datamunge_stats_SpectralEstimate* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(sd_check_common(options->sampling_rate, options->confidence, "multitaper_spectrum"));
  if (n < 4) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multitaper_spectrum: need at least four values");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multitaper_spectrum: values must be finite");
  const double nw = options->time_bandwidth;
  size_t k = options->tapers;
  if (!k) {
    const double f = floor(2 * nw) - 1;
    k = (size_t)(1.0 < f ? f : 1.0); /* std::max(1.0, f) */
  }
  size_t nfft = options->fft_length;
  if (nfft == 0) {
    nfft = 2;
    while (nfft < n) nfft <<= 1;
    nfft *= 2;
  }
  if (nfft < n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multitaper_spectrum: FFT length must be at least n");
  datamunge_stats_DpssTapers dpss;
  DATAMUNGE_TRY(datamunge_stats_dpss_tapers(n, nw, k, &dpss));
  const size_t bins = nfft / 2 + 1;
  double *y = NULL, *eigen = NULL, *tapered = NULL;
  sd_c128* a = NULL;
  datamunge_stats_SpectralEstimate est;
  memset(&est, 0, sizeof est);
  datamunge_status status = sd_alloc(n, sizeof(double), (void**)&y);
  if (status == DATAMUNGE_OK && bins > SIZE_MAX / k)
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "spectral density: out of memory");
  if (status == DATAMUNGE_OK) status = sd_alloc(k * bins, sizeof(double), (void**)&eigen);
  if (status == DATAMUNGE_OK) status = sd_alloc(n, sizeof(double), (void**)&tapered);
  if (status == DATAMUNGE_OK) status = sd_alloc(nfft, sizeof(sd_c128), (void**)&a);
  if (status != DATAMUNGE_OK) goto done;
  memcpy(y, x, n * sizeof(double));
  double mean = 0;
  for (size_t t = 0; t < n; ++t) mean += y[t];
  mean /= (double)n;
  if (options->demean)
    for (size_t t = 0; t < n; ++t) y[t] -= mean;
  double variance = 0;
  for (size_t t = 0; t < n; ++t) variance += (x[t] - mean) * (x[t] - mean);
  variance /= (double)n;
  const double dt = 1 / options->sampling_rate;
  for (size_t j = 0; j < k; ++j) {
    for (size_t t = 0; t < n; ++t) tapered[t] = dpss.tapers[t * k + j] * y[t];
    double* ej = eigen + j * bins;
    if ((status = sd_power(tapered, n, nfft, a, ej)) != DATAMUNGE_OK) goto done;
    for (size_t f = 0; f < bins; ++f) ej[f] *= dt;
  }
  if ((status = sd_estimate_alloc(&est, bins)) != DATAMUNGE_OK) goto done;
  est.averaged = k;
  {
    const double* lambda = dpss.concentrations;
    const double noise = variance * dt;
    for (size_t f = 0; f < bins; ++f) {
      est.frequencies[f] = (double)f * options->sampling_rate / (double)nfft;
      double s = 0, nu = 2 * (double)k;
      if (!options->adaptive || k == 1) {
        for (size_t j = 0; j < k; ++j) s += eigen[j * bins + f];
        s /= (double)k;
      } else {
        s = .5 * (eigen[f] + eigen[bins + f]);
        double num = 0, den = 0, den4 = 0;
        for (size_t it = 0; it < options->max_iterations; ++it) {
          num = den = den4 = 0;
          for (size_t j = 0; j < k; ++j) {
            const double b = s / (lambda[j] * s + (1 - lambda[j]) * noise);
            const double weight = b * b * lambda[j];
            num += weight * eigen[j * bins + f];
            den += weight;
            den4 += weight * weight;
          }
          const double next = den > 0 ? num / den : 0;
          const double floor_next = next < DBL_MIN ? DBL_MIN : next; /* std::max(next, DBL_MIN) */
          const int done_iterating = fabs(next - s) <= 1e-12 * floor_next;
          s = next;
          if (done_iterating) break;
        }
        /* Degrees of freedom at the final weights. */
        den = den4 = 0;
        for (size_t j = 0; j < k; ++j) {
          const double b = s / (lambda[j] * s + (1 - lambda[j]) * noise);
          den += b * b * lambda[j];
          den4 += b * b * b * b * lambda[j] * lambda[j];
        }
        nu = den4 > 0 ? 2 * den * den / den4 : 2 * (double)k;
      }
      const int edge = sd_self_conjugate(f, nfft);
      est.density[f] = edge ? s : 2 * s;
      est.degrees_of_freedom[f] = edge ? nu / 2 : nu;
    }
  }
  if ((status = sd_bands(&est, options->confidence)) != DATAMUNGE_OK) goto done;
  *out = est;
  memset(&est, 0, sizeof est);
done:
  datamunge_stats_SpectralEstimate_free(&est);
  datamunge_stats_DpssTapers_free(&dpss);
  datamunge_free(y);
  datamunge_free(eigen);
  datamunge_free(tapered);
  datamunge_free(a);
  return status;
}

datamunge_status datamunge_stats_welch_coherence(const double* x, size_t n, const double* y, size_t y_size,
                                                 const datamunge_stats_WelchOptions* options,
                                                 datamunge_stats_Coherence* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(sd_check_common(options->sampling_rate, options->confidence, "welch_coherence"));
  if (y_size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "welch_coherence: series must have the same length");
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "welch_coherence: need at least two values");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "welch_coherence: values must be finite");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(y[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "welch_coherence: values must be finite");
  sd_Segments g = {0};
  DATAMUNGE_TRY(sd_segments(n, options, "welch_coherence", &g));
  const size_t length = g.length, step = g.step, segments = g.segments, nfft = g.nfft, bins = nfft / 2 + 1;
  if (segments < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "welch_coherence: need at least two segments (coherence of one segment is 1)");
  double *w = NULL, *sxx = NULL, *syy = NULL, *sa = NULL, *sb = NULL;
  sd_c128 *sxy = NULL, *fa = NULL, *fb = NULL;
  datamunge_stats_Coherence r;
  memset(&r, 0, sizeof r);
  datamunge_status status = sd_alloc(length, sizeof(double), (void**)&w);
  if (status == DATAMUNGE_OK) status = sd_alloc(bins, sizeof(double), (void**)&sxx);
  if (status == DATAMUNGE_OK) status = sd_alloc(bins, sizeof(double), (void**)&syy);
  if (status == DATAMUNGE_OK) status = sd_alloc(bins, sizeof(sd_c128), (void**)&sxy);
  if (status == DATAMUNGE_OK) status = sd_alloc(length, sizeof(double), (void**)&sa);
  if (status == DATAMUNGE_OK) status = sd_alloc(length, sizeof(double), (void**)&sb);
  if (status == DATAMUNGE_OK) status = sd_alloc(nfft, sizeof(sd_c128), (void**)&fa);
  if (status == DATAMUNGE_OK) status = sd_alloc(nfft, sizeof(sd_c128), (void**)&fb);
  if (status != DATAMUNGE_OK) goto done;
  sd_make_window(options->window, length, w);
  for (size_t k = 0; k < bins; ++k) {
    sxx[k] = syy[k] = 0.0;
    sxy[k].re = sxy[k].im = 0.0;
  }
  for (size_t s = 0; s < segments; ++s) {
    const size_t offset = s * step;
    memcpy(sa, x + offset, length * sizeof(double));
    memcpy(sb, y + offset, length * sizeof(double));
    sd_detrend(sa, length, options->detrend);
    sd_detrend(sb, length, options->detrend);
    for (size_t t = 0; t < nfft; ++t) fa[t].re = fa[t].im = fb[t].re = fb[t].im = 0.0;
    for (size_t t = 0; t < length; ++t) {
      fa[t].re = sa[t] * w[t];
      fb[t].re = sb[t] * w[t];
    }
    if ((status = datamunge_algorithms_dft_any_length(fa, nfft, false)) != DATAMUNGE_OK) goto done;
    if ((status = datamunge_algorithms_dft_any_length(fb, nfft, false)) != DATAMUNGE_OK) goto done;
    for (size_t k = 0; k < bins; ++k) {
      sxx[k] += sd_norm(fa[k]);
      syy[k] += sd_norm(fb[k]);
      sd_c128 conj_a = fa[k];
      conj_a.im = -conj_a.im;
      const sd_c128 prod = sd_mul(conj_a, fb[k]);
      sxy[k].re += prod.re;
      sxy[k].im += prod.im;
    }
  }
  if ((status = sd_alloc(bins, sizeof(double), (void**)&r.frequencies)) != DATAMUNGE_OK ||
      (status = sd_alloc(bins, sizeof(double), (void**)&r.coherence)) != DATAMUNGE_OK ||
      (status = sd_alloc(bins, sizeof(double), (void**)&r.phase)) != DATAMUNGE_OK)
    goto done;
  r.bins = bins;
  r.segments = segments;
  for (size_t k = 0; k < bins; ++k) {
    r.frequencies[k] = (double)k * options->sampling_rate / (double)nfft;
    const double denominator = sxx[k] * syy[k];
    r.coherence[k] = denominator > 0 ? sd_norm(sxy[k]) / denominator : 0.0;
    r.phase[k] = atan2(sxy[k].im, sxy[k].re);
  }
  r.threshold = 1 - pow(1 - options->confidence, 1 / ((double)segments - 1));
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_stats_Coherence_free(&r);
  datamunge_free(w);
  datamunge_free(sxx);
  datamunge_free(syy);
  datamunge_free(sxy);
  datamunge_free(sa);
  datamunge_free(sb);
  datamunge_free(fa);
  datamunge_free(fb);
  return status;
}
