/** @file lomb_scargle.c
 *  @brief Tau-shifted weighted sums for the floating-mean periodogram, the automatic grid and
 *         Baluev-type calibration. */
#include <datamunge/stats/lomb_scargle.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define LS_PI 3.141592653589793

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status invalid(const char* message) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message); }

datamunge_stats_LombScargleOptions datamunge_stats_lomb_scargle_options_default(void) {
  datamunge_stats_LombScargleOptions o;
  o.fit_mean = 1;
  o.center_data = 1;
  o.normalization = DATAMUNGE_STATS_LOMB_SCARGLE_STANDARD;
  o.samples_per_peak = 5;
  o.nyquist_factor = 5;
  o.has_minimum_frequency = 0;
  o.minimum_frequency = 0;
  o.has_maximum_frequency = 0;
  o.maximum_frequency = 0;
  o.method = DATAMUNGE_STATS_FALSE_ALARM_BALUEV;
  return o;
}

/* Smallest and largest time (n > 0). */
static void min_max(const double* t, size_t n, double* lo, double* hi) {
  double a = t[0], b = t[0];
  for (size_t i = 1; i < n; ++i) {
    if (t[i] < a) a = t[i];
    if (!(t[i] < b)) b = t[i];
  }
  *lo = a;
  *hi = b;
}

/* Validates the data; *out receives library-allocated normalized weights w_i ~ 1/dy_i^2. */
static datamunge_status weights(const double* t, size_t n, const double* y, size_t ny, const double* dy, size_t ndy,
                                double** out) {
  *out = NULL;
  if (n != ny || (ndy != 0 && ndy != ny)) return invalid("lomb_scargle: t, y and dy must have equal lengths");
  if (n < 3) return invalid("lomb_scargle: need at least three observations");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(t[i]) || !isfinite(y[i]) || (ndy != 0 && !(dy[i] > 0 && isfinite(dy[i]))))
      return invalid("lomb_scargle: inputs must be finite with positive uncertainties");
  double lo, hi;
  min_max(t, n, &lo, &hi);
  if (!(hi > lo)) return invalid("lomb_scargle: times must not all be equal");
  double* w = (double*)datamunge_alloc(n * sizeof(double));
  if (!w) return no_memory();
  for (size_t i = 0; i < n; ++i) w[i] = 1.0;
  if (ndy != 0)
    for (size_t i = 0; i < n; ++i) w[i] = 1 / (dy[i] * dy[i]);
  double total = 0;
  for (size_t i = 0; i < n; ++i) total += w[i];
  for (size_t i = 0; i < n; ++i) w[i] /= total;
  *out = w;
  return DATAMUNGE_OK;
}

static double weighted_mean(const double* y, const double* w, size_t n) {
  double m = 0;
  for (size_t i = 0; i < n; ++i) m += w[i] * y[i];
  return m;
}

/* Automatic grid (minimum, step, count). */
typedef struct ls_grid {
  double minimum;
  double step;
  size_t count;
} ls_grid;

static datamunge_status grid(const double* t, size_t n, const datamunge_stats_LombScargleOptions* options,
                             ls_grid* g) {
  if (n < 2) return invalid("lomb_scargle: need at least two times");
  double lo, hi;
  min_max(t, n, &lo, &hi);
  const double baseline = hi - lo;
  if (!(baseline > 0) || !isfinite(baseline)) return invalid("lomb_scargle: times must be finite and not all equal");
  if (!(options->samples_per_peak > 0) || !(options->nyquist_factor > 0))
    return invalid("lomb_scargle: samples per peak and Nyquist factor must be positive");
  g->step = 1 / baseline / options->samples_per_peak;
  g->minimum = options->has_minimum_frequency ? options->minimum_frequency : .5 * g->step;
  const double maximum = options->has_maximum_frequency ? options->maximum_frequency
                                                        : options->nyquist_factor * .5 * (double)n / baseline;
  if (!(g->minimum > 0) || !(maximum >= g->minimum))
    return invalid("lomb_scargle: need 0 < minimum frequency <= maximum frequency");
  g->count = 1 + (size_t)llround((maximum - g->minimum) / g->step);
  return DATAMUNGE_OK;
}

/* Single-frequency false-alarm probability with N_K = N - 3. */
static double fap_single(double z, size_t n, datamunge_stats_LombScargleNormalization norm) {
  const double nk = (double)n - 3;
  switch (norm) {
  case DATAMUNGE_STATS_LOMB_SCARGLE_STANDARD: return z >= 1 ? 0.0 : pow(1 - z, .5 * nk);
  case DATAMUNGE_STATS_LOMB_SCARGLE_MODEL: return pow(1 + z, -.5 * nk);
  case DATAMUNGE_STATS_LOMB_SCARGLE_LOG: return exp(-.5 * nk * z);
  case DATAMUNGE_STATS_LOMB_SCARGLE_PSD: return exp(-z);
  }
  return 1;
}

/* sqrt(2/N) Gamma(N/2) / Gamma((N-1)/2). */
static double gamma_ratio(double n) { return sqrt(2 / n) * exp(lgamma(n / 2) - lgamma((n - 1) / 2)); }

/* Davies' expected number of upcrossings tau. */
static double tau_davies(double z, size_t n, double w, datamunge_stats_LombScargleNormalization norm) {
  const double nh = (double)n - 1, nk = (double)n - 3;
  switch (norm) {
  case DATAMUNGE_STATS_LOMB_SCARGLE_STANDARD:
    return z >= 1 ? 0.0 : gamma_ratio(nh) * w * pow(1 - z, .5 * (nk - 1)) * sqrt(.5 * nh * z);
  case DATAMUNGE_STATS_LOMB_SCARGLE_MODEL: return gamma_ratio(nk) * w * pow(1 + z, -.5 * nk) * sqrt(.5 * nk * z);
  case DATAMUNGE_STATS_LOMB_SCARGLE_LOG:
    return gamma_ratio(nk) * w * exp(-.5 * z * (nk - .5)) * sqrt(nk * sinh(.5 * z));
  case DATAMUNGE_STATS_LOMB_SCARGLE_PSD: return w * exp(-z) * sqrt(z);
  }
  return 0;
}

/* Weighted least-squares sinusoid (and offset) fit: c = (offset, sine, cosine). */
static datamunge_status sinusoid_fit(const double* t, const double* y, const double* w, size_t n, double frequency,
                                     int fit_mean, double c_out[3]) {
  const size_t p = fit_mean ? 3 : 2;
  double a[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, b[3] = {0, 0, 0};
  for (size_t i = 0; i < n; ++i) {
    const double phase = 2 * LS_PI * frequency * t[i];
    double x[3];
    size_t c = 0;
    if (fit_mean) x[c++] = 1;
    x[c++] = sin(phase);
    x[c++] = cos(phase);
    for (size_t r = 0; r < p; ++r) {
      b[r] += w[i] * x[r] * y[i];
      for (size_t s = 0; s < p; ++s) a[r][s] += w[i] * x[r] * x[s];
    }
  }
  /* Gaussian elimination with partial pivoting. */
  size_t order[3] = {0, 1, 2};
  for (size_t k = 0; k < p; ++k) {
    size_t best = k;
    for (size_t r = k + 1; r < p; ++r)
      if (fabs(a[order[r]][k]) > fabs(a[order[best]][k])) best = r;
    const size_t tmp = order[k];
    order[k] = order[best];
    order[best] = tmp;
    const double pivot = a[order[k]][k];
    if (pivot == 0) return invalid("lomb_scargle_model: sinusoid is not identifiable at this frequency");
    for (size_t r = k + 1; r < p; ++r) {
      const double f = a[order[r]][k] / pivot;
      for (size_t s = k; s < p; ++s) a[order[r]][s] -= f * a[order[k]][s];
      b[order[r]] -= f * b[order[k]];
    }
  }
  double x[3] = {0, 0, 0};
  for (size_t k = p; k-- > 0;) {
    double v = b[order[k]];
    for (size_t s = k + 1; s < p; ++s) v -= a[order[k]][s] * x[s];
    x[k] = v / a[order[k]][k];
  }
  if (fit_mean) {
    c_out[0] = x[0];
    c_out[1] = x[1];
    c_out[2] = x[2];
  } else {
    c_out[0] = 0;
    c_out[1] = x[0];
    c_out[2] = x[1];
  }
  return DATAMUNGE_OK;
}

static datamunge_status power_impl(const double* t, size_t n, const double* y, const double* dy, size_t ndy,
                                   const double* w, const double* frequencies, size_t nf,
                                   const datamunge_stats_LombScargleOptions* options, double* out) {
  double* buf = (double*)datamunge_alloc(3 * n * sizeof(double));
  if (!buf) return no_memory();
  double *yc = buf, *sn = buf + n, *cs = buf + 2 * n;
  memcpy(yc, y, n * sizeof(double));
  if (options->fit_mean || options->center_data) {
    const double m = weighted_mean(y, w, n);
    for (size_t i = 0; i < n; ++i) yc[i] -= m;
  }
  const double ybar = weighted_mean(yc, w, n);
  double yy = 0;
  for (size_t i = 0; i < n; ++i) yy += w[i] * yc[i] * yc[i];
  double total_inverse_variance = 0;
  for (size_t i = 0; i < n; ++i) total_inverse_variance += ndy == 0 ? 1.0 : 1 / (dy[i] * dy[i]);
  for (size_t k = 0; k < nf; ++k) {
    const double omega = 2 * LS_PI * frequencies[k];
    double s2 = 0, c2 = 0, s = 0, c = 0;
    for (size_t i = 0; i < n; ++i) {
      sn[i] = sin(omega * t[i]);
      cs[i] = cos(omega * t[i]);
      s2 += 2 * w[i] * sn[i] * cs[i];
      c2 += w[i] * (cs[i] * cs[i] - sn[i] * sn[i]);
      s += w[i] * sn[i];
      c += w[i] * cs[i];
    }
    if (options->fit_mean) {
      s2 -= 2 * s * c;
      c2 -= c * c - s * s;
    }
    const double theta = .5 * atan2(s2, c2), ct = cos(theta), st = sin(theta);
    double yc_tau = 0, ys_tau = 0, cc = 0, ss = 0, c_tau = 0, s_tau = 0;
    for (size_t i = 0; i < n; ++i) {
      const double cos_tau = cs[i] * ct + sn[i] * st, sin_tau = sn[i] * ct - cs[i] * st;
      yc_tau += w[i] * yc[i] * cos_tau;
      ys_tau += w[i] * yc[i] * sin_tau;
      cc += w[i] * cos_tau * cos_tau;
      ss += w[i] * sin_tau * sin_tau;
      c_tau += w[i] * cos_tau;
      s_tau += w[i] * sin_tau;
    }
    if (options->fit_mean) {
      yc_tau -= ybar * c_tau;
      ys_tau -= ybar * s_tau;
      cc -= c_tau * c_tau;
      ss -= s_tau * s_tau;
    }
    double p = yc_tau * yc_tau / cc + ys_tau * ys_tau / ss;
    switch (options->normalization) {
    case DATAMUNGE_STATS_LOMB_SCARGLE_STANDARD: p /= yy; break;
    case DATAMUNGE_STATS_LOMB_SCARGLE_MODEL: p /= yy - p; break;
    case DATAMUNGE_STATS_LOMB_SCARGLE_LOG: p = -log(1 - p / yy); break;
    case DATAMUNGE_STATS_LOMB_SCARGLE_PSD: p *= .5 * total_inverse_variance; break;
    }
    out[k] = p;
  }
  datamunge_free(buf);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lomb_scargle_power(const double* t, size_t n, const double* y, size_t ny,
                                                    const double* dy, size_t ndy, const double* frequencies, size_t nf,
                                                    const datamunge_stats_LombScargleOptions* options, double* power) {
  double* w = NULL;
  DATAMUNGE_TRY(weights(t, n, y, ny, dy, ndy, &w));
  for (size_t k = 0; k < nf; ++k)
    if (!(frequencies[k] > 0) || !isfinite(frequencies[k])) {
      datamunge_free(w);
      return invalid("lomb_scargle_power: frequencies must be positive and finite");
    }
  const datamunge_status s = power_impl(t, n, y, dy, ndy, w, frequencies, nf, options, power);
  datamunge_free(w);
  return s;
}

datamunge_status datamunge_stats_lomb_scargle_frequencies(const double* t, size_t n,
                                                          const datamunge_stats_LombScargleOptions* options,
                                                          double** frequencies, size_t* count) {
  *frequencies = NULL;
  *count = 0;
  ls_grid g;
  DATAMUNGE_TRY(grid(t, n, options, &g));
  if (g.count > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  double* f = (double*)datamunge_alloc((g.count ? g.count : 1) * sizeof(double));
  if (!f) return no_memory();
  for (size_t k = 0; k < g.count; ++k) f[k] = g.minimum + g.step * (double)k;
  *frequencies = f;
  *count = g.count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lomb_scargle_false_alarm_probability(double power, const double* t, size_t n,
                                                                      const double* y, size_t ny, const double* dy,
                                                                      size_t ndy,
                                                                      const datamunge_stats_LombScargleOptions* options,
                                                                      double* out) {
  if (!options->fit_mean && !options->center_data)
    return invalid("lomb_scargle_false_alarm_probability: data must be centered or the mean fitted");
  double* w = NULL;
  DATAMUNGE_TRY(weights(t, n, y, ny, dy, ndy, &w));
  datamunge_status status = DATAMUNGE_OK;
  if (n < 4) {
    status = invalid("lomb_scargle_false_alarm_probability: need at least four observations");
  } else if (!(power >= 0)) {
    status = invalid("lomb_scargle_false_alarm_probability: power must be nonnegative");
  } else {
    const double single = fap_single(power, n, options->normalization);
    ls_grid g;
    if (options->method == DATAMUNGE_STATS_FALSE_ALARM_SINGLE) {
      *out = single;
    } else if ((status = grid(t, n, options, &g)) == DATAMUNGE_OK) {
      const double fmax = g.minimum + g.step * (double)(g.count - 1);
      if (options->method == DATAMUNGE_STATS_FALSE_ALARM_NAIVE) {
        double lo, hi;
        min_max(t, n, &lo, &hi);
        const double effective = fmax * (hi - lo);
        *out = -expm1(effective * log1p(-single));
      } else {
        /* Weighted variance of the times (population form). */
        double mt = 0, mt2 = 0;
        for (size_t i = 0; i < n; ++i) {
          mt += w[i] * t[i];
          mt2 += w[i] * t[i] * t[i];
        }
        const double bandwidth = fmax * sqrt(4 * LS_PI * (mt2 - mt * mt));
        const double tau = tau_davies(power, n, bandwidth, options->normalization);
        if (options->method == DATAMUNGE_STATS_FALSE_ALARM_DAVIES)
          *out = single + tau;
        else
          *out = -expm1(-tau) + single * exp(-tau);
      }
    }
  }
  datamunge_free(w);
  return status;
}

datamunge_status datamunge_stats_lomb_scargle_false_alarm_level(double probability, const double* t, size_t n,
                                                                const double* y, size_t ny, const double* dy,
                                                                size_t ndy,
                                                                const datamunge_stats_LombScargleOptions* options,
                                                                double* out) {
  if (!(probability > 0 && probability < 1))
    return invalid("lomb_scargle_false_alarm_level: probability must be in (0, 1)");
  double lo = 0, hi = 1, f = 0;
  if (options->normalization != DATAMUNGE_STATS_LOMB_SCARGLE_STANDARD) {
    for (;;) {
      DATAMUNGE_TRY(datamunge_stats_lomb_scargle_false_alarm_probability(hi, t, n, y, ny, dy, ndy, options, &f));
      if (!(f >= probability)) break;
      lo = hi;
      hi *= 2;
      if (hi > 1e8) return invalid("lomb_scargle_false_alarm_level: level not found");
    }
  }
  for (int it = 0; it < 200 && hi - lo > 1e-15 * (1.0 < hi ? hi : 1.0); ++it) {
    const double mid = .5 * (lo + hi);
    DATAMUNGE_TRY(datamunge_stats_lomb_scargle_false_alarm_probability(mid, t, n, y, ny, dy, ndy, options, &f));
    if (f >= probability)
      lo = mid;
    else
      hi = mid;
  }
  *out = .5 * (lo + hi);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lomb_scargle_model(const double* t, size_t n, const double* y, size_t ny,
                                                    const double* dy, size_t ndy, double frequency,
                                                    const double* t_fit, size_t nfit,
                                                    const datamunge_stats_LombScargleOptions* options, double* out) {
  double* w = NULL;
  DATAMUNGE_TRY(weights(t, n, y, ny, dy, ndy, &w));
  if (!(frequency > 0) || !isfinite(frequency)) {
    datamunge_free(w);
    return invalid("lomb_scargle_model: frequency must be positive and finite");
  }
  double* yc = (double*)datamunge_alloc(n * sizeof(double));
  if (!yc) {
    datamunge_free(w);
    return no_memory();
  }
  const double mean = options->center_data ? weighted_mean(y, w, n) : 0.0;
  for (size_t i = 0; i < n; ++i) yc[i] = y[i] - mean;
  double c[3];
  const datamunge_status s = sinusoid_fit(t, yc, w, n, frequency, options->fit_mean, c);
  datamunge_free(yc);
  datamunge_free(w);
  if (s != DATAMUNGE_OK) return s;
  for (size_t k = 0; k < nfit; ++k) {
    const double phase = 2 * LS_PI * frequency * t_fit[k];
    out[k] = mean + c[0] + c[1] * sin(phase) + c[2] * cos(phase);
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_LombScargleResult_free(datamunge_stats_LombScargleResult* r) {
  if (!r) return;
  datamunge_free(r->frequencies);
  datamunge_free(r->power);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_lomb_scargle(const double* t, size_t n, const double* y, size_t ny, const double* dy,
                                              size_t ndy, const datamunge_stats_LombScargleOptions* options,
                                              datamunge_stats_LombScargleResult* out) {
  memset(out, 0, sizeof *out);
  datamunge_stats_LombScargleResult r;
  memset(&r, 0, sizeof r);
  DATAMUNGE_TRY(datamunge_stats_lomb_scargle_frequencies(t, n, options, &r.frequencies, &r.count));
  r.power = (double*)datamunge_alloc(r.count * sizeof(double));
  if (!r.power) {
    datamunge_stats_LombScargleResult_free(&r);
    return no_memory();
  }
  datamunge_status s = datamunge_stats_lomb_scargle_power(t, n, y, ny, dy, ndy, r.frequencies, r.count, options, r.power);
  if (s != DATAMUNGE_OK) {
    datamunge_stats_LombScargleResult_free(&r);
    return s;
  }
  size_t best = 0;
  for (size_t k = 1; k < r.count; ++k)
    if (r.power[best] < r.power[k]) best = k;
  r.best_frequency = r.frequencies[best];
  r.best_power = r.power[best];
  s = datamunge_stats_lomb_scargle_false_alarm_probability(r.best_power, t, n, y, ny, dy, ndy, options,
                                                           &r.false_alarm_probability);
  double* w = NULL;
  if (s == DATAMUNGE_OK) s = weights(t, n, y, ny, dy, ndy, &w);
  double* yc = NULL;
  if (s == DATAMUNGE_OK) {
    yc = (double*)datamunge_alloc(n * sizeof(double));
    if (!yc) s = no_memory();
  }
  double c[3] = {0, 0, 0};
  double mean = 0;
  if (s == DATAMUNGE_OK) {
    mean = options->center_data ? weighted_mean(y, w, n) : 0.0;
    for (size_t i = 0; i < n; ++i) yc[i] = y[i] - mean;
    s = sinusoid_fit(t, yc, w, n, r.best_frequency, options->fit_mean, c);
  }
  datamunge_free(yc);
  datamunge_free(w);
  if (s != DATAMUNGE_OK) {
    datamunge_stats_LombScargleResult_free(&r);
    return s;
  }
  r.offset = mean + c[0];
  r.amplitude = hypot(c[1], c[2]);
  *out = r;
  return DATAMUNGE_OK;
}
