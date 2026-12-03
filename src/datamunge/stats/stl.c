/** @file stl.c
 *  @brief Port of the STL reference Fortran (as used by R's stats::stl) with zero-based storage. */
#include <datamunge/stats/stl.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

/* Local (degree 0 or 1) tricube-weighted fit at xs from points nleft..nright (1-based) of y[0..n).
   Returns whether a fit was possible (the value goes to *ys). */
static int loess_point(const double* y, size_t n, size_t len, int degree, double xs, size_t nleft, size_t nright,
                       double* w, const double* rw, double* ys) {
  const double range = (double)n - 1;
  const double d1 = xs - (double)nleft, d2 = (double)nright - xs;
  double h = d1 < d2 ? d2 : d1;
  if (len > n) h += (double)((len - n) / 2);
  const double h9 = .999 * h, h1 = .001 * h;
  double a = 0;
  for (size_t j = nleft; j <= nright; ++j) {
    w[j - 1] = 0;
    const double r = fabs((double)j - xs);
    if (r <= h9) {
      if (r <= h1) {
        w[j - 1] = 1;
      } else {
        const double q = r / h;
        const double c = 1 - q * q * q;
        w[j - 1] = c * c * c;
      }
      if (rw) w[j - 1] *= rw[j - 1];
      a += w[j - 1];
    }
  }
  if (a <= 0) return 0;
  for (size_t j = nleft; j <= nright; ++j) w[j - 1] /= a;
  if (h > 0 && degree > 0) {
    a = 0;
    for (size_t j = nleft; j <= nright; ++j) a += w[j - 1] * (double)j;
    double b = xs - a, c = 0;
    for (size_t j = nleft; j <= nright; ++j) {
      const double d = (double)j - a;
      c += w[j - 1] * d * d;
    }
    if (sqrt(c) > .001 * range) {
      b /= c;
      for (size_t j = nleft; j <= nright; ++j) w[j - 1] *= b * ((double)j - a) + 1;
    }
  }
  *ys = 0;
  for (size_t j = nleft; j <= nright; ++j) *ys += w[j - 1] * y[j - 1];
  return 1;
}

#define STL_FIT(i)                                                                              \
  do {                                                                                          \
    if (!loess_point(y, n, len, degree, (double)(i), nleft, nright, w, rw, &ys[(i) - 1]))       \
      ys[(i) - 1] = y[(i) - 1];                                                                 \
  } while (0)

/* Loess smooth of a whole series, evaluated every `jump` points and linearly interpolated. */
static void loess_smooth(const double* y, size_t n, size_t len, int degree, size_t jump, const double* rw, double* ys,
                         double* w) {
  if (n < 2) {
    ys[0] = y[0];
    return;
  }
  const size_t nj = n - 1 < jump ? n - 1 : jump;
  size_t nleft = 1, nright = n;
  if (len >= n) {
    for (size_t i = 1; i <= n; i += nj) STL_FIT(i);
  } else if (nj == 1) {
    const size_t nsh = (len + 1) / 2;
    nright = len;
    for (size_t i = 1; i <= n; ++i) {
      if (i > nsh && nright != n) {
        ++nleft;
        ++nright;
      }
      STL_FIT(i);
    }
  } else {
    const size_t nsh = (len + 1) / 2;
    for (size_t i = 1; i <= n; i += nj) {
      if (i < nsh) {
        nleft = 1;
        nright = len;
      } else if (i >= n - nsh + 1) {
        nleft = n - len + 1;
        nright = n;
      } else {
        nleft = i - nsh + 1;
        nright = len + i - nsh;
      }
      STL_FIT(i);
    }
  }
  if (nj != 1) {
    for (size_t i = 1; i + nj <= n; i += nj) {
      const double delta = (ys[i + nj - 1] - ys[i - 1]) / (double)nj;
      for (size_t j = i + 1; j < i + nj; ++j) ys[j - 1] = ys[i - 1] + delta * (double)(j - i);
    }
    const size_t k = ((n - 1) / nj) * nj + 1;
    if (k != n) {
      /* Uses the window of the last evaluated point, as the reference implementation does. */
      STL_FIT(n);
      if (k != n - 1) {
        const double delta = (ys[n - 1] - ys[k - 1]) / (double)(n - k);
        for (size_t j = k + 1; j < n; ++j) ys[j - 1] = ys[k - 1] + delta * (double)(j - k);
      }
    }
  }
}
#undef STL_FIT

/* Running mean of length len (n - len + 1 outputs), updated incrementally as the reference. */
static void moving_average(const double* x, size_t n, size_t len, double* ave) {
  const size_t m = n - len + 1;
  const double flen = (double)len;
  double v = 0;
  for (size_t i = 0; i < len; ++i) v += x[i];
  ave[0] = v / flen;
  for (size_t j = 1; j < m; ++j) {
    v = v - x[j - 1] + x[len + j - 1];
    ave[j] = v / flen;
  }
}

/* Resolved spans, degrees and strides. */
typedef struct stl_settings {
  size_t np, ns, nt, nl;
  int sdeg, tdeg, ldeg;
  size_t sjump, tjump, ljump, inner;
} stl_settings;

/* One run of the inner loop; work holds 8 (n + 2 np) doubles. */
static void inner_loop(const double* y, size_t n, const stl_settings* s, const double* rw, double* season,
                       double* trend, double* work_area) {
  const size_t np = s->np, m = n + 2 * np;
  double *detrended = work_area, *cycle = work_area + m, *lowpass = work_area + 2 * m, *work = work_area + 3 * m,
         *w = work_area + 4 * m, *sub = work_area + 5 * m, *subw = work_area + 6 * m, *smooth = work_area + 7 * m;
  for (size_t pass = 0; pass < s->inner; ++pass) {
    for (size_t i = 0; i < n; ++i) detrended[i] = y[i] - trend[i];
    /* Cycle-subseries smoothing, extended one cycle at each end. */
    for (size_t j = 1; j <= np; ++j) {
      const size_t k = (n - j) / np + 1;
      for (size_t i = 0; i < k; ++i) {
        sub[i] = detrended[i * np + j - 1];
        if (rw) subw[i] = rw[i * np + j - 1];
      }
      const double* sw = rw ? subw : NULL;
      loess_smooth(sub, k, s->ns, s->sdeg, s->sjump, sw, smooth + 1, w);
      if (!loess_point(sub, k, s->ns, s->sdeg, 0, 1, s->ns < k ? s->ns : k, w, sw, &smooth[0])) smooth[0] = smooth[1];
      const size_t nleft = k >= s->ns ? k - s->ns + 1 : 1;
      if (!loess_point(sub, k, s->ns, s->sdeg, (double)(k + 1), nleft, k, w, sw, &smooth[k + 1]))
        smooth[k + 1] = smooth[k];
      for (size_t i = 0; i < k + 2; ++i) cycle[i * np + j - 1] = smooth[i];
    }
    /* Low-pass filter of the cycle-subseries: MA(np), MA(np), MA(3), then loess. */
    moving_average(cycle, m, np, lowpass);
    moving_average(lowpass, m - np + 1, np, work);
    moving_average(work, m - 2 * np + 2, 3, lowpass);
    loess_smooth(lowpass, n, s->nl, s->ldeg, s->ljump, NULL, work, w);
    for (size_t i = 0; i < n; ++i) {
      season[i] = cycle[np + i] - work[i];
      detrended[i] = y[i] - season[i];
    }
    loess_smooth(detrended, n, s->nt, s->tdeg, s->tjump, rw, trend, w);
  }
}

/* Rearranges v so that v[k] holds the k-th smallest value (quickselect, median of three). */
static void select_kth(double* v, size_t n, size_t k) {
  size_t lo = 0, hi = n - 1;
  while (hi > lo) {
    const size_t mid = lo + (hi - lo) / 2;
    const double a = v[lo], b = v[mid], c = v[hi];
    const double pivot = a < b ? (b < c ? b : (a < c ? c : a)) : (a < c ? a : (b < c ? c : b));
    size_t i = lo, j = hi;
    while (i <= j) {
      while (v[i] < pivot) ++i;
      while (pivot < v[j]) --j;
      if (i <= j) {
        const double t = v[i];
        v[i] = v[j];
        v[j] = t;
        ++i;
        if (j == 0) break;
        --j;
      }
    }
    if (k <= j)
      hi = j;
    else if (k >= i)
      lo = i;
    else
      return;
  }
}

/* Bisquare robustness weights with scale six times the exact median absolute residual;
   r and sorted hold n doubles each. */
static void robustness_weights(const double* y, const double* fit, size_t n, double* rw, double* r, double* sorted) {
  for (size_t i = 0; i < n; ++i) sorted[i] = r[i] = fabs(y[i] - fit[i]);
  const size_t m1 = n / 2, m2 = n - m1 - 1;
  select_kth(sorted, n, m1);
  const double a = sorted[m1];
  select_kth(sorted, n, m2);
  const double cmad = 3 * (a + sorted[m2]);
  const double c9 = .999 * cmad, c1 = .001 * cmad;
  for (size_t i = 0; i < n; ++i) {
    if (r[i] <= c1) {
      rw[i] = 1;
    } else if (r[i] <= c9) {
      const double q = r[i] / cmad;
      rw[i] = (1 - q * q) * (1 - q * q);
    } else {
      rw[i] = 0;
    }
  }
}

/* Next odd integer at or above round(x), as R's nextodd. */
static size_t next_odd(double x) {
  const size_t v = (size_t)llround(x);
  return v % 2 ? v : v + 1;
}

/* Rounds a span up to an odd value of at least 3. */
static size_t odd_span(size_t v) {
  v = v < 3 ? 3 : v;
  return v % 2 ? v : v + 1;
}

datamunge_stats_StlOptions datamunge_stats_stl_options_default(void) {
  datamunge_stats_StlOptions o;
  memset(&o, 0, sizeof o);
  o.trend_degree = 1;
  return o;
}

datamunge_status datamunge_stats_stl_decomposition(const double* y, size_t n, const datamunge_stats_StlOptions* options,
                                                   double* seasonal, double* trend, double* remainder, double* weights,
                                                   datamunge_stats_StlWindows* windows) {
  const size_t period = options->period;
  if (period < 2 || n <= 2 * period)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stl_decomposition: need period >= 2 and more than two periods");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(y[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stl_decomposition: series must be finite");
  const int periodic = !options->has_seasonal_window;
  const size_t ns = periodic ? 10 * n + 1 : options->seasonal_window;
  const int sdeg = periodic ? 0 : options->seasonal_degree;
  const int ldeg = options->has_lowpass_degree ? options->lowpass_degree : options->trend_degree;
  const int degrees[3] = {sdeg, options->trend_degree, ldeg};
  for (int i = 0; i < 3; ++i)
    if (degrees[i] != 0 && degrees[i] != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stl_decomposition: degrees must be 0 or 1");
  if (ns == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stl_decomposition: seasonal window must be positive");
  const double pd = (double)period;
  const size_t nt = options->has_trend_window ? options->trend_window
                                              : next_odd(ceil(1.5 * pd / (1 - 1.5 / (double)ns)));
  const size_t nl = options->has_lowpass_window ? options->lowpass_window : next_odd(pd);
  stl_settings s;
  s.np = period;
  s.ns = odd_span(ns);
  s.nt = odd_span(nt);
  s.nl = odd_span(nl);
  s.sdeg = sdeg;
  s.tdeg = options->trend_degree;
  s.ldeg = ldeg;
  s.sjump = options->has_seasonal_jump ? options->seasonal_jump : (ns + 9) / 10;
  s.tjump = options->has_trend_jump ? options->trend_jump : (nt + 9) / 10;
  s.ljump = options->has_lowpass_jump ? options->lowpass_jump : (nl + 9) / 10;
  s.inner = options->has_inner ? options->inner : (options->robust ? 1 : 2);
  const size_t outer = options->has_outer ? options->outer : (options->robust ? 15 : 0);
  if (s.sjump == 0 || s.tjump == 0 || s.ljump == 0 || s.inner == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stl_decomposition: strides and inner passes must be positive");

  const size_t m = n + 2 * period;
  double* work = (double*)datamunge_alloc((8 * m + 3 * n) * sizeof(double));
  if (!work) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  double *fit = work + 8 * m, *r = fit + n, *sorted = r + n;
  for (size_t i = 0; i < n; ++i) {
    seasonal[i] = 0;
    trend[i] = 0;
    weights[i] = 1;
  }
  int use_weights = 0;
  for (size_t k = 0;; ++k) {
    inner_loop(y, n, &s, use_weights ? weights : NULL, seasonal, trend, work);
    if (k >= outer) break;
    for (size_t i = 0; i < n; ++i) fit[i] = trend[i] + seasonal[i];
    robustness_weights(y, fit, n, weights, r, sorted);
    use_weights = 1;
  }
  if (outer == 0)
    for (size_t i = 0; i < n; ++i) weights[i] = 1.0;
  if (periodic) {
    double* sum = (double*)datamunge_alloc(2 * period * sizeof(double));
    if (!sum) {
      datamunge_free(work);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
    double* count = sum + period;
    for (size_t i = 0; i < period; ++i) sum[i] = count[i] = 0;
    for (size_t i = 0; i < n; ++i) {
      sum[i % period] += seasonal[i];
      count[i % period] += 1;
    }
    for (size_t i = 0; i < n; ++i) seasonal[i] = sum[i % period] / count[i % period];
    datamunge_free(sum);
  }
  for (size_t i = 0; i < n; ++i) remainder[i] = y[i] - seasonal[i] - trend[i];
  datamunge_free(work);
  windows->seasonal_window = ns;
  windows->trend_window = nt;
  windows->lowpass_window = nl;
  return DATAMUNGE_OK;
}
