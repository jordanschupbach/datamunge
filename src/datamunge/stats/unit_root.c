/** @file unit_root.c
 *  @brief Dickey-Fuller regressions, lag selection, Phillips-Perron corrections and MacKinnon
 *         tables (see unit_root.h).
 */
#include <datamunge/stats/unit_root.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/view.h>
#include <datamunge/linalg/decompositions.h>

#include <math.h>
#include <stddef.h>
#include <string.h>

static const double kSqrt2 = 1.41421356237309504880; /* std::numbers::sqrt2 */
static const double kPi = 3.14159265358979323846;    /* std::numbers::pi */

/** @brief Least squares fit with coefficient standard errors (library-owned arrays). */
typedef struct OlsFit {
  double* coefficients; /* k */
  double* std_errors;   /* k */
  double rss;
  double* residuals; /* n */
} OlsFit;

static void ols_free(OlsFit* f) {
  datamunge_free(f->coefficients);
  datamunge_free(f->std_errors);
  datamunge_free(f->residuals);
  memset(f, 0, sizeof *f);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief Fits y on the columns of the row-major n x k design x. */
static datamunge_status ols(const double* x, size_t n, size_t k, const double* y, OlsFit* fit) {
  memset(fit, 0, sizeof *fit);
  if (n <= k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unit root test: too few observations for the regression");
  datamunge_status st = DATAMUNGE_OK;
  const size_t kk = k ? k : 1;
  double* gram = (double*)datamunge_alloc(kk * kk * sizeof(double));
  double* xty = (double*)datamunge_alloc(kk * sizeof(double));
  double* values = (double*)datamunge_alloc(kk * sizeof(double));
  double* vectors = (double*)datamunge_alloc(kk * kk * sizeof(double));
  double* inverse = (double*)datamunge_alloc(kk * kk * sizeof(double));
  fit->coefficients = (double*)datamunge_alloc(kk * sizeof(double));
  fit->std_errors = (double*)datamunge_alloc(kk * sizeof(double));
  fit->residuals = (double*)datamunge_alloc(n * sizeof(double));
  if (!gram || !xty || !values || !vectors || !inverse || !fit->coefficients || !fit->std_errors || !fit->residuals) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < k * k; ++i) gram[i] = 0, inverse[i] = 0;
  for (size_t a = 0; a < k; ++a) xty[a] = 0;
  for (size_t t = 0; t < n; ++t)
    for (size_t a = 0; a < k; ++a) {
      xty[a] += x[t * k + a] * y[t];
      for (size_t b = 0; b < k; ++b) gram[a * k + b] += x[t * k + a] * x[t * k + b];
    }
  if ((st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(gram, k, k), values,
                                                 datamunge_mat_f64_of(vectors, k, k))) != DATAMUNGE_OK)
    goto done;
  if (!(values[k - 1] > 1e-12 * values[0])) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unit root test: singular regression (constant series?)");
    goto done;
  }
  for (size_t e = 0; e < k; ++e)
    for (size_t a = 0; a < k; ++a)
      for (size_t b = 0; b < k; ++b) inverse[a * k + b] += vectors[a * k + e] * vectors[b * k + e] / values[e];
  for (size_t a = 0; a < k; ++a) {
    fit->coefficients[a] = 0;
    for (size_t b = 0; b < k; ++b) fit->coefficients[a] += inverse[a * k + b] * xty[b];
  }
  fit->rss = 0;
  for (size_t t = 0; t < n; ++t) {
    double f = 0;
    for (size_t a = 0; a < k; ++a) f += x[t * k + a] * fit->coefficients[a];
    fit->residuals[t] = y[t] - f;
    fit->rss += fit->residuals[t] * fit->residuals[t];
  }
  {
    const double s2 = fit->rss / (double)(n - k);
    for (size_t a = 0; a < k; ++a) fit->std_errors[a] = sqrt(s2 * inverse[a * k + a]);
  }
done:
  datamunge_free(gram);
  datamunge_free(xty);
  datamunge_free(values);
  datamunge_free(vectors);
  datamunge_free(inverse);
  if (st != DATAMUNGE_OK) ols_free(fit);
  return st;
}

static int valid_trend(datamunge_stats_UnitRootTrend trend) {
  return trend == DATAMUNGE_STATS_UNIT_ROOT_TREND_NONE || trend == DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT ||
         trend == DATAMUNGE_STATS_UNIT_ROOT_TREND_LINEAR;
}

static datamunge_status invalid_trend(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unit root test: invalid trend");
}

static size_t deterministic_columns(datamunge_stats_UnitRootTrend trend) {
  return trend == DATAMUNGE_STATS_UNIT_ROOT_TREND_NONE ? 0 : (trend == DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT ? 1 : 2);
}

/** @brief Writes the deterministic columns of row t (trend counts from 1); returns how many. */
static size_t add_deterministic(double* row, datamunge_stats_UnitRootTrend trend, size_t t) {
  size_t c = 0;
  if (trend != DATAMUNGE_STATS_UNIT_ROOT_TREND_NONE) row[c++] = 1;
  if (trend == DATAMUNGE_STATS_UNIT_ROOT_TREND_LINEAR) row[c++] = (double)(t + 1);
  return c;
}

static datamunge_status check_series(const double* y, size_t n) {
  int finite = 1;
  for (size_t i = 0; i < n && finite; ++i) finite = isfinite(y[i]);
  if (n < 4 || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unit root test: need at least four finite observations");
  return DATAMUNGE_OK;
}

/** @brief Fits the ADF regression with p lagged differences on responses dy[first..]: rows
 *         y_{t-1}, deterministic terms, lagged differences. */
static datamunge_status adf_fit(const double* dy, size_t ndy, const double* y, size_t p, size_t first,
                                datamunge_stats_UnitRootTrend trend, OlsFit* fit, size_t* nrows) {
  const size_t width = 1 + deterministic_columns(trend) + p;
  const size_t rows = first < ndy ? ndy - first : 0;
  *nrows = rows;
  if (rows <= width) return ols(NULL, rows, width, NULL, fit); /* reports too few observations */
  double* x = (double*)datamunge_alloc(rows * width * sizeof(double));
  double* response = (double*)datamunge_alloc(rows * sizeof(double));
  datamunge_status st;
  if (!x || !response) {
    st = no_memory();
  } else {
    for (size_t r = 0; r < rows; ++r) {
      const size_t t = first + r;
      double* row = x + r * width;
      row[0] = y[t];
      size_t c = 1 + add_deterministic(row + 1, trend, r);
      for (size_t i = 1; i <= p; ++i) row[c++] = dy[t - i];
      response[r] = dy[t];
    }
    st = ols(x, rows, width, response, fit);
  }
  datamunge_free(x);
  datamunge_free(response);
  return st;
}

double datamunge_stats_unit_root_p_value(double tau, datamunge_stats_UnitRootTrend trend) {
  /* MacKinnon (1994) N = 1 coefficients, as tabulated (scaled) in statsmodels. */
  typedef struct Table {
    double max, min, star;
    double small[3];
    double large[4];
  } Table;
  static const Table tables[3] = {
      {INFINITY, -19.04, -1.04, {.6344, 1.2378, .032496}, {.4797, .93557, -.06999, .033066}},
      {2.74, -18.83, -1.61, {2.1659, 1.4412, .038269}, {1.7339, .93202, -.12745, -.010368}},
      {.7, -16.18, -2.89, {3.2512, 1.6047, .049588}, {2.5261, .61654, -.37956, -.060285}},
  };
  if (!valid_trend(trend)) return NAN;
  const Table* c = &tables[(int)trend];
  if (isnan(tau)) return NAN;
  if (tau > c->max) return 1;
  if (tau < c->min) return 0;
  double z;
  if (tau <= c->star)
    z = c->small[0] + tau * (c->small[1] + tau * c->small[2]);
  else
    z = c->large[0] + tau * (c->large[1] + tau * (c->large[2] + tau * c->large[3]));
  return .5 * erfc(-z / kSqrt2);
}

datamunge_status datamunge_stats_unit_root_critical_values(datamunge_stats_UnitRootTrend trend, size_t observations,
                                                           datamunge_stats_UnitRootCriticalValues* out) {
  if (observations == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unit_root_critical_values: need a positive sample size");
  if (!valid_trend(trend)) return invalid_trend();
  /* MacKinnon (2010), Table 2, N = 1: rows 1%, 5%, 10%; columns beta_inf, beta_1, beta_2, beta_3. */
  static const double table[3][3][4] = {
      {{-2.56574, -2.2358, -3.627, 0}, {-1.941, -.2686, -3.365, 31.223}, {-1.61682, .2656, -2.714, 25.364}},
      {{-3.43035, -6.5393, -16.786, -79.433}, {-2.86154, -2.8903, -4.234, -40.04}, {-2.56677, -1.5384, -2.809, 0}},
      {{-3.95877, -9.0531, -28.428, -134.155},
       {-3.41049, -4.3904, -9.036, -45.374},
       {-3.12705, -2.5856, -3.925, -22.38}},
  };
  const double(*rows)[4] = table[(int)trend];
  const double inv = 1 / (double)observations;
  double v[3];
  for (int i = 0; i < 3; ++i) {
    const double* b = rows[i];
    v[i] = b[0] + inv * (b[1] + inv * (b[2] + inv * b[3]));
  }
  out->one_percent = v[0];
  out->five_percent = v[1];
  out->ten_percent = v[2];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_augmented_dickey_fuller(const double* y, size_t n,
                                                         const datamunge_stats_AdfOptions* options,
                                                         datamunge_stats_UnitRootTest* out) {
  datamunge_status st = check_series(y, n);
  if (st != DATAMUNGE_OK) return st;
  if (!valid_trend(options->trend)) return invalid_trend();
  const size_t k = deterministic_columns(options->trend);
  size_t max_lags;
  if (options->has_lags) {
    max_lags = options->lags;
  } else {
    max_lags = (size_t)ceil(12 * pow((double)n / 100, .25));
    const ptrdiff_t cap = (ptrdiff_t)(n / 2) - (ptrdiff_t)k - 1;
    const ptrdiff_t lim = (ptrdiff_t)max_lags < cap ? (ptrdiff_t)max_lags : cap; /* std::min(cap, max_lags) */
    max_lags = (size_t)(0 < lim ? lim : 0);                                        /* std::max(0, .) */
  }
  if (max_lags + k + 3 > n) /* wraps like the C++ original; huge lags then fail in the regression */
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "augmented_dickey_fuller: series too short for the lags");
  double* dy = (double*)datamunge_alloc((n - 1) * sizeof(double));
  OlsFit fit;
  memset(&fit, 0, sizeof fit);
  if (!dy) return no_memory();
  for (size_t t = 0; t + 1 < n; ++t) dy[t] = y[t + 1] - y[t];
  size_t p = max_lags, rows = 0;
  if (options->selection != DATAMUNGE_STATS_LAG_SELECTION_FIXED) {
    double best = INFINITY;
    for (size_t lag = 0; lag <= max_lags; ++lag) {
      if ((st = adf_fit(dy, n - 1, y, lag, max_lags, options->trend, &fit, &rows)) != DATAMUNGE_OK) goto done;
      const double m = (double)rows, params = (double)(1 + k + lag);
      const double llf = -.5 * m * (log(2 * kPi) + log(fit.rss / m) + 1);
      const double ic =
          -2 * llf + (options->selection == DATAMUNGE_STATS_LAG_SELECTION_AIC ? 2 * params : params * log(m));
      ols_free(&fit);
      if (ic < best) {
        best = ic;
        p = lag;
      }
    }
  }
  {
    if ((st = adf_fit(dy, n - 1, y, p, p, options->trend, &fit, &rows)) != DATAMUNGE_OK) goto done;
    datamunge_stats_UnitRootTest r;
    memset(&r, 0, sizeof r);
    r.coefficient = fit.coefficients[0];
    r.statistic = fit.coefficients[0] / fit.std_errors[0];
    r.p_value = datamunge_stats_unit_root_p_value(r.statistic, options->trend);
    r.z_alpha = NAN;
    r.lags = p;
    r.observations = rows;
    if ((st = datamunge_stats_unit_root_critical_values(options->trend, r.observations, &r.critical)) != DATAMUNGE_OK)
      goto done;
    *out = r;
  }
done:
  ols_free(&fit);
  datamunge_free(dy);
  return st;
}

datamunge_status datamunge_stats_phillips_perron(const double* y, size_t n,
                                                 const datamunge_stats_PhillipsPerronOptions* options,
                                                 datamunge_stats_UnitRootTest* out) {
  datamunge_status st = check_series(y, n);
  if (st != DATAMUNGE_OK) return st;
  if (!valid_trend(options->trend)) return invalid_trend();
  const size_t lags = options->has_lags ? options->lags : (size_t)(4 * pow((double)n / 100, .25));
  const size_t width = 1 + deterministic_columns(options->trend);
  const size_t rows = n - 1;
  if (lags >= rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "phillips_perron: more Newey-West lags than observations");
  double* x = (double*)datamunge_alloc(rows * width * sizeof(double));
  OlsFit fit;
  memset(&fit, 0, sizeof fit);
  if (!x) return no_memory();
  for (size_t t = 1; t < n; ++t) {
    double* row = x + (t - 1) * width;
    row[0] = y[t - 1];
    add_deterministic(row + 1, options->trend, t - 1);
  }
  if ((st = ols(x, rows, width, y + 1, &fit)) != DATAMUNGE_OK) goto done;
  {
    const double m = (double)rows, k = (double)width;
    const double* u = fit.residuals;
    const double gamma0 = fit.rss / m;
    double lambda2 = gamma0;
    for (size_t j = 1; j <= lags; ++j) {
      double g = 0;
      for (size_t t = j; t < rows; ++t) g += u[t] * u[t - j];
      lambda2 += 2 * (1 - (double)j / (double)(lags + 1)) * g / m;
    }
    const double s2 = fit.rss / (m - k), s = sqrt(s2);
    const double sigma = fit.std_errors[0], rho = fit.coefficients[0];
    const double lambda = sqrt(lambda2);
    datamunge_stats_UnitRootTest r;
    memset(&r, 0, sizeof r);
    r.coefficient = rho - 1;
    r.statistic = sqrt(gamma0 / lambda2) * ((rho - 1) / sigma) - .5 * ((lambda2 - gamma0) / lambda) * (m * sigma / s);
    r.z_alpha = m * (rho - 1) - .5 * (m * m * sigma * sigma / s2) * (lambda2 - gamma0);
    r.p_value = datamunge_stats_unit_root_p_value(r.statistic, options->trend);
    r.lags = lags;
    r.observations = rows;
    if ((st = datamunge_stats_unit_root_critical_values(options->trend, r.observations, &r.critical)) != DATAMUNGE_OK)
      goto done;
    *out = r;
  }
done:
  ols_free(&fit);
  datamunge_free(x);
  return st;
}

/** @brief sum_{t >= j} e[t] e[t - j]. */
static double lag_product(const double* e, size_t n, size_t j) {
  double s = 0;
  for (size_t t = j; t < n; ++t) s += e[t] * e[t - j];
  return s;
}

datamunge_status datamunge_stats_kpss_test(const double* y, size_t n, const datamunge_stats_KpssOptions* options,
                                           datamunge_stats_KpssTest* out) {
  datamunge_status st = check_series(y, n);
  if (st != DATAMUNGE_OK) return st;
  if (options->trend == DATAMUNGE_STATS_UNIT_ROOT_TREND_NONE)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kpss_test: trend must be constant or linear");
  if (!valid_trend(options->trend)) return invalid_trend();
  const size_t width = deterministic_columns(options->trend);
  double* x = (double*)datamunge_alloc(n * width * sizeof(double));
  OlsFit fit;
  memset(&fit, 0, sizeof fit);
  if (!x) return no_memory();
  for (size_t t = 0; t < n; ++t) add_deterministic(x + t * width, options->trend, t);
  if ((st = ols(x, n, width, y, &fit)) != DATAMUNGE_OK) goto done;
  {
    const double* e = fit.residuals;
    const double nn = (double)n;
    if (!(fit.rss > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kpss_test: residuals are identically zero");
      goto done;
    }
    size_t lags;
    if (options->has_lags) {
      lags = options->lags;
    } else {
      /* Hobijn, Franses and Ooms (1998) automatic bandwidth, as statsmodels. */
      const size_t covlags = (size_t)pow(nn, 2.0 / 9);
      double s0 = fit.rss / nn, s1 = 0;
      for (size_t i = 1; i <= covlags && i < n; ++i) {
        const double p = lag_product(e, n, i) / (nn / 2);
        s0 += p;
        s1 += (double)i * p;
      }
      const double ratio = s1 / s0;
      const double bw = 1.1447 * pow(ratio * ratio, 1.0 / 3) * pow(nn, 1.0 / 3);
      lags = (size_t)(0.0 < bw ? bw : 0.0); /* std::max(0.0, bw) */
    }
    if (n - 1 < lags) lags = n - 1;
    double lambda2 = fit.rss;
    for (size_t j = 1; j <= lags; ++j)
      lambda2 += 2 * lag_product(e, n, j) * (1 - (double)j / (double)(lags + 1));
    lambda2 /= nn;
    double partial = 0, eta = 0;
    for (size_t t = 0; t < n; ++t) {
      partial += e[t];
      eta += partial * partial;
    }
    datamunge_stats_KpssTest r;
    memset(&r, 0, sizeof r);
    r.statistic = eta / (nn * nn) / lambda2;
    r.lags = lags;
    if (options->trend == DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT) {
      const datamunge_stats_KpssCriticalValues c = {.347, .463, .574, .739};
      r.critical = c;
    } else {
      const datamunge_stats_KpssCriticalValues c = {.119, .146, .176, .216};
      r.critical = c;
    }
    const double crit[4] = {r.critical.ten_percent, r.critical.five_percent, r.critical.two_and_a_half_percent,
                            r.critical.one_percent};
    const double level[4] = {.10, .05, .025, .01};
    if (r.statistic <= crit[0]) {
      r.p_value = .10;
      r.p_value_truncated = r.statistic < crit[0];
    } else if (r.statistic >= crit[3]) {
      r.p_value = .01;
      r.p_value_truncated = r.statistic > crit[3];
    } else {
      for (int i = 0; i < 3; ++i)
        if (r.statistic <= crit[i + 1]) {
          const double w = (r.statistic - crit[i]) / (crit[i + 1] - crit[i]);
          r.p_value = level[i] + w * (level[i + 1] - level[i]);
          break;
        }
    }
    *out = r;
  }
done:
  ols_free(&fit);
  datamunge_free(x);
  return st;
}
