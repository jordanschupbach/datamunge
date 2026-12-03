/** @file geostatistics.c
 *  @brief Lag binning, semivariance estimators, variogram models, their least-squares fit, and
 *         kriging (C port of the former geostatistics.cpp).
 */
#include <datamunge/stats/geostatistics.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief pi to double precision. */
#define GEO_PI 3.14159265358979323846

/** @brief Element (i, j) of a read-only view. */
static double at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

/** @brief Whether every element of @p m is finite. */
static int all_finite(datamunge_cmat_f64 m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j)
      if (!isfinite(at(m, i, j))) return 0;
  return 1;
}

/** @brief Allocation-failure status. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

datamunge_stats_VariogramOptions datamunge_stats_VariogramOptions_default(void) {
  datamunge_stats_VariogramOptions o;
  o.cutoff = NAN;
  o.width = NAN;
  o.boundaries = NULL;
  o.boundary_count = 0;
  o.directions = NULL;
  o.direction_count = 0;
  o.angular_tolerance = NAN;
  o.cressie = 0;
  return o;
}

datamunge_stats_VariogramModel datamunge_stats_VariogramModel_default(void) {
  datamunge_stats_VariogramModel m;
  m.kind = DATAMUNGE_STATS_VARIOGRAM_SPHERICAL;
  m.nugget = 0;
  m.partial_sill = 1;
  m.range = 1;
  m.kappa = 0.5;
  return m;
}

datamunge_stats_VariogramFitOptions datamunge_stats_VariogramFitOptions_default(void) {
  datamunge_stats_VariogramFitOptions o;
  o.weighting = DATAMUNGE_STATS_VARIOGRAM_WEIGHT_PAIRS_OVER_DISTANCE_SQUARED;
  o.fit_nugget = 1;
  o.fit_range = 1;
  o.max_iterations = 100;
  return o;
}

datamunge_stats_KrigingOptions datamunge_stats_KrigingOptions_default(void) {
  datamunge_stats_KrigingOptions o;
  o.max_neighbours = 0;
  o.max_distance = INFINITY;
  return o;
}

/* ------------------------------------------------------------------------------------------ */
/* Empirical variogram                                                                         */

datamunge_status datamunge_stats_empirical_variogram(datamunge_cmat_f64 coordinates, const double* values,
                                                     size_t n_values, const datamunge_stats_VariogramOptions* options,
                                                     datamunge_stats_VariogramBin** out, size_t* out_count) {
  const size_t n = coordinates.rows, d = coordinates.cols;
  *out = NULL;
  *out_count = 0;
  if (n < 2 || n_values != n || d == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical_variogram: need at least two located values");
  for (size_t i = 0; i < n_values; ++i)
    if (!isfinite(values[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical_variogram: inputs must be finite");
  if (!all_finite(coordinates))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical_variogram: inputs must be finite");
  if (options->direction_count != 0 && d != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "empirical_variogram: directional variograms need 2-D coordinates");
  double* bounds = NULL;
  size_t nbounds = 0;
  if (options->boundary_count != 0) {
    bounds = (double*)datamunge_calloc(options->boundary_count, sizeof(double));
    if (!bounds) return no_memory();
    memcpy(bounds, options->boundaries, options->boundary_count * sizeof(double));
    nbounds = options->boundary_count;
  } else {
    double cutoff = options->cutoff;
    if (isnan(cutoff)) {
      double diag = 0;
      for (size_t a = 0; a < d; ++a) {
        double lo = at(coordinates, 0, a), hi = lo;
        for (size_t i = 1; i < n; ++i) {
          const double v = at(coordinates, i, a);
          lo = v < lo ? v : lo;
          hi = hi < v ? v : hi;
        }
        diag += (hi - lo) * (hi - lo);
      }
      cutoff = sqrt(diag) / 3;
    }
    const double width = isnan(options->width) ? cutoff / 15 : options->width;
    if (!(cutoff > 0) || !(width > 0) || !isfinite(cutoff))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical_variogram: cutoff and width must be positive");
    const double cnt = ceil(cutoff / width - 1e-9);
    if (!(cnt < (double)(SIZE_MAX / sizeof(double)) - 1)) return no_memory();
    const size_t count = (size_t)cnt;
    bounds = (double*)datamunge_calloc(count + 1, sizeof(double));
    if (!bounds) return no_memory();
    for (size_t k = 0; k <= count; ++k) {
      const double b = (double)k * width;
      bounds[k] = b < cutoff ? b : cutoff;
    }
    nbounds = count + 1;
  }
  datamunge_status st = DATAMUNGE_OK;
  double* sum_d = NULL;
  double* sum_g = NULL;
  size_t* np = NULL;
  datamunge_stats_VariogramBin* bins = NULL;
  size_t nbins = 0, capacity = 0;
  if (nbounds < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical_variogram: need at least two boundaries");
    goto done;
  }
  for (size_t k = 1; k < nbounds; ++k)
    if (!(bounds[k] > bounds[k - 1])) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical_variogram: boundaries must increase");
      goto done;
    }
  {
    const int isotropic = options->direction_count == 0;
    const double iso_dir = 0.0;
    const double* dirs = isotropic ? &iso_dir : options->directions;
    const size_t ndirs = isotropic ? 1 : options->direction_count;
    const double tol =
        isnan(options->angular_tolerance) ? 90.0 / (double)ndirs : options->angular_tolerance;
    if (!isotropic && !(tol > 0 && tol <= 90)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical_variogram: angular tolerance must be in (0, 90]");
      goto done;
    }
    const size_t nb = nbounds - 1;
    sum_d = (double*)datamunge_calloc(nb, sizeof(double));
    sum_g = (double*)datamunge_calloc(nb, sizeof(double));
    np = (size_t*)datamunge_calloc(nb, sizeof(size_t));
    if (!sum_d || !sum_g || !np) {
      st = no_memory();
      goto done;
    }
    for (size_t di = 0; di < ndirs; ++di) {
      const double dir = dirs[di];
      for (size_t k = 0; k < nb; ++k) sum_d[k] = 0.0, sum_g[k] = 0.0, np[k] = 0;
      for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
          double h2 = 0;
          for (size_t a = 0; a < d; ++a)
            h2 += (at(coordinates, i, a) - at(coordinates, j, a)) * (at(coordinates, i, a) - at(coordinates, j, a));
          const double h = sqrt(h2);
          if (!(h > bounds[0]) || h > bounds[nbounds - 1]) continue;
          if (!isotropic) {
            const double dx = at(coordinates, j, 0) - at(coordinates, i, 0);
            const double dy = at(coordinates, j, 1) - at(coordinates, i, 1);
            double az = atan2(dx, dy) * 180 / GEO_PI; /* clockwise from north */
            az = fmod(az + 360.0, 180.0);
            double diff = fabs(az - fmod(fmod(dir, 180.0) + 180.0, 180.0));
            const double other = 180 - diff;
            diff = other < diff ? other : diff;
            if (diff > tol + 1e-12) continue;
          }
          /* first boundary in bounds[1..] that is >= h */
          size_t lo = 1, hi = nbounds;
          while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (bounds[mid] < h)
              lo = mid + 1;
            else
              hi = mid;
          }
          const size_t k = lo - 1;
          const double diff = values[i] - values[j];
          sum_d[k] += h;
          sum_g[k] += options->cressie ? sqrt(fabs(diff)) : diff * diff;
          ++np[k];
        }
      for (size_t k = 0; k < nb; ++k) {
        if (np[k] == 0) continue;
        if (nbins == capacity) {
          const size_t next = capacity ? 2 * capacity : 16;
          datamunge_stats_VariogramBin* grown = (datamunge_stats_VariogramBin*)datamunge_realloc(
              bins, next * sizeof(datamunge_stats_VariogramBin));
          if (!grown) {
            st = no_memory();
            goto done;
          }
          bins = grown;
          capacity = next;
        }
        datamunge_stats_VariogramBin b;
        const double m = (double)np[k];
        b.distance = sum_d[k] / m;
        b.pairs = np[k];
        b.gamma = options->cressie ? pow(sum_g[k] / m, 4) / (2 * (0.457 + 0.494 / m)) : sum_g[k] / (2 * m);
        b.direction = isotropic ? NAN : dir;
        b.lower = bounds[k];
        b.upper = bounds[k + 1];
        bins[nbins++] = b;
      }
    }
  }
done:
  datamunge_free(bounds);
  datamunge_free(sum_d);
  datamunge_free(sum_g);
  datamunge_free(np);
  if (st != DATAMUNGE_OK) {
    datamunge_free(bins);
    return st;
  }
  if (!bins) {
    bins = (datamunge_stats_VariogramBin*)datamunge_alloc(sizeof(datamunge_stats_VariogramBin));
    if (!bins) return no_memory();
  }
  *out = bins;
  *out_count = nbins;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------------------------------ */
/* Variogram models                                                                            */

/** @brief Checks the parameters of a variogram model. */
static datamunge_status validate_model(const datamunge_stats_VariogramModel* m) {
  if (!(m->nugget >= 0) || !(m->partial_sill >= 0) || !(m->range > 0) || !isfinite(m->range) ||
      (m->kind == DATAMUNGE_STATS_VARIOGRAM_MATERN && !(m->kappa > 0)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "variogram model: need nonnegative sills, a positive range and kappa");
  return DATAMUNGE_OK;
}

/** @brief log(cosh(y)) for y >= 0 without overflow. */
static long double log_cosh(long double y) { return y + log1pl(expl(-2 * y)) - 0.693147180559945309417232121458176568L; }

/** @brief Modified Bessel function of the second kind K_nu(x) for nu > 0, 0 < x <= 700.
 *
 *  Trapezoidal rule on K_nu(x) = int_0^inf exp(-x cosh t) cosh(nu t) dt. The integrand is analytic
 *  in a strip around the real axis and decays double-exponentially, so the rule converges
 *  geometrically in 1/h; the step shrinks like 1/sqrt(hypot(x, nu)) to follow the width of the
 *  integrand's peak. Evaluated in long double with exp(-x) factored out. Summation stops past the
 *  peak once the terms no longer affect the sum. */
static double bessel_k(double nu, double x) {
  if (isnan(x) || isnan(nu)) return NAN;
  if (!(x > 0) || isinf(nu)) return INFINITY; /* K diverges at 0 and as nu grows */
  const long double X = x, N = nu;
  const long double r = hypotl(X, N);
  const long double h = r > 25 ? 0.5L / sqrtl(r) : 0.1L;
  long double sum = 0.5L, prev = 1.0L;
  for (long k = 1; k < 10000000L; ++k) {
    const long double t = (long double)k * h;
    const long double s = sinhl(t / 2);
    const long double f = expl(-X * 2 * s * s + log_cosh(N * t));
    sum += f;
    if (isinf(sum)) break;
    if (f < prev && f <= sum * 1e-22L) break;
    prev = f;
  }
  return (double)(h * sum * expl(-X));
}

/** @brief Unit-sill shape of the structured component at lag h > 0. */
static double unit_shape(int kind, double h, double range, double kappa) {
  const double u = h / range;
  switch (kind) {
    case DATAMUNGE_STATS_VARIOGRAM_SPHERICAL:
      return u >= 1 ? 1.0 : 1.5 * u - 0.5 * u * u * u;
    case DATAMUNGE_STATS_VARIOGRAM_EXPONENTIAL:
      return 1 - exp(-u);
    case DATAMUNGE_STATS_VARIOGRAM_GAUSSIAN:
      return 1 - exp(-u * u);
    case DATAMUNGE_STATS_VARIOGRAM_MATERN: {
      if (u > 700) return 1.0;
      const double c = pow(u, kappa) * bessel_k(kappa, u) / (pow(2.0, kappa - 1) * tgamma(kappa));
      const double v = 1 - c;
      const double t = v < 0.0 ? 0.0 : v;
      return 1.0 < t ? 1.0 : t;
    }
    default:
      return 1.0;
  }
}

/** @brief gamma(h) of a validated model. */
static datamunge_status model_value(const datamunge_stats_VariogramModel* model, double h, double* out) {
  DATAMUNGE_TRY(validate_model(model));
  if (!(h >= 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "variogram_model_value: lag must be nonnegative");
  if (h == 0) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  *out = model->nugget + model->partial_sill * unit_shape(model->kind, h, model->range, model->kappa);
  return DATAMUNGE_OK;
}

/** @brief C(h) of a validated model. */
static datamunge_status model_covariance(const datamunge_stats_VariogramModel* model, double h, double* out) {
  DATAMUNGE_TRY(validate_model(model));
  if (!(h >= 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "variogram_model_covariance: lag must be nonnegative");
  if (h == 0) {
    *out = model->nugget + model->partial_sill;
    return DATAMUNGE_OK;
  }
  *out = model->partial_sill * (1 - unit_shape(model->kind, h, model->range, model->kappa));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_variogram_model_value(const datamunge_stats_VariogramModel* model, double h,
                                                       double* out) {
  return model_value(model, h, out);
}

datamunge_status datamunge_stats_variogram_model_covariance(const datamunge_stats_VariogramModel* model, double h,
                                                            double* out) {
  return model_covariance(model, h, out);
}

/* ------------------------------------------------------------------------------------------ */
/* Variogram fit                                                                               */

/** @brief Sills and weighted SSE at a fixed range. */
typedef struct SillFit {
  double nugget;       /**< Nugget. */
  double partial_sill; /**< Partial sill. */
  double sse;          /**< Weighted SSE. */
} SillFit;

/** @brief Weighted SSE of y = c0 + c1 a. */
static double sill_sse(const double* a, const double* y, const double* w, size_t n, double c0, double c1) {
  double s = 0;
  for (size_t j = 0; j < n; ++j) s += w[j] * (y[j] - c0 - c1 * a[j]) * (y[j] - c0 - c1 * a[j]);
  return s;
}

/** @brief Replaces @p best by (c0, c1) when feasible and better. */
static void sill_consider(SillFit* best, const double* a, const double* y, const double* w, size_t n, double c0,
                          double c1) {
  if (!(c0 >= 0) || !(c1 >= 0) || !isfinite(c0) || !isfinite(c1)) return;
  const double s = sill_sse(a, y, w, n, c0, c1);
  if (s < best->sse) {
    best->nugget = c0;
    best->partial_sill = c1;
    best->sse = s;
  }
}

/** @brief max(0, v) as std::max(0.0, v). */
static double max0(double v) { return 0.0 < v ? v : 0.0; }

/** @brief Nonnegative weighted least squares for y = c0 + c1 a, with c0 optionally fixed. */
static SillFit nonnegative_sills(const double* a, const double* y, const double* w, size_t n, int fit_nugget,
                                 double fixed_nugget) {
  SillFit best;
  best.nugget = 0;
  best.partial_sill = 0;
  best.sse = INFINITY;
  double sw = 0, sa = 0, sy = 0, saa = 0, say = 0;
  for (size_t j = 0; j < n; ++j) {
    sw += w[j];
    sa += w[j] * a[j];
    sy += w[j] * y[j];
    saa += w[j] * a[j] * a[j];
    say += w[j] * a[j] * y[j];
  }
  if (!fit_nugget) {
    sill_consider(&best, a, y, w, n, fixed_nugget, saa > 0 ? max0((say - fixed_nugget * sa) / saa) : 0.0);
    return best;
  }
  const double det = sw * saa - sa * sa;
  if (det > 1e-12 * sw * saa) sill_consider(&best, a, y, w, n, (saa * sy - sa * say) / det, (sw * say - sa * sy) / det);
  sill_consider(&best, a, y, w, n, 0.0, saa > 0 ? max0(say / saa) : 0.0);
  sill_consider(&best, a, y, w, n, max0(sy / sw), 0.0);
  return best;
}

/** @brief Shared state of the range profile. */
typedef struct Profile {
  const double* h;                               /**< Bin distances. */
  const double* y;                               /**< Empirical semivariances. */
  const double* w;                               /**< Weights. */
  double* a;                                     /**< Shape workspace. */
  size_t n;                                      /**< Bins. */
  const datamunge_stats_VariogramModel* initial; /**< Shape, kappa and fixed values. */
  int fit_nugget;                                /**< Whether the nugget is estimated. */
} Profile;

/** @brief Sills at a given range. */
static SillFit profile_at(const Profile* p, double range) {
  for (size_t j = 0; j < p->n; ++j) p->a[j] = unit_shape(p->initial->kind, p->h[j], range, p->initial->kappa);
  return nonnegative_sills(p->a, p->y, p->w, p->n, p->fit_nugget, p->initial->nugget);
}

/** @brief Profile fit over the range for fixed weights. */
static void profile_fit(const Profile* p, int fit_range, datamunge_stats_VariogramModel* model, double* sse) {
  double range = p->initial->range;
  if (fit_range) {
    double hmin = p->h[0], hmax = p->h[0];
    for (size_t j = 1; j < p->n; ++j) {
      if (p->h[j] < hmin) hmin = p->h[j];
      if (hmax < p->h[j]) hmax = p->h[j];
    }
    const double lo = log(hmin / 10), hi = log(10 * hmax);
    enum { grid = 400 };
    size_t best_k = 0;
    double best = INFINITY;
    double lr[grid];
    for (int k = 0; k < grid; ++k) {
      lr[k] = lo + (hi - lo) * k / (grid - 1);
      const double s = profile_at(p, exp(lr[k])).sse;
      if (s < best) best = s, best_k = (size_t)k;
    }
    const size_t right_k = best_k + 1 < (size_t)(grid - 1) ? best_k + 1 : (size_t)(grid - 1);
    double left = lr[best_k == 0 ? 0 : best_k - 1], right = lr[right_k];
    const double g = (sqrt(5.0) - 1) / 2;
    double x1 = right - g * (right - left), x2 = left + g * (right - left);
    double f1 = profile_at(p, exp(x1)).sse, f2 = profile_at(p, exp(x2)).sse;
    while (right - left > 1e-13) {
      if (f1 <= f2) {
        right = x2, x2 = x1, f2 = f1;
        x1 = right - g * (right - left);
        f1 = profile_at(p, exp(x1)).sse;
      } else {
        left = x1, x1 = x2, f1 = f2;
        x2 = left + g * (right - left);
        f2 = profile_at(p, exp(x2)).sse;
      }
    }
    range = exp(f1 <= f2 ? x1 : x2);
    if (profile_at(p, range).sse > best) range = exp(lr[best_k]);
  }
  const SillFit s = profile_at(p, range);
  *model = *p->initial;
  model->nugget = s.nugget;
  model->partial_sill = s.partial_sill;
  model->range = range;
  *sse = s.sse;
}

/** @brief Sets the fit weights for model @p m. */
static datamunge_status set_weights(int weighting, const double* h, const double* np, double* w, size_t n,
                                    const datamunge_stats_VariogramModel* m) {
  for (size_t j = 0; j < n; ++j) {
    switch (weighting) {
      case DATAMUNGE_STATS_VARIOGRAM_WEIGHT_PAIRS:
        w[j] = np[j];
        break;
      case DATAMUNGE_STATS_VARIOGRAM_WEIGHT_UNIFORM:
        w[j] = 1;
        break;
      case DATAMUNGE_STATS_VARIOGRAM_WEIGHT_PAIRS_OVER_DISTANCE_SQUARED:
        w[j] = np[j] / (h[j] * h[j]);
        break;
      case DATAMUNGE_STATS_VARIOGRAM_WEIGHT_CRESSIE: {
        double g = 0;
        DATAMUNGE_TRY(model_value(m, h[j], &g));
        w[j] = g > 0 ? np[j] / (g * g) : np[j] / 1e-300;
        break;
      }
      default:
        break;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_variogram(const datamunge_stats_VariogramBin* bins, size_t bin_count,
                                               const datamunge_stats_VariogramModel* initial,
                                               const datamunge_stats_VariogramFitOptions* options,
                                               datamunge_stats_VariogramFit* out) {
  DATAMUNGE_TRY(validate_model(initial));
  if (bin_count < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_variogram: need at least two bins");
  for (size_t j = 0; j < bin_count; ++j) {
    const datamunge_stats_VariogramBin* b = &bins[j];
    if (!(b->distance > 0) || !isfinite(b->distance) || !isfinite(b->gamma) || b->pairs == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "fit_variogram: bins need positive distances, finite gamma and pairs");
  }
  double* buf = (double*)datamunge_calloc(bin_count, 5 * sizeof(double));
  if (!buf || bin_count > SIZE_MAX / 5 / sizeof(double)) {
    datamunge_free(buf);
    return no_memory();
  }
  double *h = buf, *y = buf + bin_count, *np = buf + 2 * bin_count, *w = buf + 3 * bin_count,
         *a = buf + 4 * bin_count;
  for (size_t j = 0; j < bin_count; ++j) {
    h[j] = bins[j].distance;
    y[j] = bins[j].gamma;
    np[j] = (double)bins[j].pairs;
  }
  Profile p;
  p.h = h;
  p.y = y;
  p.w = w;
  p.a = a;
  p.n = bin_count;
  p.initial = initial;
  p.fit_nugget = options->fit_nugget != 0;
  datamunge_stats_VariogramFit res;
  res.iterations = 0;
  res.converged = 1;
  datamunge_status st = set_weights(options->weighting, h, np, w, bin_count, initial);
  if (st != DATAMUNGE_OK) goto fail;
  datamunge_stats_VariogramModel model;
  double sse;
  profile_fit(&p, options->fit_range != 0, &model, &sse);
  res.iterations = 1;
  if (options->weighting == DATAMUNGE_STATS_VARIOGRAM_WEIGHT_CRESSIE) {
    res.converged = 0;
    for (size_t it = 1; it < options->max_iterations; ++it) {
      st = set_weights(options->weighting, h, np, w, bin_count, &model);
      if (st != DATAMUNGE_OK) goto fail;
      datamunge_stats_VariogramModel next;
      double next_sse;
      profile_fit(&p, options->fit_range != 0, &next, &next_sse);
      ++res.iterations;
      const double change = fabs(next.nugget - model.nugget) + fabs(next.partial_sill - model.partial_sill) +
                            fabs(next.range - model.range) / next.range;
      model = next;
      sse = next_sse;
      if (change < 1e-9) {
        res.converged = 1;
        break;
      }
    }
  }
  res.model = model;
  res.weighted_sse = sse;
  datamunge_free(buf);
  *out = res;
  return DATAMUNGE_OK;
fail:
  datamunge_free(buf);
  return st;
}

/* ------------------------------------------------------------------------------------------ */
/* Kriging                                                                                     */

/** @brief Euclidean distance between row i of a and row j of b (over a's columns). */
static double row_distance(datamunge_cmat_f64 a, size_t i, datamunge_cmat_f64 b, size_t j) {
  double s = 0;
  for (size_t k = 0; k < a.cols; ++k) s += (at(a, i, k) - at(b, j, k)) * (at(a, i, k) - at(b, j, k));
  return sqrt(s);
}

/** @brief A factored kriging system on a subset of observations (row-major buffers). */
typedef struct KrigingSystem {
  size_t* index;  /**< Observations in the system (owned). */
  size_t k;       /**< Number of observations. */
  double* L;      /**< k x k Cholesky factor of the covariance among them. */
  double* cix;    /**< C^{-1} X (k x p). */
  double* G;      /**< p x p Cholesky factor of X' C^{-1} X. */
  double* beta;   /**< p GLS trend coefficients. */
  double* rw;     /**< C^{-1}(z - X beta) or C^{-1}(z - mean). */
  double mean;    /**< Known mean (simple kriging). */
  size_t p;       /**< Trend columns (0 for simple kriging). */
} KrigingSystem;

/** @brief Releases a kriging system. */
static void system_free(KrigingSystem* s) {
  datamunge_free(s->index);
  datamunge_free(s->L);
  datamunge_free(s->cix);
  datamunge_free(s->G);
  datamunge_free(s->beta);
  datamunge_free(s->rw);
  memset(s, 0, sizeof *s);
}

/** @brief Builds and factors the kriging system; takes ownership of @p index. */
static datamunge_status build_system(datamunge_cmat_f64 xy, const double* z, datamunge_cmat_f64 x, size_t* index,
                                     size_t k, const datamunge_stats_VariogramModel* model, double mean,
                                     KrigingSystem* s) {
  memset(s, 0, sizeof *s);
  s->index = index;
  s->k = k;
  s->p = x.cols;
  s->mean = mean;
  const size_t p = s->p;
  datamunge_status st = DATAMUNGE_OK;
  double* cov = NULL;
  double* zz = NULL;
  double* xs = NULL;
  double* gm = NULL;
  double* rhs = NULL;
  if (k != 0 && k > SIZE_MAX / sizeof(double) / k) {
    st = no_memory();
    goto done;
  }
  cov = (double*)datamunge_calloc(k * k, sizeof(double));
  s->L = (double*)datamunge_calloc(k * k, sizeof(double));
  zz = (double*)datamunge_calloc(k, sizeof(double));
  s->rw = (double*)datamunge_calloc(k, sizeof(double));
  if (!cov || !s->L || !zz || !s->rw) {
    st = no_memory();
    goto done;
  }
  for (size_t a = 0; a < k; ++a)
    for (size_t b = 0; b <= a; ++b) {
      double c = 0;
      st = model_covariance(model, row_distance(xy, s->index[a], xy, s->index[b]), &c);
      if (st != DATAMUNGE_OK) goto done;
      cov[a * k + b] = cov[b * k + a] = c;
    }
  {
    int ok = 0;
    st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(cov, k, k), datamunge_mat_f64_of(s->L, k, k), &ok);
    if (st != DATAMUNGE_OK) goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "kriging: covariance matrix is not positive definite (duplicate locations?)");
      goto done;
    }
  }
  const datamunge_cmat_f64 Lv = datamunge_cmat_f64_of(s->L, k, k);
  for (size_t a = 0; a < k; ++a) zz[a] = z[s->index[a]];
  if (p == 0) {
    for (size_t a = 0; a < k; ++a) zz[a] -= mean;
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(Lv, 1, datamunge_cvec_f64_of(zz, k),
                                                          datamunge_vec_f64_of(s->rw, k));
    goto done;
  }
  xs = (double*)datamunge_calloc(k, p * sizeof(double));
  s->cix = (double*)datamunge_calloc(k, p * sizeof(double));
  gm = (double*)datamunge_calloc(p, p * sizeof(double));
  s->G = (double*)datamunge_calloc(p, p * sizeof(double));
  rhs = (double*)datamunge_calloc(p, sizeof(double));
  s->beta = (double*)datamunge_calloc(p, sizeof(double));
  if (!xs || !s->cix || !gm || !s->G || !rhs || !s->beta) {
    st = no_memory();
    goto done;
  }
  for (size_t a = 0; a < k; ++a)
    for (size_t j = 0; j < p; ++j) xs[a * p + j] = at(x, s->index[a], j);
  st = datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(Lv, 1, datamunge_cmat_f64_of(xs, k, p),
                                                               datamunge_mat_f64_of(s->cix, k, p));
  if (st != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < p; ++i) {
    for (size_t j = 0; j < p; ++j) {
      double v = 0;
      for (size_t a = 0; a < k; ++a) v += xs[a * p + i] * s->cix[a * p + j];
      gm[i * p + j] = v;
    }
    for (size_t a = 0; a < k; ++a) rhs[i] += s->cix[a * p + i] * zz[a];
  }
  {
    int ok = 0;
    st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(gm, p, p), datamunge_mat_f64_of(s->G, p, p), &ok);
    if (st != DATAMUNGE_OK) goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "kriging: the trend design is singular within the neighbourhood");
      goto done;
    }
  }
  st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(s->G, p, p), 1,
                                                        datamunge_cvec_f64_of(rhs, p),
                                                        datamunge_vec_f64_of(s->beta, p));
  if (st != DATAMUNGE_OK) goto done;
  for (size_t a = 0; a < k; ++a)
    for (size_t j = 0; j < p; ++j) zz[a] -= xs[a * p + j] * s->beta[j];
  st = datamunge_linalg_CholeskyDecomposition_solve_f64(Lv, 1, datamunge_cvec_f64_of(zz, k),
                                                        datamunge_vec_f64_of(s->rw, k));
done:
  datamunge_free(cov);
  datamunge_free(zz);
  datamunge_free(xs);
  datamunge_free(gm);
  datamunge_free(rhs);
  if (st != DATAMUNGE_OK) system_free(s);
  return st;
}

/** @brief Prediction and variance at target row @p t from a factored system. */
static datamunge_status predict(const KrigingSystem* s, datamunge_cmat_f64 xy, datamunge_cmat_f64 target, size_t t,
                                const double* x0, const datamunge_stats_VariogramModel* model, double* pred_out,
                                double* var_out) {
  const size_t k = s->k, p = s->p;
  datamunge_status st = DATAMUNGE_OK;
  double* c0 = (double*)datamunge_calloc(k, sizeof(double));
  double* cic0 = (double*)datamunge_calloc(k, sizeof(double));
  double* u = (double*)datamunge_calloc(p, sizeof(double));
  double* gu = (double*)datamunge_calloc(p, sizeof(double));
  if (!c0 || !cic0 || !u || !gu) {
    st = no_memory();
    goto done;
  }
  for (size_t a = 0; a < k; ++a) {
    st = model_covariance(model, row_distance(target, t, xy, s->index[a]), &c0[a]);
    if (st != DATAMUNGE_OK) goto done;
  }
  double pred = p == 0 ? s->mean : 0.0;
  for (size_t j = 0; j < p; ++j) pred += x0[j] * s->beta[j];
  for (size_t a = 0; a < k; ++a) pred += c0[a] * s->rw[a];
  st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(s->L, k, k), 1,
                                                        datamunge_cvec_f64_of(c0, k), datamunge_vec_f64_of(cic0, k));
  if (st != DATAMUNGE_OK) goto done;
  double var;
  st = model_covariance(model, 0.0, &var);
  if (st != DATAMUNGE_OK) goto done;
  for (size_t a = 0; a < k; ++a) var -= c0[a] * cic0[a];
  if (p > 0) {
    for (size_t j = 0; j < p; ++j) u[j] = x0[j];
    for (size_t j = 0; j < p; ++j)
      for (size_t a = 0; a < k; ++a) u[j] -= s->cix[a * p + j] * c0[a];
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(s->G, p, p), 1,
                                                          datamunge_cvec_f64_of(u, p), datamunge_vec_f64_of(gu, p));
    if (st != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < p; ++j) var += u[j] * gu[j];
  }
  *pred_out = pred;
  *var_out = max0(var);
done:
  datamunge_free(c0);
  datamunge_free(cic0);
  datamunge_free(u);
  datamunge_free(gu);
  return st;
}

/** @brief A candidate neighbour: distance and observation index. */
typedef struct Neighbour {
  double h;  /**< Distance to the target. */
  size_t i;  /**< Observation index. */
} Neighbour;

/** @brief Orders neighbours by (distance, index); the keys are distinct. */
static int neighbour_cmp(const void* pa, const void* pb) {
  const Neighbour* a = (const Neighbour*)pa;
  const Neighbour* b = (const Neighbour*)pb;
  if (a->h < b->h) return -1;
  if (b->h < a->h) return 1;
  return a->i < b->i ? -1 : (b->i < a->i ? 1 : 0);
}

/** @brief Orders indices increasingly (distinct values). */
static int index_cmp(const void* pa, const void* pb) {
  const size_t a = *(const size_t*)pa, b = *(const size_t*)pb;
  return a < b ? -1 : (b < a ? 1 : 0);
}

/** @brief Nearest observations to target row @p t within the distance limit, excluding @p exclude;
 *  @p out receives a library-allocated increasing index list. */
static datamunge_status neighbours(datamunge_cmat_f64 xy, datamunge_cmat_f64 target, size_t t,
                                   const datamunge_stats_KrigingOptions* options, size_t exclude, size_t** out,
                                   size_t* count) {
  Neighbour* d = (Neighbour*)datamunge_calloc(xy.rows, sizeof(Neighbour));
  if (!d) return no_memory();
  size_t nd = 0;
  for (size_t i = 0; i < xy.rows; ++i) {
    if (i == exclude) continue;
    const double h = row_distance(target, t, xy, i);
    if (h <= options->max_distance) {
      d[nd].h = h;
      d[nd].i = i;
      ++nd;
    }
  }
  const size_t keep =
      options->max_neighbours == 0 ? nd : (options->max_neighbours < nd ? options->max_neighbours : nd);
  qsort(d, nd, sizeof(Neighbour), neighbour_cmp);
  size_t* idx = (size_t*)datamunge_calloc(keep, sizeof(size_t));
  if (!idx) {
    datamunge_free(d);
    return no_memory();
  }
  for (size_t a = 0; a < keep; ++a) idx[a] = d[a].i;
  datamunge_free(d);
  qsort(idx, keep, sizeof(size_t), index_cmp);
  *out = idx;
  *count = keep;
  return DATAMUNGE_OK;
}

void datamunge_stats_KrigingResult_clear(datamunge_stats_KrigingResult* r) {
  if (!r) return;
  datamunge_free(r->prediction);
  datamunge_free(r->variance);
  datamunge_free(r->trend_coefficients);
  memset(r, 0, sizeof *r);
}

/** @brief Shared driver for simple (p = 0), ordinary and universal kriging. */
static datamunge_status krige(datamunge_cmat_f64 xy, const double* z, size_t nz, datamunge_cmat_f64 x,
                              datamunge_cmat_f64 targets, datamunge_cmat_f64 x_targets,
                              const datamunge_stats_VariogramModel* model, double mean,
                              const datamunge_stats_KrigingOptions* options, datamunge_stats_KrigingResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate_model(model));
  const size_t n = xy.rows, m = targets.rows, p = x.cols;
  if (n == 0 || nz != n || targets.cols != xy.cols || xy.cols == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kriging: observations, values and targets must match");
  if ((p > 0 && x.rows != n) || x_targets.cols != p || (p > 0 && x_targets.rows != m))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kriging: trend designs must match the observations and targets");
  int finite = 1;
  for (size_t i = 0; i < nz && finite; ++i) finite = isfinite(z[i]) != 0;
  if (!finite || !all_finite(xy) || !all_finite(targets) || !all_finite(x) || !all_finite(x_targets) ||
      !isfinite(mean))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kriging: inputs must be finite");
  if (!(options->max_distance > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kriging: max_distance must be positive");
  datamunge_status st = DATAMUNGE_OK;
  double* x0 = (double*)datamunge_calloc(p, sizeof(double));
  out->prediction = (double*)datamunge_calloc(m, sizeof(double));
  out->variance = (double*)datamunge_calloc(m, sizeof(double));
  if (!x0 || !out->prediction || !out->variance) {
    st = no_memory();
    goto done;
  }
  out->count = m;
  for (size_t t = 0; t < m; ++t) out->prediction[t] = out->variance[t] = NAN;
  const int local = (options->max_neighbours > 0 && options->max_neighbours < n) || isfinite(options->max_distance);
  if ((p > 0 && n >= p) || !local) {
    size_t* all = (size_t*)datamunge_calloc(n, sizeof(size_t));
    if (!all) {
      st = no_memory();
      goto done;
    }
    for (size_t i = 0; i < n; ++i) all[i] = i;
    KrigingSystem global;
    st = build_system(xy, z, x, all, n, model, mean, &global);
    if (st != DATAMUNGE_OK) goto done;
    const int fill_trend = p > 0 && n >= p;
    if (fill_trend) {
      out->trend_coefficients = (double*)datamunge_calloc(p, sizeof(double));
      if (!out->trend_coefficients) {
        system_free(&global);
        st = no_memory();
        goto done;
      }
      memcpy(out->trend_coefficients, global.beta, p * sizeof(double));
      out->trend_count = p;
    }
    if (!local)
      for (size_t t = 0; t < m; ++t) {
        if (fill_trend)
          for (size_t j = 0; j < p; ++j) x0[j] = at(x_targets, t, j);
        st = predict(&global, xy, targets, t, x0, model, &out->prediction[t], &out->variance[t]);
        if (st != DATAMUNGE_OK) break;
      }
    system_free(&global);
    if (st != DATAMUNGE_OK) goto done;
  }
  if (local)
    for (size_t t = 0; t < m; ++t) {
      size_t* idx = NULL;
      size_t k = 0;
      st = neighbours(xy, targets, t, options, n, &idx, &k);
      if (st != DATAMUNGE_OK) goto done;
      if (k < (p > 1 ? p : 1)) {
        datamunge_free(idx);
        continue;
      }
      for (size_t j = 0; j < p; ++j) x0[j] = at(x_targets, t, j);
      KrigingSystem s;
      st = build_system(xy, z, x, idx, k, model, mean, &s);
      if (st != DATAMUNGE_OK) goto done;
      st = predict(&s, xy, targets, t, x0, model, &out->prediction[t], &out->variance[t]);
      system_free(&s);
      if (st != DATAMUNGE_OK) goto done;
    }
done:
  datamunge_free(x0);
  if (st != DATAMUNGE_OK) datamunge_stats_KrigingResult_clear(out);
  return st;
}

/** @brief An n x 1 view of ones (the ordinary-kriging trend), backed by one shared element. */
static datamunge_cmat_f64 ones(size_t n) {
  static const double one = 1.0;
  datamunge_cmat_f64 v;
  v.data = &one;
  v.rows = n;
  v.cols = 1;
  v.row_stride = 0;
  v.col_stride = 0;
  return v;
}

/** @brief An n x 0 view (no trend). */
static datamunge_cmat_f64 none(size_t n) {
  static const double dummy = 0.0;
  datamunge_cmat_f64 v;
  v.data = &dummy;
  v.rows = n;
  v.cols = 0;
  v.row_stride = 0;
  v.col_stride = 1;
  return v;
}

datamunge_status datamunge_stats_simple_kriging(datamunge_cmat_f64 coordinates, const double* values, size_t n_values,
                                                datamunge_cmat_f64 targets, const datamunge_stats_VariogramModel* model,
                                                double mean, const datamunge_stats_KrigingOptions* options,
                                                datamunge_stats_KrigingResult* out) {
  return krige(coordinates, values, n_values, none(coordinates.rows), targets, none(targets.rows), model, mean,
               options, out);
}

datamunge_status datamunge_stats_ordinary_kriging(datamunge_cmat_f64 coordinates, const double* values,
                                                  size_t n_values, datamunge_cmat_f64 targets,
                                                  const datamunge_stats_VariogramModel* model,
                                                  const datamunge_stats_KrigingOptions* options,
                                                  datamunge_stats_KrigingResult* out) {
  return krige(coordinates, values, n_values, ones(coordinates.rows), targets, ones(targets.rows), model, 0.0,
               options, out);
}

datamunge_status datamunge_stats_universal_kriging(datamunge_cmat_f64 coordinates, const double* values,
                                                   size_t n_values, datamunge_cmat_f64 trend,
                                                   datamunge_cmat_f64 targets, datamunge_cmat_f64 target_trend,
                                                   const datamunge_stats_VariogramModel* model,
                                                   const datamunge_stats_KrigingOptions* options,
                                                   datamunge_stats_KrigingResult* out) {
  memset(out, 0, sizeof *out);
  if (trend.cols == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "universal_kriging: the trend needs at least one column");
  return krige(coordinates, values, n_values, trend, targets, target_trend, model, 0.0, options, out);
}

void datamunge_stats_KrigingCrossValidation_clear(datamunge_stats_KrigingCrossValidation* cv) {
  if (!cv) return;
  datamunge_free(cv->prediction);
  datamunge_free(cv->variance);
  datamunge_free(cv->residual);
  datamunge_free(cv->zscore);
  memset(cv, 0, sizeof *cv);
}

datamunge_status datamunge_stats_kriging_cross_validation(datamunge_cmat_f64 coordinates, const double* values,
                                                          size_t n_values, const datamunge_stats_VariogramModel* model,
                                                          datamunge_cmat_f64 trend,
                                                          const datamunge_stats_KrigingOptions* options,
                                                          datamunge_stats_KrigingCrossValidation* out) {
  memset(out, 0, sizeof *out);
  const size_t n = coordinates.rows;
  if (n < 3 || n_values != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kriging_cross_validation: need three or more observations");
  const datamunge_cmat_f64 x = trend.rows == 0 ? ones(n) : trend;
  if (x.rows != n || x.cols == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "kriging_cross_validation: trend rows must match the observations");
  const size_t p = x.cols, d = coordinates.cols;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_KrigingCrossValidation cv;
  memset(&cv, 0, sizeof cv);
  size_t* keep = (size_t*)datamunge_calloc(n - 1, sizeof(size_t));
  double* xy = (double*)datamunge_calloc(n - 1, d * sizeof(double));
  double* xs = (double*)datamunge_calloc(n - 1, p * sizeof(double));
  double* target = (double*)datamunge_calloc(d, sizeof(double));
  double* x0 = (double*)datamunge_calloc(p, sizeof(double));
  double* z = (double*)datamunge_calloc(n - 1, sizeof(double));
  cv.prediction = (double*)datamunge_calloc(n, sizeof(double));
  cv.variance = (double*)datamunge_calloc(n, sizeof(double));
  cv.residual = (double*)datamunge_calloc(n, sizeof(double));
  cv.zscore = (double*)datamunge_calloc(n, sizeof(double));
  if ((d != 0 && d > SIZE_MAX / sizeof(double)) || p > SIZE_MAX / sizeof(double) || !keep || !xy || !xs || !target ||
      !x0 || !z || !cv.prediction || !cv.variance || !cv.residual || !cv.zscore) {
    st = no_memory();
    goto done;
  }
  cv.count = n;
  for (size_t i = 0; i < n; ++i) {
    size_t nk = 0;
    for (size_t j = 0; j < n; ++j)
      if (j != i) keep[nk++] = j;
    for (size_t a = 0; a < n - 1; ++a) {
      for (size_t k = 0; k < d; ++k) xy[a * d + k] = at(coordinates, keep[a], k);
      for (size_t k = 0; k < p; ++k) xs[a * p + k] = at(x, keep[a], k);
      z[a] = values[keep[a]];
    }
    for (size_t k = 0; k < d; ++k) target[k] = at(coordinates, i, k);
    for (size_t k = 0; k < p; ++k) x0[k] = at(x, i, k);
    datamunge_stats_KrigingResult r;
    st = krige(datamunge_cmat_f64_of(xy, n - 1, d), z, n - 1, datamunge_cmat_f64_of(xs, n - 1, p),
               datamunge_cmat_f64_of(target, 1, d), datamunge_cmat_f64_of(x0, 1, p), model, 0.0, options, &r);
    if (st != DATAMUNGE_OK) goto done;
    const double res = values[i] - r.prediction[0];
    cv.prediction[i] = r.prediction[0];
    cv.variance[i] = r.variance[0];
    cv.residual[i] = res;
    cv.zscore[i] = res / sqrt(r.variance[0]);
    datamunge_stats_KrigingResult_clear(&r);
  }
  {
    double me = 0, mse = 0, mz = 0;
    size_t used = 0;
    for (size_t i = 0; i < n; ++i) {
      if (!isfinite(cv.residual[i])) continue;
      ++used;
      me += cv.residual[i];
      mse += cv.residual[i] * cv.residual[i];
      mz += cv.zscore[i] * cv.zscore[i];
    }
    const double u = (double)used;
    cv.mean_error = me / u;
    cv.rmse = sqrt(mse / u);
    cv.mean_squared_zscore = mz / u;
  }
done:
  datamunge_free(keep);
  datamunge_free(xy);
  datamunge_free(xs);
  datamunge_free(target);
  datamunge_free(x0);
  datamunge_free(z);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_KrigingCrossValidation_clear(&cv);
    return st;
  }
  *out = cv;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_grid_coordinates(const double* x, size_t nx, const double* y, size_t ny,
                                                  datamunge_mat_f64 out) {
  if (nx == 0 || ny == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid_coordinates: empty grid");
  if (ny > SIZE_MAX / nx || out.rows != nx * ny || out.cols != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid_coordinates: output must be (nx * ny) x 2");
  for (size_t i = 0; i < nx; ++i)
    for (size_t j = 0; j < ny; ++j) {
      *datamunge_mat_f64_at(out, i * ny + j, 0) = x[i];
      *datamunge_mat_f64_at(out, i * ny + j, 1) = y[j];
    }
  return DATAMUNGE_OK;
}
