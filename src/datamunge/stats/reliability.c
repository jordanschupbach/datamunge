/** @file reliability.c
 *  @brief Cronbach's alpha, its intervals and item analysis; one-factor ML by EM; McDonald's omega. */
#include <datamunge/stats/reliability.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status check_data(datamunge_cmat_f64 x, size_t min_items, const char* fn) {
  if (x.cols < min_items || x.rows < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: too few items or respondents", fn);
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t j = 0; j < x.cols; ++j)
      if (!isfinite(AT(x, i, j))) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: data must be finite", fn);
  return DATAMUNGE_OK;
}

/* Sample covariance (n - 1 divisor) of the selected rows (NULL = all rows); c is p x p, mean p. */
static void covariance(datamunge_cmat_f64 x, const size_t* rows, size_t n, double* mean, double* c) {
  const size_t p = x.cols;
  for (size_t j = 0; j < p; ++j) mean[j] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const size_t r = rows ? rows[i] : i;
    for (size_t j = 0; j < p; ++j) mean[j] += AT(x, r, j) / (double)n;
  }
  for (size_t k = 0; k < p * p; ++k) c[k] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const size_t r = rows ? rows[i] : i;
    for (size_t a = 0; a < p; ++a)
      for (size_t b = 0; b <= a; ++b) c[a * p + b] += (AT(x, r, a) - mean[a]) * (AT(x, r, b) - mean[b]);
  }
  for (size_t a = 0; a < p; ++a)
    for (size_t b = 0; b <= a; ++b) c[b * p + a] = c[a * p + b] = c[a * p + b] / (double)(n - 1);
}

static double alpha_of(const double* c, size_t p, size_t skip) {
  double total = 0, trace = 0, k = 0;
  for (size_t a = 0; a < p; ++a) {
    if (a == skip) continue;
    k += 1;
    trace += c[a * p + a];
    for (size_t b = 0; b < p; ++b)
      if (b != skip) total += c[a * p + b];
  }
  return k / (k - 1) * (1 - trace / total);
}

static double quantile_sorted(const double* s, size_t size, double q) {
  const double h = ((double)size - 1) * q;
  const size_t lo = (size_t)floor(h);
  const size_t hi = lo + 1 < size - 1 ? lo + 1 : size - 1;
  return s[lo] + (h - (double)lo) * (s[hi] - s[lo]);
}

static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return x < y ? -1 : y < x ? 1 : 0;
}

#define NOMEM(fn) datamunge_error(DATAMUNGE_NO_MEMORY, fn ": out of memory")

datamunge_stats_OmegaOptions datamunge_stats_OmegaOptions_default(void) {
  datamunge_stats_OmegaOptions o = {0.95, 1000, 1};
  return o;
}

void datamunge_stats_AlphaEstimate_clear(datamunge_stats_AlphaEstimate* a) {
  if (!a) return;
  datamunge_free(a->item_statistics);
  memset(a, 0, sizeof *a);
}

void datamunge_stats_OneFactorFit_clear(datamunge_stats_OneFactorFit* f) {
  if (!f) return;
  datamunge_free(f->loadings);
  datamunge_free(f->uniquenesses);
  memset(f, 0, sizeof *f);
}

void datamunge_stats_OmegaEstimate_clear(datamunge_stats_OmegaEstimate* o) {
  if (!o) return;
  datamunge_stats_OneFactorFit_clear(&o->fit);
  memset(o, 0, sizeof *o);
}

datamunge_status datamunge_stats_cronbach_alpha(datamunge_cmat_f64 data, double confidence,
                                                datamunge_stats_AlphaEstimate* a) {
  memset(a, 0, sizeof *a);
  DATAMUNGE_TRY(check_data(data, 2, "cronbach_alpha"));
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cronbach_alpha: confidence must be in (0, 1)");
  const size_t n = data.rows, p = data.cols;
  double* c = (double*)datamunge_calloc(p * p, sizeof(double));
  double* mean = (double*)datamunge_calloc(p, sizeof(double));
  datamunge_stats_ItemStatistics* items =
      (datamunge_stats_ItemStatistics*)datamunge_calloc(p, sizeof(datamunge_stats_ItemStatistics));
  datamunge_status st = DATAMUNGE_OK;
  if (!c || !mean || !items) {
    st = NOMEM("cronbach_alpha");
    goto done;
  }
  covariance(data, NULL, n, mean, c);
  for (size_t j = 0; j < p; ++j)
    if (!(c[j * p + j] > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cronbach_alpha: an item has zero variance");
      goto done;
    }
  a->n = n;
  a->items = p;
  const double pd = (double)p;
  a->alpha = alpha_of(c, p, p);
  double sum_r = 0, total = 0, trace = 0, trace_c2 = 0, sum_c2 = 0;
  for (size_t j = 0; j < p; ++j) {
    trace += c[j * p + j];
    for (size_t k = 0; k < p; ++k) {
      sum_r += c[j * p + k] / sqrt(c[j * p + j] * c[k * p + k]);
      total += c[j * p + k];
      double row = 0;
      for (size_t m = 0; m < p; ++m) row += c[j * p + m] * c[m * p + k];
      sum_c2 += row;
      if (j == k) trace_c2 += row;
    }
  }
  a->standardized_alpha = pd / (pd - 1) * (1 - pd / sum_r);
  a->average_r = (sum_r - pd) / (pd * (pd - 1));
  const double q = 2 * pd * pd / ((pd - 1) * (pd - 1) * total * total * total) *
                   (total * (trace_c2 + trace * trace) - 2 * trace * sum_c2);
  a->standard_error = sqrt(q / (double)n);
  const double tail = (1 - confidence) / 2, nd = (double)n;
  double z = 0, f_hi = 0, f_lo = 0;
  if ((st = datamunge_random_normal_quantile(1 - tail, 0.0, 1.0, &z)) != DATAMUNGE_OK) goto done;
  a->asymptotic_lower = a->alpha - z * a->standard_error;
  a->asymptotic_upper = a->alpha + z * a->standard_error;
  if ((st = datamunge_random_f_quantile(1 - tail, nd - 1, (nd - 1) * (pd - 1), &f_hi)) != DATAMUNGE_OK) goto done;
  a->feldt_lower = 1 - (1 - a->alpha) * f_hi;
  if ((st = datamunge_random_f_quantile(tail, nd - 1, (nd - 1) * (pd - 1), &f_lo)) != DATAMUNGE_OK) goto done;
  a->feldt_upper = 1 - (1 - a->alpha) * f_lo;
  for (size_t j = 0; j < p; ++j) {
    datamunge_stats_ItemStatistics s = {0, 0, 0, 0};
    for (size_t i = 0; i < n; ++i) s.mean += AT(data, i, j) / nd;
    s.sd = sqrt(c[j * p + j]);
    double cov_rest = 0, var_rest = 0;
    for (size_t k = 0; k < p; ++k) {
      if (k == j) continue;
      cov_rest += c[j * p + k];
      for (size_t m = 0; m < p; ++m)
        if (m != j) var_rest += c[k * p + m];
    }
    s.item_rest = cov_rest / sqrt(c[j * p + j] * var_rest);
    s.alpha_if_deleted = p > 2 ? alpha_of(c, p, j) : NAN;
    items[j] = s;
  }
  a->item_statistics = items;
  items = NULL;
done:
  datamunge_free(c);
  datamunge_free(mean);
  datamunge_free(items);
  if (st != DATAMUNGE_OK) datamunge_stats_AlphaEstimate_clear(a);
  return st;
}

static double clampd(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

datamunge_status datamunge_stats_one_factor_fit(datamunge_cmat_f64 covariance, size_t n, size_t max_iterations,
                                                double tolerance, datamunge_stats_OneFactorFit* fit) {
  memset(fit, 0, sizeof *fit);
  const size_t p = covariance.rows;
  if (covariance.cols != p || p < 3 || n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "one_factor_fit: need a p x p covariance with p >= 3 and n >= 2");
  datamunge_status st = DATAMUNGE_OK;
  double* L = (double*)datamunge_calloc(p * p, sizeof(double));
  double* s = (double*)datamunge_calloc(p * p, sizeof(double));
  double* lambda = (double*)datamunge_calloc(p, sizeof(double));
  double* psi = (double*)datamunge_calloc(p, sizeof(double));
  double* floor_ = (double*)datamunge_calloc(p, sizeof(double));
  double* beta = (double*)datamunge_calloc(p, sizeof(double));
  double* sb = (double*)datamunge_calloc(p, sizeof(double));
  if (!L || !s || !lambda || !psi || !floor_ || !beta || !sb) {
    st = NOMEM("one_factor_fit");
    goto done;
  }
  int ok = 0;
  if ((st = datamunge_linalg_cholesky_f64(covariance, datamunge_mat_f64_of(L, p, p), &ok)) != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "one_factor_fit: covariance must be positive definite");
    goto done;
  }
  const double scale = ((double)n - 1) / (double)n;
  for (size_t a = 0; a < p; ++a)
    for (size_t b = 0; b < p; ++b) s[a * p + b] = AT(covariance, a, b) * scale;
  for (size_t j = 0; j < p; ++j) {
    double r = 0;
    for (size_t k = 0; k < p; ++k)
      if (k != j) r += fabs(s[j * p + k]) / sqrt(s[j * p + j] * s[k * p + k]);
    r = clampd(r / (double)(p - 1), 0.05, 0.95);
    lambda[j] = sqrt(r * s[j * p + j]);
    psi[j] = (1 - r) * s[j * p + j];
    floor_[j] = 1e-8 * s[j * p + j];
  }
  for (fit->iterations = 1; fit->iterations <= max_iterations; ++fit->iterations) {
    double g = 0;
    for (size_t j = 0; j < p; ++j) g += lambda[j] * lambda[j] / psi[j];
    for (size_t j = 0; j < p; ++j) beta[j] = lambda[j] / psi[j] / (1 + g);
    double bl = 0, bsb = 0;
    for (size_t j = 0; j < p; ++j) {
      sb[j] = 0;
      for (size_t k = 0; k < p; ++k) sb[j] += s[j * p + k] * beta[k];
      bl += beta[j] * lambda[j];
    }
    for (size_t j = 0; j < p; ++j) bsb += beta[j] * sb[j];
    const double czz = 1 - bl + bsb;
    double change = 0;
    for (size_t j = 0; j < p; ++j) {
      const double l = sb[j] / czz;
      const double v = s[j * p + j] - l * sb[j];
      const double u = floor_[j] < v ? v : floor_[j];
      const double d1 = fabs(l - lambda[j]) / sqrt(s[j * p + j]), d2 = fabs(u - psi[j]) / s[j * p + j];
      double m = change;
      if (m < d1) m = d1;
      if (m < d2) m = d2;
      change = m;
      lambda[j] = l, psi[j] = u;
    }
    if (change < tolerance) {
      fit->converged = 1;
      break;
    }
  }
  if (max_iterations < fit->iterations) fit->iterations = max_iterations;
  {
    double sum = 0;
    for (size_t j = 0; j < p; ++j) sum += lambda[j];
    if (sum < 0)
      for (size_t j = 0; j < p; ++j) lambda[j] = -lambda[j];
    double g = 0, log_det_sigma = 0, log_det_s = 0, tr = 0;
    for (size_t j = 0; j < p; ++j) {
      g += lambda[j] * lambda[j] / psi[j];
      log_det_sigma += log(psi[j]);
      log_det_s += 2 * log(L[j * p + j] * sqrt(scale));
    }
    log_det_sigma += log1p(g);
    for (size_t a = 0; a < p; ++a)
      for (size_t b = 0; b < p; ++b) {
        const double inv = (a == b ? 1 / psi[a] : 0.0) - lambda[a] / psi[a] * lambda[b] / psi[b] / (1 + g);
        tr += s[a * p + b] * inv;
      }
    const double pd = (double)p;
    const double chi = (double)n * (log_det_sigma - log_det_s + tr - pd);
    fit->chi_square = 0.0 < chi ? chi : 0.0;
    fit->df = pd * (pd + 1) / 2 - 2 * pd;
    if (fit->df > 0) {
      if ((st = datamunge_random_chi_squared_survival(fit->chi_square, fit->df, &fit->p_value)) != DATAMUNGE_OK)
        goto done;
    } else {
      fit->p_value = NAN;
    }
    for (size_t j = 0; j < p; ++j) fit->heywood = fit->heywood || psi[j] <= floor_[j] * (1 + 1e-9);
  }
  fit->items = p;
  fit->loadings = lambda;
  fit->uniquenesses = psi;
  lambda = psi = NULL;
done:
  datamunge_free(L);
  datamunge_free(s);
  datamunge_free(lambda);
  datamunge_free(psi);
  datamunge_free(floor_);
  datamunge_free(beta);
  datamunge_free(sb);
  if (st != DATAMUNGE_OK) datamunge_stats_OneFactorFit_clear(fit);
  return st;
}

/* Omega of a p x p covariance; fit receives the model (owned by the caller). */
static datamunge_status omega_of(const double* c, size_t p, size_t n, datamunge_stats_OneFactorFit* fit,
                                 double* omega, double* observed) {
  DATAMUNGE_TRY(datamunge_stats_one_factor_fit(datamunge_cmat_f64_of(c, p, p), n, 100000, 1e-12, fit));
  double sl = 0, su = 0, total = 0;
  for (size_t j = 0; j < p; ++j) {
    sl += fit->loadings[j], su += fit->uniquenesses[j];
    for (size_t k = 0; k < p; ++k) total += c[j * p + k];
  }
  total *= ((double)n - 1) / (double)n;
  *omega = sl * sl / (sl * sl + su);
  if (observed) *observed = sl * sl / total;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_mcdonald_omega(datamunge_cmat_f64 data, const datamunge_stats_OmegaOptions* options,
                                                datamunge_stats_OmegaEstimate* o) {
  memset(o, 0, sizeof *o);
  const datamunge_stats_OmegaOptions defaults = datamunge_stats_OmegaOptions_default();
  const datamunge_stats_OmegaOptions* opt = options ? options : &defaults;
  DATAMUNGE_TRY(check_data(data, 3, "mcdonald_omega"));
  if (!(opt->confidence > 0 && opt->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mcdonald_omega: confidence must be in (0, 1)");
  const size_t n = data.rows, p = data.cols;
  datamunge_status st = DATAMUNGE_OK;
  double* c = (double*)datamunge_calloc(p * p, sizeof(double));
  double* L = (double*)datamunge_calloc(p * p, sizeof(double));
  double* mean = (double*)datamunge_calloc(p, sizeof(double));
  size_t* boot = (size_t*)datamunge_calloc(n, sizeof(size_t));
  double *om = NULL, *al = NULL;
  if (!c || !L || !mean || !boot) {
    st = NOMEM("mcdonald_omega");
    goto done;
  }
  o->n = n;
  covariance(data, NULL, n, mean, c);
  if ((st = omega_of(c, p, n, &o->fit, &o->omega, &o->omega_observed)) != DATAMUNGE_OK) goto done;
  o->alpha = alpha_of(c, p, p);
  o->omega_lower = o->omega_upper = o->alpha_lower = o->alpha_upper = NAN;
  if (opt->replicates == 0) goto done;
  datamunge_random_SplitMix64 rng;
  datamunge_random_SplitMix64_seed(&rng, opt->seed);
  size_t used = 0, capacity = 0;
  for (size_t r = 0; r < opt->replicates; ++r) {
    for (size_t i = 0; i < n; ++i) boot[i] = (size_t)(datamunge_random_SplitMix64_next(&rng) % n);
    covariance(data, boot, n, mean, c);
    int ok = 0;
    if ((st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(c, p, p), datamunge_mat_f64_of(L, p, p), &ok)) !=
        DATAMUNGE_OK)
      goto done;
    for (size_t j = 0; ok && j < p; ++j) ok = c[j * p + j] > 0;
    if (!ok) continue;
    if (used == capacity) {
      const size_t grown = capacity ? 2 * capacity : 64;
      double* a = (double*)datamunge_realloc(om, grown * sizeof(double));
      if (a) om = a;
      double* b = a ? (double*)datamunge_realloc(al, grown * sizeof(double)) : NULL;
      if (b) al = b;
      if (!a || !b) {
        st = NOMEM("mcdonald_omega");
        goto done;
      }
      capacity = grown;
    }
    datamunge_stats_OneFactorFit f;
    st = omega_of(c, p, n, &f, &om[used], NULL);
    datamunge_stats_OneFactorFit_clear(&f);
    if (st != DATAMUNGE_OK) goto done;
    al[used++] = alpha_of(c, p, p);
  }
  o->replicates = used;
  if (used == 0) goto done;
  qsort(om, used, sizeof(double), compare_double);
  qsort(al, used, sizeof(double), compare_double);
  {
    const double tail = (1 - opt->confidence) / 2;
    o->omega_lower = quantile_sorted(om, used, tail), o->omega_upper = quantile_sorted(om, used, 1 - tail);
    o->alpha_lower = quantile_sorted(al, used, tail), o->alpha_upper = quantile_sorted(al, used, 1 - tail);
  }
done:
  datamunge_free(c);
  datamunge_free(L);
  datamunge_free(mean);
  datamunge_free(boot);
  datamunge_free(om);
  datamunge_free(al);
  if (st != DATAMUNGE_OK) datamunge_stats_OmegaEstimate_clear(o);
  return st;
}
