/** @file item_response.c
 *  @brief Rasch/2PL and graded response models by marginal maximum likelihood.
 */
#include <datamunge/stats/item_response.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/gauss_hermite.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define CM(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status ir_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static void* ir_calloc(size_t count, size_t size) { return datamunge_calloc(count ? count : 1, size); }

static double ir_max(double a, double b) { return a < b ? b : a; } /* std::max(a, b) */

static double ir_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static double softplus(double x) { return x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)); }

/* ------------------------------------------------------------------ objective interface */

/** @brief Marginal log-likelihood with optional gradient (left untouched on an early -inf return). */
typedef double (*ir_EvaluateFn)(void* model, const double* v, double* grad);

/** @brief Central-difference Hessian of the gradient, symmetrized (d x d row-major into @p h). */
static void fd_hessian(ir_EvaluateFn f, void* model, const double* v, size_t d, double* h, double* up, double* down,
                       double* gp, double* gm) {
  size_t i, k;
  memset(gp, 0, d * sizeof(double));
  memset(gm, 0, d * sizeof(double));
  for (i = 0; i < d; ++i) {
    const double step = 1e-5 * ir_max(1.0, fabs(v[i]));
    memcpy(up, v, d * sizeof(double));
    memcpy(down, v, d * sizeof(double));
    up[i] += step;
    down[i] -= step;
    f(model, up, gp);
    f(model, down, gm);
    for (k = 0; k < d; ++k) h[k * d + i] = (gp[k] - gm[k]) / (2 * step);
  }
  for (i = 0; i < d; ++i)
    for (k = 0; k < i; ++k) h[i * d + k] = h[k * d + i] = (h[i * d + k] + h[k * d + i]) / 2;
}

/** @brief Scratch of the Newton method and the covariance estimate. */
typedef struct ir_Work {
  size_t d;
  double *g, *gt, *h, *a, *L, *step, *trial, *up, *down, *gp, *gm, *e, *col;
  double* block;
} ir_Work;

static datamunge_status ir_work_init(ir_Work* w, size_t d) {
  w->d = d;
  if (d > SIZE_MAX / sizeof(double) / 4 / (d + 1)) return ir_oom();
  w->block = (double*)ir_calloc(3 * d * d + 10 * d, sizeof(double));
  if (!w->block) return ir_oom();
  w->h = w->block;
  w->a = w->h + d * d;
  w->L = w->a + d * d;
  w->g = w->L + d * d;
  w->gt = w->g + d;
  w->step = w->gt + d;
  w->trial = w->step + d;
  w->up = w->trial + d;
  w->down = w->up + d;
  w->gp = w->down + d;
  w->gm = w->gp + d;
  w->e = w->gm + d;
  w->col = w->e + d;
  return DATAMUNGE_OK;
}

static datamunge_status ir_cholesky(ir_Work* w, const double* a, int* ok) {
  memset(w->L, 0, w->d * w->d * sizeof(double));
  return datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, w->d, w->d), datamunge_mat_f64_of(w->L, w->d, w->d),
                                       ok);
}

/** @brief Damped Newton ascent from @p v (updated in place). */
static datamunge_status newton_maximize(ir_EvaluateFn f, void* model, double* v, ir_Work* w, size_t n,
                                        size_t max_iterations, double tolerance, double* log_likelihood,
                                        size_t* iterations, int* converged) {
  const size_t d = w->d;
  size_t it, i, k;
  double ll = f(model, v, w->g), mu = 1e-6;
  *converged = 0;
  for (it = 0; it < max_iterations; ++it) {
    double gmax = 0;
    int accepted = 0, attempt;
    for (i = 0; i < d; ++i) gmax = ir_max(gmax, fabs(w->g[i]));
    if (gmax / (double)n < tolerance) {
      *converged = 1;
      break;
    }
    fd_hessian(f, model, v, d, w->h, w->up, w->down, w->gp, w->gm);
    for (attempt = 0; attempt < 40 && !accepted; ++attempt) {
      int ok = 0;
      double lt;
      for (i = 0; i < d; ++i)
        for (k = 0; k < d; ++k)
          w->a[i * d + k] = -w->h[i * d + k] + (i == k ? mu * ir_max(1.0, -w->h[i * d + i]) : 0.0);
      DATAMUNGE_TRY(ir_cholesky(w, w->a, &ok));
      if (!ok) {
        mu = ir_max(mu * 10, 1e-4);
        continue;
      }
      DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(
          datamunge_cmat_f64_of(w->L, d, d), ok, datamunge_cvec_f64_of(w->g, d), datamunge_vec_f64_of(w->step, d)));
      for (i = 0; i < d; ++i) w->trial[i] = v[i] + w->step[i];
      lt = f(model, w->trial, w->gt);
      if (isfinite(lt) && lt >= ll - 1e-10 * fabs(ll)) {
        memcpy(v, w->trial, d * sizeof(double));
        memcpy(w->g, w->gt, d * sizeof(double));
        ll = lt;
        accepted = 1;
        mu = ir_max(mu / 10, 1e-12);
      } else {
        mu = ir_max(mu * 10, 1e-4);
      }
    }
    if (!accepted) break;
  }
  *iterations = it;
  *log_likelihood = ll;
  return DATAMUNGE_OK;
}

/** @brief Inverse of the negated finite-difference Hessian into @p cov (zeros when not SPD). */
static datamunge_status estimate_covariance(ir_EvaluateFn f, void* model, const double* v, ir_Work* w, double* cov,
                                            int* ok) {
  const size_t d = w->d;
  size_t i, k;
  fd_hessian(f, model, v, d, w->h, w->up, w->down, w->gp, w->gm);
  for (i = 0; i < d * d; ++i) w->a[i] = -w->h[i];
  memset(cov, 0, d * d * sizeof(double));
  DATAMUNGE_TRY(ir_cholesky(w, w->a, ok));
  if (!*ok) return DATAMUNGE_OK;
  for (i = 0; i < d; ++i) {
    memset(w->e, 0, d * sizeof(double));
    w->e[i] = 1;
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(
        datamunge_cmat_f64_of(w->L, d, d), *ok, datamunge_cvec_f64_of(w->e, d), datamunge_vec_f64_of(w->col, d)));
    for (k = 0; k < d; ++k) cov[k * d + i] = w->col[k];
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ distinct patterns */

/** @brief Stable merge sort of row indices by a lexicographic row comparison. */
typedef int (*ir_LessFn)(const void* rows, size_t p, size_t a, size_t b);

static void ir_sort(size_t* idx, size_t* tmp, size_t count, const void* rows, size_t p, ir_LessFn less) {
  size_t width, lo;
  for (width = 1; width < count; width *= 2) {
    for (lo = 0; lo < count; lo += 2 * width) {
      size_t mid = lo + width, hi, i = lo, j, k = lo;
      if (mid > count) mid = count;
      hi = count - mid < width ? count : mid + width;
      j = mid;
      while (i < mid && j < hi) tmp[k++] = less(rows, p, idx[j], idx[i]) ? idx[j++] : idx[i++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    memcpy(idx, tmp, count * sizeof *idx);
    if (width > count / 2) break;
  }
}

static int ir_less_bytes(const void* rows, size_t p, size_t a, size_t b) {
  const unsigned char* r = (const unsigned char*)rows;
  return memcmp(r + a * p, r + b * p, p) < 0;
}

static int ir_less_ints(const void* rows, size_t p, size_t a, size_t b) {
  const int* r = (const int*)rows;
  size_t j;
  for (j = 0; j < p; ++j)
    if (r[a * p + j] != r[b * p + j]) return r[a * p + j] < r[b * p + j];
  return 0;
}

/** @brief Distinct rows in ascending order with their counts (std::map iteration order). Writes the
 *  distinct rows' first indices into @p first and counts into @p count; returns their number. */
static datamunge_status ir_patterns(const void* rows, size_t n, size_t p, ir_LessFn less, size_t* first,
                                    double* count, size_t* distinct) {
  size_t *idx = (size_t*)ir_calloc(n, sizeof(size_t)), *tmp = (size_t*)ir_calloc(n, sizeof(size_t)), i, m = 0;
  if (!idx || !tmp) {
    datamunge_free(idx);
    datamunge_free(tmp);
    return ir_oom();
  }
  for (i = 0; i < n; ++i) idx[i] = i;
  ir_sort(idx, tmp, n, rows, p, less);
  for (i = 0; i < n; ++i) {
    if (m == 0 || less(rows, p, first[m - 1], idx[i])) {
      first[m] = idx[i];
      count[m++] = 0;
    }
    count[m - 1] += 1;
  }
  *distinct = m;
  datamunge_free(idx);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ binary model */

typedef struct ir_Marginal {
  const unsigned char* rows; /* n x p responses */
  const size_t* first;       /* distinct pattern rows */
  const double* count;
  size_t patterns;
  const double* nodes;
  const double* weights;
  size_t q, p, d;
  datamunge_stats_IrtModel model;
  double fixed_a;
  double *lp, *lq, *prob, *lw;
} ir_Marginal;

static double ir_slope(const ir_Marginal* mm, const double* v, size_t j) {
  if (mm->model == DATAMUNGE_STATS_IRT_TWO_PARAMETER) return v[mm->p + j];
  return isnan(mm->fixed_a) ? v[mm->p] : mm->fixed_a;
}

static double ir_marginal_evaluate(void* self, const double* v, double* grad) {
  ir_Marginal* mm = (ir_Marginal*)self;
  const size_t p = mm->p, q = mm->q;
  size_t j, k, m;
  double ll = 0;
  for (j = 0; j < p; ++j)
    for (k = 0; k < q; ++k) {
      const double eta = v[j] + ir_slope(mm, v, j) * mm->nodes[k];
      mm->lp[j * q + k] = -softplus(-eta);
      mm->lq[j * q + k] = -softplus(eta);
      mm->prob[j * q + k] = exp(mm->lp[j * q + k]);
    }
  if (grad) memset(grad, 0, mm->d * sizeof(double));
  for (m = 0; m < mm->patterns; ++m) {
    const unsigned char* x = mm->rows + mm->first[m] * p;
    double top = -INFINITY, total = 0, log_lik;
    for (k = 0; k < q; ++k) {
      double s = log(mm->weights[k]);
      for (j = 0; j < p; ++j) s += x[j] ? mm->lp[j * q + k] : mm->lq[j * q + k];
      mm->lw[k] = s;
      top = ir_max(top, s);
    }
    for (k = 0; k < q; ++k) total += exp(mm->lw[k] - top);
    log_lik = top + log(total);
    ll += mm->count[m] * log_lik;
    if (!grad) continue;
    for (k = 0; k < q; ++k) {
      const double post = mm->count[m] * exp(mm->lw[k] - log_lik);
      for (j = 0; j < p; ++j) {
        const double r = post * (x[j] - mm->prob[j * q + k]);
        grad[j] += r;
        if (mm->model == DATAMUNGE_STATS_IRT_TWO_PARAMETER)
          grad[p + j] += r * mm->nodes[k];
        else if (isnan(mm->fixed_a))
          grad[p] += r * mm->nodes[k];
      }
    }
  }
  return ll;
}

datamunge_stats_IrtOptions datamunge_stats_IrtOptions_default(void) {
  datamunge_stats_IrtOptions o;
  o.model = DATAMUNGE_STATS_IRT_TWO_PARAMETER;
  o.rasch_discrimination = NAN;
  o.quadrature_points = 21;
  o.max_iterations = 500;
  o.tolerance = 1e-9;
  return o;
}

datamunge_stats_GradedOptions datamunge_stats_GradedOptions_default(void) {
  datamunge_stats_GradedOptions o;
  o.common_discrimination = 0;
  o.quadrature_points = 21;
  o.max_iterations = 500;
  o.tolerance = 1e-9;
  return o;
}

void datamunge_stats_IrtFit_clear(datamunge_stats_IrtFit* fit) {
  if (!fit) return;
  datamunge_free(fit->items);
  memset(fit, 0, sizeof *fit);
}

void datamunge_stats_GradedFit_clear(datamunge_stats_GradedFit* fit) {
  size_t j;
  if (!fit) return;
  for (j = 0; fit->items && j < fit->n_items; ++j) {
    datamunge_free(fit->items[j].thresholds);
    datamunge_free(fit->items[j].threshold_se);
  }
  datamunge_free(fit->items);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_fit_irt(datamunge_cmat_f64 responses, const datamunge_stats_IrtOptions* options,
                                         datamunge_stats_IrtFit* out) {
  const size_t n = responses.rows, p = responses.cols, q = options->quadrature_points;
  const int fixed = options->model == DATAMUNGE_STATS_IRT_RASCH && !isnan(options->rasch_discrimination);
  unsigned char* rows = NULL;
  size_t *first = NULL, i, j, d;
  double *count = NULL, *nodes = NULL, *weights = NULL, *v = NULL, *cov = NULL, *scratch = NULL;
  ir_Marginal mm;
  ir_Work w;
  datamunge_stats_IrtFit fit;
  int ok = 0;
  datamunge_status st = DATAMUNGE_OK;

  if (p < 2 || n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_irt: need at least two items and two respondents");
  if (q == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_irt: need quadrature points");
  if (fixed && !(options->rasch_discrimination > 0 && isfinite(options->rasch_discrimination)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_irt: the fixed discrimination must be positive");
  memset(&fit, 0, sizeof fit);
  memset(&w, 0, sizeof w);
  if (n > SIZE_MAX / p) return ir_oom();
  rows = (unsigned char*)ir_calloc(n * p, 1);
  first = (size_t*)ir_calloc(n, sizeof(size_t));
  count = (double*)ir_calloc(n, sizeof(double));
  if (!rows || !first || !count) goto nomem;
  for (i = 0; i < n; ++i)
    for (j = 0; j < p; ++j) {
      const double r = CM(responses, i, j);
      if (r != 0.0 && r != 1.0) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_irt: responses must be 0 or 1");
        goto done;
      }
      rows[i * p + j] = (unsigned char)r;
    }
  memset(&mm, 0, sizeof mm);
  st = ir_patterns(rows, n, p, ir_less_bytes, first, count, &mm.patterns);
  if (st != DATAMUNGE_OK) goto done;
  nodes = (double*)ir_calloc(q, sizeof(double));
  weights = (double*)ir_calloc(q, sizeof(double));
  if (!nodes || !weights) goto nomem;
  st = datamunge_stats_normal_gauss_hermite(q, nodes, weights);
  if (st != DATAMUNGE_OK) goto done;
  d = options->model == DATAMUNGE_STATS_IRT_TWO_PARAMETER ? 2 * p : fixed ? p : p + 1;
  v = (double*)ir_calloc(d, sizeof(double));
  if (!v) goto nomem;
  for (j = 0; j < p; ++j) {
    double s = 0, pj;
    for (i = 0; i < n; ++i) s += CM(responses, i, j);
    if (s == 0 || s == (double)n) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fit_irt: every item needs both correct and incorrect responses");
      goto done;
    }
    pj = s / (double)n;
    v[j] = 1.16 * log(pj / (1 - pj)) * (fixed ? options->rasch_discrimination : 1.0);
  }
  for (j = p; j < d; ++j) v[j] = 1.0;
  if (p > SIZE_MAX / sizeof(double) / 3 / q) goto nomem;
  scratch = (double*)ir_calloc(3 * p * q + q, sizeof(double));
  if (!scratch) goto nomem;
  mm.rows = rows;
  mm.first = first;
  mm.count = count;
  mm.nodes = nodes;
  mm.weights = weights;
  mm.q = q;
  mm.p = p;
  mm.d = d;
  mm.model = options->model;
  mm.fixed_a = fixed ? options->rasch_discrimination : NAN;
  mm.lp = scratch;
  mm.lq = scratch + p * q;
  mm.prob = scratch + 2 * p * q;
  mm.lw = scratch + 3 * p * q;
  st = ir_work_init(&w, d);
  if (st != DATAMUNGE_OK) goto done;
  fit.model = options->model;
  fit.n = n;
  fit.parameters = d;
  fit.quadrature_points = q;
  st = newton_maximize(ir_marginal_evaluate, &mm, v, &w, n, options->max_iterations, options->tolerance,
                       &fit.log_likelihood, &fit.iterations, &fit.converged);
  if (st != DATAMUNGE_OK) goto done;
  fit.aic = -2 * fit.log_likelihood + 2 * (double)d;
  fit.bic = -2 * fit.log_likelihood + (double)d * log((double)n);
  cov = (double*)ir_calloc(d * d, sizeof(double));
  fit.items = (datamunge_stats_IrtItem*)ir_calloc(p, sizeof(datamunge_stats_IrtItem));
  if (!cov || !fit.items) goto nomem;
  st = estimate_covariance(ir_marginal_evaluate, &mm, v, &w, cov, &ok);
  if (st != DATAMUNGE_OK) goto done;
  for (j = 0; j < p; ++j) {
    datamunge_stats_IrtItem* item = &fit.items[j];
    const double a = ir_slope(&mm, v, j);
    item->discrimination = a;
    item->difficulty = -v[j] / a;
    item->difficulty_se = item->discrimination_se = NAN;
    if (ok) {
      const size_t ai = options->model == DATAMUNGE_STATS_IRT_TWO_PARAMETER ? p + j : p;
      if (fixed) {
        item->difficulty_se = sqrt(cov[j * d + j]) / a;
      } else {
        const double gc = -1 / a, ga = v[j] / (a * a);
        item->difficulty_se =
            sqrt(gc * gc * cov[j * d + j] + ga * ga * cov[ai * d + ai] + 2 * gc * ga * cov[j * d + ai]);
        item->discrimination_se = sqrt(cov[ai * d + ai]);
      }
    }
  }
  fit.n_items = p;
  *out = fit;
  memset(&fit, 0, sizeof fit);
  goto done;
nomem:
  st = ir_oom();
done:
  datamunge_stats_IrtFit_clear(&fit);
  datamunge_free(rows);
  datamunge_free(first);
  datamunge_free(count);
  datamunge_free(nodes);
  datamunge_free(weights);
  datamunge_free(v);
  datamunge_free(cov);
  datamunge_free(scratch);
  datamunge_free(w.block);
  return st;
}

double datamunge_stats_irt_probability(const datamunge_stats_IrtItem* item, double theta) {
  return 1 / (1 + exp(-item->discrimination * (theta - item->difficulty)));
}

double datamunge_stats_irt_test_information(const datamunge_stats_IrtItem* items, size_t n_items, double theta) {
  double info = 0;
  size_t j;
  for (j = 0; j < n_items; ++j) {
    const double pr = datamunge_stats_irt_probability(&items[j], theta);
    info += items[j].discrimination * items[j].discrimination * pr * (1 - pr);
  }
  return info;
}

/** @brief Gauss-Hermite rule and log-weight scratch for the scoring functions. */
static datamunge_status ir_rule(size_t q, double** nodes, double** weights, double** lw) {
  *nodes = (double*)ir_calloc(q, sizeof(double));
  *weights = (double*)ir_calloc(q, sizeof(double));
  *lw = (double*)ir_calloc(q, sizeof(double));
  if (!*nodes || !*weights || !*lw) return ir_oom();
  return datamunge_stats_normal_gauss_hermite(q, *nodes, *weights);
}

/** @brief Posterior mean and standard deviation from log weights. */
static void ir_eap(const double* lw, const double* nodes, size_t q, double top, datamunge_stats_IrtScore* s) {
  double w = 0, m1 = 0, m2 = 0;
  size_t k;
  for (k = 0; k < q; ++k) {
    const double e = exp(lw[k] - top);
    w += e;
    m1 += e * nodes[k];
    m2 += e * nodes[k] * nodes[k];
  }
  s->eap = m1 / w;
  s->eap_sd = sqrt(ir_max(0.0, m2 / w - s->eap * s->eap));
}

datamunge_status datamunge_stats_irt_scores(const datamunge_stats_IrtItem* items, size_t p,
                                            size_t fit_quadrature_points, datamunge_cmat_f64 responses,
                                            size_t quadrature_points, datamunge_stats_IrtScore* out) {
  size_t q, i, j, k;
  double *nodes = NULL, *weights = NULL, *lw = NULL;
  datamunge_status st;
  if (responses.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "irt_scores: item count differs from the fit");
  q = quadrature_points ? quadrature_points : (fit_quadrature_points < 1 ? 1 : fit_quadrature_points);
  st = ir_rule(q, &nodes, &weights, &lw);
  for (i = 0; st == DATAMUNGE_OK && i < responses.rows; ++i) {
    datamunge_stats_IrtScore s;
    double t = 0, curv = 1, top = -INFINITY;
    int it;
    for (j = 0; j < p; ++j)
      if (CM(responses, i, j) != 0.0 && CM(responses, i, j) != 1.0) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "irt_scores: responses must be 0 or 1");
        break;
      }
    if (st != DATAMUNGE_OK) break;
    for (it = 0; it < 200; ++it) {
      double d1 = -t, step;
      curv = 1;
      for (j = 0; j < p; ++j) {
        const double pr = datamunge_stats_irt_probability(&items[j], t), a = items[j].discrimination;
        d1 += a * (CM(responses, i, j) - pr);
        curv += a * a * pr * (1 - pr);
      }
      step = ir_clamp(d1 / curv, -2.0, 2.0);
      t += step;
      if (fabs(step) < 1e-12) break;
    }
    curv = 1;
    for (j = 0; j < p; ++j) {
      const double pr = datamunge_stats_irt_probability(&items[j], t), a = items[j].discrimination;
      curv += a * a * pr * (1 - pr);
    }
    s.map = t;
    s.map_se = 1 / sqrt(curv);
    for (k = 0; k < q; ++k) {
      double l = log(weights[k]);
      for (j = 0; j < p; ++j) {
        const double pr = datamunge_stats_irt_probability(&items[j], nodes[k]);
        l += CM(responses, i, j) == 1.0 ? log(pr) : log1p(-pr);
      }
      lw[k] = l;
      top = ir_max(top, l);
    }
    ir_eap(lw, nodes, q, top, &s);
    out[i] = s;
  }
  datamunge_free(nodes);
  datamunge_free(weights);
  datamunge_free(lw);
  return st;
}

/* ------------------------------------------------------------------ graded model */

typedef struct ir_Graded {
  const int* rows; /* n x p categories */
  const size_t* first;
  const double* count;
  size_t patterns;
  const size_t* cats;
  const size_t* offset;
  const size_t* poff; /* offsets of logp/cp blocks (q * cats[j]) */
  const size_t* soff; /* offsets of sv blocks (q * (cats[j] + 1)) */
  size_t p, q, d, intercepts;
  int common;
  const double* nodes;
  const double* weights;
  double *logp, *sv, *cp, *star, *lw;
} ir_Graded;

static size_t ir_graded_slope_index(const ir_Graded* g, size_t j) { return g->common ? g->intercepts : g->intercepts + j; }

static double ir_graded_evaluate(void* self, const double* v, double* grad) {
  ir_Graded* g = (ir_Graded*)self;
  const size_t p = g->p, q = g->q;
  size_t j, k, c, m;
  double ll = 0;
  for (j = 0; j < p; ++j) {
    const size_t kj = g->cats[j];
    double *logp = g->logp + g->poff[j], *cp = g->cp + g->poff[j], *sv = g->sv + g->soff[j];
    memset(logp, 0, q * kj * sizeof(double));
    memset(cp, 0, q * kj * sizeof(double));
    memset(sv, 0, q * (kj + 1) * sizeof(double));
    for (c = 1; c + 1 < kj; ++c)
      if (!(v[g->offset[j] + c] < v[g->offset[j] + c - 1])) return -INFINITY;
    for (k = 0; k < q; ++k) {
      double* star = g->star;
      memset(star, 0, (kj + 1) * sizeof(double));
      star[0] = 1;
      for (c = 1; c < kj; ++c) {
        star[c] = 1 / (1 + exp(-(v[g->offset[j] + c - 1] + v[ir_graded_slope_index(g, j)] * g->nodes[k])));
        sv[k * (kj + 1) + c] = star[c] * (1 - star[c]);
      }
      for (c = 0; c < kj; ++c) {
        const double pr = star[c] - star[c + 1];
        if (!(pr > 0)) return -INFINITY;
        cp[k * kj + c] = pr;
        logp[k * kj + c] = log(pr);
      }
    }
  }
  if (grad) memset(grad, 0, g->d * sizeof(double));
  for (m = 0; m < g->patterns; ++m) {
    const int* x = g->rows + g->first[m] * p;
    double top = -INFINITY, total = 0, log_lik;
    for (k = 0; k < q; ++k) {
      double s = log(g->weights[k]);
      for (j = 0; j < p; ++j) s += g->logp[g->poff[j] + k * g->cats[j] + (size_t)x[j]];
      g->lw[k] = s;
      top = ir_max(top, s);
    }
    for (k = 0; k < q; ++k) total += exp(g->lw[k] - top);
    log_lik = top + log(total);
    ll += g->count[m] * log_lik;
    if (!grad) continue;
    for (k = 0; k < q; ++k) {
      const double post = g->count[m] * exp(g->lw[k] - log_lik);
      for (j = 0; j < p; ++j) {
        const size_t kj = g->cats[j];
        const size_t cc = (size_t)x[j];
        const double pr = g->cp[g->poff[j] + k * kj + cc];
        const double lo = g->sv[g->soff[j] + k * (kj + 1) + cc], hi = g->sv[g->soff[j] + k * (kj + 1) + cc + 1];
        if (cc >= 1) grad[g->offset[j] + cc - 1] += post * lo / pr;
        if (cc + 1 < kj) grad[g->offset[j] + cc] -= post * hi / pr;
        grad[ir_graded_slope_index(g, j)] += post * (lo - hi) * g->nodes[k] / pr;
      }
    }
  }
  return ll;
}

datamunge_status datamunge_stats_fit_graded_response(datamunge_cmat_f64 responses,
                                                     const datamunge_stats_GradedOptions* options,
                                                     datamunge_stats_GradedFit* out) {
  const size_t n = responses.rows, p = responses.cols, q = options->quadrature_points;
  int* rows = NULL;
  size_t *first = NULL, *cats = NULL, *offset = NULL, *poff = NULL, *soff = NULL, i, j, c, d, intercepts = 0,
         maxk = 0, totp = 0, tots = 0;
  double *count = NULL, *freq = NULL, *nodes = NULL, *weights = NULL, *v = NULL, *cov = NULL, *scratch = NULL;
  ir_Graded gm;
  ir_Work w;
  datamunge_stats_GradedFit fit;
  int ok = 0;
  datamunge_status st = DATAMUNGE_OK;

  if (p < 2 || n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fit_graded_response: need at least two items and two respondents");
  if (q == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_graded_response: need quadrature points");
  memset(&fit, 0, sizeof fit);
  memset(&w, 0, sizeof w);
  memset(&gm, 0, sizeof gm);
  if (n > SIZE_MAX / sizeof(int) / p || p > SIZE_MAX / sizeof(double) / 1001) return ir_oom();
  nodes = (double*)ir_calloc(q, sizeof(double));
  weights = (double*)ir_calloc(q, sizeof(double));
  rows = (int*)ir_calloc(n * p, sizeof(int));
  cats = (size_t*)ir_calloc(p, sizeof(size_t));
  offset = (size_t*)ir_calloc(p, sizeof(size_t));
  poff = (size_t*)ir_calloc(p, sizeof(size_t));
  soff = (size_t*)ir_calloc(p, sizeof(size_t));
  freq = (double*)ir_calloc(p * 1001, sizeof(double));
  if (!nodes || !weights || !rows || !cats || !offset || !poff || !soff || !freq) goto nomem;
  st = datamunge_stats_normal_gauss_hermite(q, nodes, weights);
  if (st != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i)
    for (j = 0; j < p; ++j) {
      const double x = CM(responses, i, j);
      size_t cc;
      if (!(x >= 0) || x != floor(x) || x > 1000) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_graded_response: categories must be integers 0, 1, ...");
        goto done;
      }
      cc = (size_t)x;
      if (cc >= cats[j]) cats[j] = cc + 1;
      freq[j * 1001 + cc] += 1;
      rows[i * p + j] = (int)x;
    }
  for (j = 0; j < p; ++j) {
    int missing = 0;
    for (c = 0; c < cats[j]; ++c) missing |= freq[j * 1001 + c] == 0;
    if (cats[j] < 2 || missing) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fit_graded_response: each item needs two or more categories, all observed");
      goto done;
    }
    offset[j] = intercepts;
    intercepts += cats[j] - 1;
    poff[j] = totp;
    soff[j] = tots;
    totp += q * cats[j];
    tots += q * (cats[j] + 1);
    maxk = maxk < cats[j] ? cats[j] : maxk;
  }
  d = intercepts + (options->common_discrimination ? 1 : p);
  v = (double*)ir_calloc(d, sizeof(double));
  if (!v) goto nomem;
  for (j = 0; j < p; ++j) {
    double above = (double)n;
    for (c = 1; c < cats[j]; ++c) {
      double pr;
      above -= freq[j * 1001 + c - 1];
      pr = above / (double)n;
      v[offset[j] + c - 1] = 1.16 * log(pr / (1 - pr));
    }
  }
  for (j = intercepts; j < d; ++j) v[j] = 1.0;
  first = (size_t*)ir_calloc(n, sizeof(size_t));
  count = (double*)ir_calloc(n, sizeof(double));
  scratch = (double*)ir_calloc(2 * totp + tots + maxk + 1 + q, sizeof(double));
  if (!first || !count || !scratch) goto nomem;
  st = ir_patterns(rows, n, p, ir_less_ints, first, count, &gm.patterns);
  if (st != DATAMUNGE_OK) goto done;
  gm.rows = rows;
  gm.first = first;
  gm.count = count;
  gm.cats = cats;
  gm.offset = offset;
  gm.poff = poff;
  gm.soff = soff;
  gm.p = p;
  gm.q = q;
  gm.d = d;
  gm.intercepts = intercepts;
  gm.common = options->common_discrimination != 0;
  gm.nodes = nodes;
  gm.weights = weights;
  gm.logp = scratch;
  gm.cp = scratch + totp;
  gm.sv = scratch + 2 * totp;
  gm.star = scratch + 2 * totp + tots;
  gm.lw = gm.star + maxk + 1;
  st = ir_work_init(&w, d);
  if (st != DATAMUNGE_OK) goto done;
  fit.n = n;
  fit.parameters = d;
  fit.quadrature_points = q;
  st = newton_maximize(ir_graded_evaluate, &gm, v, &w, n, options->max_iterations, options->tolerance,
                       &fit.log_likelihood, &fit.iterations, &fit.converged);
  if (st != DATAMUNGE_OK) goto done;
  fit.aic = -2 * fit.log_likelihood + 2 * (double)d;
  fit.bic = -2 * fit.log_likelihood + (double)d * log((double)n);
  cov = (double*)ir_calloc(d * d, sizeof(double));
  fit.items = (datamunge_stats_GradedItem*)ir_calloc(p, sizeof(datamunge_stats_GradedItem));
  if (!cov || !fit.items) goto nomem;
  fit.n_items = p;
  st = estimate_covariance(ir_graded_evaluate, &gm, v, &w, cov, &ok);
  if (st != DATAMUNGE_OK) goto done;
  for (j = 0; j < p; ++j) {
    datamunge_stats_GradedItem* item = &fit.items[j];
    const size_t ai = ir_graded_slope_index(&gm, j);
    const double a = v[ai];
    item->discrimination = a;
    item->discrimination_se = ok ? sqrt(cov[ai * d + ai]) : NAN;
    item->thresholds = (double*)ir_calloc(cats[j] - 1, sizeof(double));
    item->threshold_se = (double*)ir_calloc(cats[j] - 1, sizeof(double));
    if (!item->thresholds || !item->threshold_se) goto nomem;
    item->n_thresholds = cats[j] - 1;
    for (c = 0; c + 1 < cats[j]; ++c) {
      const size_t di = offset[j] + c;
      const double gd = -1 / a, ga = v[di] / (a * a);
      item->thresholds[c] = -v[di] / a;
      item->threshold_se[c] =
          ok ? sqrt(gd * gd * cov[di * d + di] + ga * ga * cov[ai * d + ai] + 2 * gd * ga * cov[di * d + ai]) : NAN;
    }
  }
  *out = fit;
  memset(&fit, 0, sizeof fit);
  goto done;
nomem:
  st = ir_oom();
done:
  datamunge_stats_GradedFit_clear(&fit);
  datamunge_free(rows);
  datamunge_free(first);
  datamunge_free(cats);
  datamunge_free(offset);
  datamunge_free(poff);
  datamunge_free(soff);
  datamunge_free(count);
  datamunge_free(freq);
  datamunge_free(nodes);
  datamunge_free(weights);
  datamunge_free(v);
  datamunge_free(cov);
  datamunge_free(scratch);
  datamunge_free(w.block);
  return st;
}

/** @brief P(X >= c) of @p item at @p theta (1 for c = 0, 0 for c = K). */
static double ir_star(const datamunge_stats_GradedItem* item, size_t c, double theta) {
  if (c == 0) return 1;
  if (c > item->n_thresholds) return 0;
  return 1 / (1 + exp(-item->discrimination * (theta - item->thresholds[c - 1])));
}

/** @brief a P*_c (1 - P*_c), zero at both ends. */
static double ir_slope_term(const datamunge_stats_GradedItem* item, size_t c, double theta) {
  double st;
  if (c == 0 || c > item->n_thresholds) return 0.0;
  st = 1 / (1 + exp(-item->discrimination * (theta - item->thresholds[c - 1])));
  return item->discrimination * st * (1 - st);
}

void datamunge_stats_graded_category_probabilities(const datamunge_stats_GradedItem* item, double theta,
                                                   double* out) {
  const size_t kj = item->n_thresholds + 1;
  size_t c;
  for (c = 0; c < kj; ++c) out[c] = ir_star(item, c, theta) - ir_star(item, c + 1, theta);
}

double datamunge_stats_graded_item_information(const datamunge_stats_GradedItem* item, double theta) {
  const size_t kj = item->n_thresholds + 1;
  double info = 0;
  size_t c;
  for (c = 0; c < kj; ++c) {
    const double pr = ir_star(item, c, theta) - ir_star(item, c + 1, theta);
    const double s0 = ir_slope_term(item, c, theta), s1 = ir_slope_term(item, c + 1, theta);
    if (pr > 0) info += (s0 - s1) * (s0 - s1) / pr;
  }
  return info;
}

double datamunge_stats_graded_test_information(const datamunge_stats_GradedItem* items, size_t n_items,
                                               double theta) {
  double info = 0;
  size_t j;
  for (j = 0; j < n_items; ++j) info += datamunge_stats_graded_item_information(&items[j], theta);
  return info;
}

static double ir_graded_log_post(const datamunge_stats_GradedItem* items, size_t p, const size_t* c, double t) {
  double l = -t * t / 2;
  size_t j;
  for (j = 0; j < p; ++j) l += log(ir_star(&items[j], c[j], t) - ir_star(&items[j], c[j] + 1, t));
  return l;
}

static double ir_graded_score(const datamunge_stats_GradedItem* items, size_t p, const size_t* c, double t) {
  double d = -t;
  size_t j;
  for (j = 0; j < p; ++j) {
    const double pr = ir_star(&items[j], c[j], t) - ir_star(&items[j], c[j] + 1, t);
    d += (ir_slope_term(&items[j], c[j], t) - ir_slope_term(&items[j], c[j] + 1, t)) / pr;
  }
  return d;
}

datamunge_status datamunge_stats_graded_scores(const datamunge_stats_GradedItem* items, size_t p,
                                               size_t fit_quadrature_points, datamunge_cmat_f64 responses,
                                               size_t quadrature_points, datamunge_stats_IrtScore* out) {
  size_t q, i, j, k, *c = NULL;
  double *nodes = NULL, *weights = NULL, *lw = NULL;
  datamunge_status st;
  if (responses.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "graded_scores: item count differs from the fit");
  q = quadrature_points ? quadrature_points : (fit_quadrature_points < 1 ? 1 : fit_quadrature_points);
  st = ir_rule(q, &nodes, &weights, &lw);
  if (st == DATAMUNGE_OK) {
    c = (size_t*)ir_calloc(p, sizeof(size_t));
    if (!c) st = ir_oom();
  }
  for (i = 0; st == DATAMUNGE_OK && i < responses.rows; ++i) {
    datamunge_stats_IrtScore sc;
    double t = 0, curv = 1, top = -INFINITY;
    int it;
    for (j = 0; j < p; ++j) {
      const double x = CM(responses, i, j);
      if (!(x >= 0) || x != floor(x) || x > (double)items[j].n_thresholds) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "graded_scores: category out of range");
        break;
      }
      c[j] = (size_t)x;
    }
    if (st != DATAMUNGE_OK) break;
    for (it = 0; it < 200; ++it) {
      const double h = 1e-5;
      double step;
      curv = -(ir_graded_score(items, p, c, t + h) - ir_graded_score(items, p, c, t - h)) / (2 * h);
      step = ir_clamp(ir_graded_score(items, p, c, t) / ir_max(curv, 1e-8), -2.0, 2.0);
      t += step;
      if (fabs(step) < 1e-11) break;
    }
    curv = -(ir_graded_score(items, p, c, t + 1e-5) - ir_graded_score(items, p, c, t - 1e-5)) / 2e-5;
    sc.map = t;
    sc.map_se = 1 / sqrt(curv);
    for (k = 0; k < q; ++k) {
      lw[k] = log(weights[k]) + ir_graded_log_post(items, p, c, nodes[k]) + nodes[k] * nodes[k] / 2;
      top = ir_max(top, lw[k]);
    }
    ir_eap(lw, nodes, q, top, &sc);
    out[i] = sc;
  }
  datamunge_free(c);
  datamunge_free(nodes);
  datamunge_free(weights);
  datamunge_free(lw);
  return st;
}
