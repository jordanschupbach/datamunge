/** @file zero_augmented_count.c
 *  @brief Joint mixture and zero-truncated likelihoods with deterministic starts (see
 *         zero_augmented_count.h).
 */
#include <datamunge/stats/zero_augmented_count.h>

#include "../random/kernels.h"
#include "likelihood_bfgs.h"

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef long double ld;
typedef datamunge_stats_ZeroAugmentedCountModel Model;
typedef datamunge_stats_ZeroAugmentedCountStatus Status;
#define HURDLE DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_HURDLE
#define ZERO_INFLATED DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_ZERO_INFLATED

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static double cm(datamunge_cmat_f64 a, size_t i, size_t j) {
  return a.data[(ptrdiff_t)i * a.row_stride + (ptrdiff_t)j * a.col_stride];
}

/** @brief Zeroed long double array (at least one slot), or NULL. */
static ld* ldzeros(size_t count) {
  ld* p = (ld*)datamunge_alloc((count ? count : 1) * sizeof(ld));
  if (p)
    for (size_t i = 0; i < count; ++i) p[i] = 0;
  return p;
}

/** @brief Converts a finite working scalar to a public result. */
static datamunge_status output(ld x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "zero-augmented count: result exceeds finite double range");
  *out = (double)x;
  return DATAMUNGE_OK;
}

/** @brief Log logistic probability with stable tails. */
static ld log_sigmoid(ld eta) { return (eta < 0.0L ? eta : 0.0L) - log1pl(expl(-fabsl(eta))); }

/** @brief Log of the sum of two positive masses. */
static ld log_add(ld a, ld b) { return (a < b ? b : a) + log1pl(expl(-fabsl(a - b))); }

/** @brief Log mass of a zero in the ordinary count component. */
static ld log_zero(ld mu, ld alpha) {
  const ld product = alpha * mu;
  return product == 0 ? -mu : -log1pl(product) / alpha;
}

/** @brief Log mass of a count, with a truncation normalization when needed. */
static ld count_log_likelihood(size_t y, ld eta, ld mu, ld alpha, Model model) {
  if (y == 0) return log_zero(mu, alpha);
  const ld mass = alpha == 0 ? datamunge_random_poisson_log_mass((ld)y, eta, mu)
                             : datamunge_random_negative_binomial_log_mass(y, mu, 1 / alpha, alpha * mu);
  return model == HURDLE ? mass - logl(-expm1l(log_zero(mu, alpha))) : mass;
}

/** @brief Count and zero inputs in working coefficient coordinates. */
typedef struct Problem {
  size_t n, p, q;
  ld* x;              /* n x p scaled count design */
  ld* z;              /* n x q scaled zero design */
  const size_t* counts;
  ld* offset;
  ld* weights;        /* normalized to sum to one */
  Model model;
} Problem;

/** @brief Which coefficient blocks are present. */
typedef struct Layout {
  int zero;
  int dispersion;
} Layout;

/** @brief Weighted log likelihood and score (has_score = 0 for an invalid point). */
typedef struct Evaluation {
  ld value;
  int has_score;
} Evaluation;

/** @brief Evaluates the observed likelihood with posterior mixture responsibilities; the
 *         score (d entries) goes into @p score. */
static Evaluation evaluate(const Problem* pr, const ld* beta, size_t d, Layout layout, ld* score) {
  const size_t p = pr->p, q = layout.zero ? pr->q : 0;
  const ld alpha = layout.dispersion ? expl(beta[d - 1]) : 0;
  const ld invalid = -INFINITY;
  Evaluation bad = {invalid, 0};
  if (layout.dispersion && (!(alpha > 0) || !isfinite(1 / alpha) || alpha > DBL_MAX)) return bad;
  Evaluation result = {0, 1};
  for (size_t j = 0; j < d; ++j) score[j] = 0;
  const ld h = .0001L;
  const ld alpha_lo = alpha * expl(-h), alpha_hi = alpha * expl(h);
  const ld alpha_outer_lo = alpha * expl(-2 * h), alpha_outer_hi = alpha * expl(2 * h);
  for (size_t i = 0; i < pr->n; ++i) {
    const size_t y = pr->counts[i];
    const ld weight = pr->weights[i];
    const ld* zi = pr->z + i * pr->q;
    const ld* xi = pr->x + i * p;
    ld gamma = 0;
    for (size_t j = 0; j < q; ++j) gamma = fmal(zi[j], beta[p + j], gamma);
    const ld log_pi = q > 0 ? log_sigmoid(gamma) : invalid;
    const ld log_other = q > 0 ? log_sigmoid(-gamma) : 0;
    const ld pi = expl(log_pi);
    ld zero_score = -pi;
    if (y == 0 && pr->model == HURDLE) {
      result.value += weight * log_pi;
      for (size_t j = 0; j < q; ++j) score[p + j] += weight * expl(log_other) * zi[j];
      continue;
    }
    ld eta = pr->offset[i];
    for (size_t j = 0; j < p; ++j) eta = fmal(xi[j], beta[j], eta);
    const ld mu = expl(eta);
    if (!(mu > 0) || !isfinite(mu) || !isfinite(alpha * mu)) return bad;
    const ld count = count_log_likelihood(y, eta, mu, alpha, pr->model);
    ld likelihood = log_other + count;
    ld responsibility = 1;
    if (y == 0 && q > 0) {
      const ld both = log_add(log_pi, likelihood);
      responsibility = expl(likelihood - both);
      zero_score = expl(log_pi - both) * expl(log_other) - responsibility * pi;
      likelihood = both;
    }
    result.value += weight * likelihood;
    const ld reciprocal = 1 / (1 + alpha * mu);
    ld count_score = ((ld)y - mu) * reciprocal;
    if (pr->model == HURDLE) {
      const ld zero_mass = log_zero(mu, alpha);
      count_score -= (mu / -expm1l(zero_mass)) * expl(zero_mass) * reciprocal;
    }
    for (size_t j = 0; j < p; ++j) score[j] += weight * responsibility * count_score * xi[j];
    for (size_t j = 0; j < q; ++j) score[p + j] += weight * zero_score * zi[j];
    if (layout.dispersion) {
      const ld inner = count_log_likelihood(y, eta, mu, alpha_hi, pr->model) -
                       count_log_likelihood(y, eta, mu, alpha_lo, pr->model);
      const ld outer = count_log_likelihood(y, eta, mu, alpha_outer_hi, pr->model) -
                       count_log_likelihood(y, eta, mu, alpha_outer_lo, pr->model);
      score[d - 1] += weight * responsibility * (8 * inner - outer) / (12 * h);
    }
  }
  return result;
}

static int all_finite(const ld* v, size_t d) {
  for (size_t j = 0; j < d; ++j)
    if (!isfinite(v[j])) return 0;
  return 1;
}

/** @brief Largest |v_j| (std::ranges::max over the absolute values). */
static ld max_abs(const ld* v, size_t d) {
  ld m = fabsl(v[0]);
  for (size_t j = 1; j < d; ++j)
    if (m < fabsl(v[j])) m = fabsl(v[j]);
  return m;
}

static void set_identity(ld* m, size_t d) {
  for (size_t i = 0; i < d * d; ++i) m[i] = 0;
  for (size_t i = 0; i < d; ++i) m[i * d + i] = 1;
}

/** @brief One candidate fit: coefficients, likelihood (score in @p score) and status. */
typedef struct Fit {
  ld* beta;
  size_t d;
  Evaluation evaluation;
  ld* score;
  Layout layout;
  Status status;
} Fit;

static void fit_free(Fit* f) {
  datamunge_free(f->beta);
  datamunge_free(f->score);
  f->beta = NULL;
  f->score = NULL;
}

/** @brief Maximizes one candidate with safeguarded BFGS steps; takes ownership of @p beta. */
static datamunge_status maximize(const Problem* pr, ld* beta, size_t d, Layout layout,
                                 const datamunge_stats_ZeroAugmentedCountOptions* options, Fit* out) {
  datamunge_status st = DATAMUNGE_OK;
  ld* metric = ldzeros(d * d);
  ld* score = ldzeros(d);
  ld* direction = ldzeros(d);
  ld* candidate = ldzeros(d);
  ld* next_score = ldzeros(d);
  out->beta = beta;
  out->d = d;
  out->layout = layout;
  out->score = NULL;
  if (!metric || !score || !direction || !candidate || !next_score) {
    st = no_memory();
    goto done;
  }
  set_identity(metric, d);
  Evaluation current = evaluate(pr, beta, d, layout, score);
  if (!isfinite(current.value) || (current.has_score && !all_finite(score, d))) {
    out->status = DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NUMERICAL_FAILURE;
    goto finish;
  }
  for (size_t iter = 0;; ++iter) {
    const ld norm = max_abs(score, d);
    if (norm <= options->tolerance) {
      out->status = DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_CONVERGED;
      goto finish;
    }
    if (iter == options->max_iterations) break;
    int accepted = 0;
    for (unsigned restart = 0; restart < 2 && !accepted; ++restart) {
      if (restart > 0) set_identity(metric, d);
      for (size_t j = 0; j < d; ++j) direction[j] = 0;
      if ((st = datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(metric, d, d), datamunge_cvec_ld_of(score, d),
                                                 datamunge_vec_ld_of(direction, d))) != DATAMUNGE_OK)
        goto done;
      ld predicted = 0.0L;
      for (size_t j = 0; j < d; ++j) predicted = predicted + direction[j] * score[j];
      const ld effect = max_abs(direction, d);
      ld scale = effect > 4 ? 4 / effect : 1;
      const ld av = fabsl(current.value);
      const ld rounding = 32 * LDBL_EPSILON * (1.0L < av ? av : 1.0L);
      for (unsigned trial = 0; trial < 64 && predicted > 0 && isfinite(predicted); ++trial, scale /= 2) {
        int same = 1;
        for (size_t j = 0; j < d; ++j) {
          candidate[j] = beta[j] + scale * direction[j];
          same &= candidate[j] == beta[j];
        }
        if (same) break;
        if (!all_finite(candidate, d)) continue;
        const Evaluation next = evaluate(pr, candidate, d, layout, next_score);
        if (next.value - current.value >= 1e-4L * scale * predicted - rounding &&
            (!next.has_score || all_finite(next_score, d))) {
          if ((st = datamunge_stats_update_likelihood_metric(metric, d, d, beta, candidate, score, next_score, d)) !=
              DATAMUNGE_OK)
            goto done;
          memcpy(beta, candidate, d * sizeof(ld));
          memcpy(score, next_score, d * sizeof(ld));
          current = next;
          accepted = 1;
          break;
        }
      }
    }
    if (!accepted) {
      out->status = DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NUMERICAL_FAILURE;
      goto finish;
    }
  }
  out->status = DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_ITERATION_LIMIT;
finish:
  out->evaluation = current;
  out->score = score;
  score = NULL;
done:
  datamunge_free(metric);
  datamunge_free(score);
  datamunge_free(direction);
  datamunge_free(candidate);
  datamunge_free(next_score);
  return st;
}

/** @brief Inverts the observed information from differentiating the joint score; *size = 0
 *         when inference fails. @p cov must hold d x d values. */
static datamunge_status covariance(const Problem* pr, const Fit* fit, const ld* transform, ld weight_sum, double* cov,
                                   size_t* size) {
  const size_t d = fit->d;
  *size = 0;
  datamunge_status st = DATAMUNGE_OK;
  ld* derivatives = ldzeros(d * d);
  ld* candidate = ldzeros(d);
  ld* s4 = ldzeros(4 * d);
  ld* corr = ldzeros(d * d);
  ld* scale = ldzeros(d);
  ld* L = ldzeros(d * d);
  ld* identity = ldzeros(d * d);
  ld* inverse = ldzeros(d * d);
  if (!derivatives || !candidate || !s4 || !corr || !scale || !L || !identity || !inverse) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < d; ++j) {
    const ld b = fabsl(fit->beta[j]);
    const ld h = .001L * (1.0L < b ? b : 1.0L);
    memcpy(candidate, fit->beta, d * sizeof(ld));
    const ld deltas[4] = {-2 * h, -h, h, 2 * h};
    for (int k = 0; k < 4; ++k) {
      candidate[j] = fit->beta[j] + deltas[k];
      if (!evaluate(pr, candidate, d, fit->layout, s4 + k * d).has_score) goto done;
    }
    const ld* a = s4;
    const ld* bb = s4 + d;
    const ld* c = s4 + 2 * d;
    const ld* e = s4 + 3 * d;
    for (size_t i = 0; i < d; ++i) derivatives[i * d + j] = ((e[i] - a[i]) - 8 * (c[i] - bb[i])) / (12 * h);
  }
  for (size_t i = 0; i < d; ++i) {
    const ld diag = derivatives[i * d + i];
    if (!(diag > 0) || !isfinite(diag)) goto done;
    scale[i] = sqrtl(diag);
    corr[i * d + i] = 1;
    for (size_t j = 0; j < i; ++j)
      corr[i * d + j] = ((derivatives[i * d + j] + derivatives[j * d + i]) / 2) / scale[i] / scale[j];
  }
  {
    int ok = 0;
    if ((st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(corr, d, d), datamunge_mat_ld_of(L, d, d), &ok)) !=
        DATAMUNGE_OK)
      goto done;
    if (!ok) goto done;
    for (size_t i = 0; i < d; ++i)
      if (!(L[i * d + i] > 1e-7L)) goto done;
    set_identity(identity, d);
    if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(
             datamunge_cmat_ld_of(L, d, d), ok, datamunge_cmat_ld_of(identity, d, d),
             datamunge_mat_ld_of(inverse, d, d))) != DATAMUNGE_OK)
      goto done;
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j <= i; ++j) {
        double v = 0;
        if ((st = output(inverse[i * d + j] * (transform[i] / scale[i]) * (transform[j] / scale[j]) / weight_sum, &v)) !=
            DATAMUNGE_OK)
          goto done;
        cov[i * d + j] = cov[j * d + i] = v;
      }
    *size = d;
  }
done:
  datamunge_free(derivatives);
  datamunge_free(candidate);
  datamunge_free(s4);
  datamunge_free(corr);
  datamunge_free(scale);
  datamunge_free(L);
  datamunge_free(identity);
  datamunge_free(inverse);
  return st;
}

/** @brief Scales the active rows of @p raw by column maxima into @p scaled (n x cols). */
static datamunge_status scale_design(datamunge_cmat_f64 raw, ld* scaled, const size_t* counts, int positive_only,
                                     ld* scales) {
  const size_t cols = raw.cols;
  for (size_t j = 0; j < cols; ++j) {
    scales[j] = 0;
    for (size_t i = 0; i < raw.rows; ++i)
      if (!positive_only || counts[i] > 0) {
        const ld a = fabsl((ld)cm(raw, i, j));
        scales[j] = scales[j] < a ? a : scales[j];
      }
    if (scales[j] == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zero-augmented count: an active design column is zero");
    for (size_t i = 0; i < raw.rows; ++i)
      if (!positive_only || counts[i] > 0) scaled[i * cols + j] = cm(raw, i, j) / scales[j];
  }
  return DATAMUNGE_OK;
}

/** @brief Library-owned SVD of an n x k long double matrix. */
typedef struct Svd {
  ld *U, *s, *V;
  size_t rows, cols, k;
  int converged;
} Svd;

static void svd_free(Svd* f) {
  datamunge_free(f->U);
  datamunge_free(f->s);
  datamunge_free(f->V);
  memset(f, 0, sizeof *f);
}

static datamunge_status svd(const ld* a, size_t rows, size_t cols, Svd* f) {
  memset(f, 0, sizeof *f);
  const size_t k = rows < cols ? rows : cols;
  f->rows = rows;
  f->cols = cols;
  f->k = k;
  f->U = ldzeros(rows * k);
  f->s = ldzeros(k);
  f->V = ldzeros(cols * k);
  if (!f->U || !f->s || !f->V) return no_memory();
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  datamunge_status st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(a, rows, cols), 0.0L, 60,
                                                datamunge_mat_ld_of(f->U, rows, k), f->s,
                                                datamunge_mat_ld_of(f->V, cols, k), &info);
  f->converged = info.converged != 0;
  return st;
}

static datamunge_status svd_solve(const Svd* f, const ld* b, ld* x) {
  for (size_t j = 0; j < f->cols; ++j) x[j] = 0;
  return datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(f->U, f->rows, f->k), f->s,
                                                    datamunge_cmat_ld_of(f->V, f->cols, f->k), -1.0L,
                                                    datamunge_cvec_ld_of(b, f->rows), datamunge_vec_ld_of(x, f->cols));
}

void datamunge_stats_ZeroAugmentedCountPrediction_clear(datamunge_stats_ZeroAugmentedCountPrediction* p) {
  if (!p) return;
  datamunge_free(p->count_mean);
  datamunge_free(p->zero_component_probability);
  datamunge_free(p->zero_probability);
  datamunge_free(p->mean);
  memset(p, 0, sizeof *p);
}

void datamunge_stats_ZeroAugmentedCountResult_clear(datamunge_stats_ZeroAugmentedCountResult* r) {
  if (!r) return;
  datamunge_free(r->count_coefficients);
  datamunge_free(r->zero_coefficients);
  datamunge_free(r->covariance);
  datamunge_stats_ZeroAugmentedCountPrediction_clear(&r->fitted);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_zero_augmented_count_predict(int model, const double* count_coefficients, size_t p,
                                                              const double* zero_coefficients, size_t q,
                                                              double dispersion, datamunge_cmat_f64 count_design,
                                                              datamunge_cmat_f64 zero_design, const double* offset,
                                                              size_t noffset,
                                                              datamunge_stats_ZeroAugmentedCountPrediction* out) {
  memset(out, 0, sizeof *out);
  const size_t n = count_design.rows;
  int finite = 1;
  for (size_t i = 0; i < count_design.rows && finite; ++i)
    for (size_t j = 0; j < count_design.cols && finite; ++j) finite = isfinite(cm(count_design, i, j));
  for (size_t i = 0; i < zero_design.rows && finite; ++i)
    for (size_t j = 0; j < zero_design.cols && finite; ++j) finite = isfinite(cm(zero_design, i, j));
  for (size_t j = 0; j < p && finite; ++j) finite = isfinite(count_coefficients[j]);
  for (size_t j = 0; j < q && finite; ++j) finite = isfinite(zero_coefficients[j]);
  for (size_t j = 0; j < noffset && finite; ++j) finite = isfinite(offset[j]);
  if (count_design.cols != p || zero_design.rows != n || (q != 0 && zero_design.cols != q) ||
      (noffset != 0 && noffset != n) || !(dispersion >= 0) || !isfinite(dispersion) ||
      (model != ZERO_INFLATED && model != HURDLE) || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zero-augmented count: incompatible prediction inputs");
  const size_t nn = n ? n : 1;
  out->n = n;
  out->count_mean = (double*)datamunge_alloc(nn * sizeof(double));
  out->zero_component_probability = (double*)datamunge_alloc(nn * sizeof(double));
  out->zero_probability = (double*)datamunge_alloc(nn * sizeof(double));
  out->mean = (double*)datamunge_alloc(nn * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!out->count_mean || !out->zero_component_probability || !out->zero_probability || !out->mean) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    ld eta = noffset == 0 ? 0 : offset[i];
    for (size_t j = 0; j < p; ++j) eta = fmal((ld)cm(count_design, i, j), count_coefficients[j], eta);
    ld gamma = 0;
    for (size_t j = 0; j < q; ++j) gamma = fmal((ld)cm(zero_design, i, j), zero_coefficients[j], gamma);
    if (!isfinite(eta) || !isfinite(gamma)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "zero-augmented count: predictor exceeds working range");
      goto done;
    }
    const ld pi = q == 0 ? 0.0L : expl(log_sigmoid(gamma));
    const ld other = q == 0 ? 1.0L : expl(log_sigmoid(-gamma));
    const ld mu = expl(eta);
    const ld ordinary_zero = log_zero(mu, dispersion);
    const ld truncated_mean = mu == 0 ? 1 : mu / -expm1l(ordinary_zero);
    if ((st = output(mu, &out->count_mean[i])) != DATAMUNGE_OK) goto done;
    if ((st = output(pi, &out->zero_component_probability[i])) != DATAMUNGE_OK) goto done;
    if ((st = output(model == HURDLE ? pi : pi + other * expl(ordinary_zero), &out->zero_probability[i])) !=
        DATAMUNGE_OK)
      goto done;
    if ((st = output(other * (model == HURDLE ? truncated_mean : mu), &out->mean[i])) != DATAMUNGE_OK) goto done;
  }
done:
  if (st != DATAMUNGE_OK) datamunge_stats_ZeroAugmentedCountPrediction_clear(out);
  return st;
}

/** @brief Candidate selection state. */
typedef struct Search {
  const Problem* pr;
  const datamunge_stats_ZeroAugmentedCountOptions* options;
  Fit best;
} Search;

/** @brief Fits one start (copied) and keeps it if it beats the best at a common likelihood
 *         scale, preferring a converged solution on a numerical tie. */
static datamunge_status consider(Search* s, const ld* start, size_t d, Layout layout) {
  ld* beta = ldzeros(d);
  if (!beta) return no_memory();
  memcpy(beta, start, d * sizeof(ld));
  Fit candidate;
  memset(&candidate, 0, sizeof candidate);
  datamunge_status st = maximize(s->pr, beta, d, layout, s->options, &candidate);
  if (st != DATAMUNGE_OK) {
    fit_free(&candidate);
    return st;
  }
  if (!isfinite(candidate.evaluation.value)) {
    fit_free(&candidate);
    return DATAMUNGE_OK;
  }
  const ld difference = candidate.evaluation.value - s->best.evaluation.value;
  const ld tolerance = 1e-11L * (1 + fabsl(candidate.evaluation.value));
  if (difference > tolerance ||
      (fabsl(difference) <= tolerance && s->best.status != DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_CONVERGED &&
       candidate.status == DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_CONVERGED)) {
    fit_free(&s->best);
    s->best = candidate;
  } else {
    fit_free(&candidate);
  }
  return DATAMUNGE_OK;
}

static datamunge_status fit_count(datamunge_cmat_f64 count_design, datamunge_cmat_f64 zero_design,
                                  const size_t* counts, size_t ncounts,
                                  const datamunge_stats_ZeroAugmentedCountOptions* options, Model model,
                                  datamunge_stats_ZeroAugmentedCountResult* out) {
  memset(out, 0, sizeof *out);
  const size_t n = count_design.rows, p = count_design.cols, q = zero_design.cols;
  const int nb = options->family == DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NEGATIVE_BINOMIAL;
  int finite = 1;
  for (size_t i = 0; i < count_design.rows && finite; ++i)
    for (size_t j = 0; j < count_design.cols && finite; ++j) finite = isfinite(cm(count_design, i, j));
  for (size_t i = 0; i < zero_design.rows && finite; ++i)
    for (size_t j = 0; j < zero_design.cols && finite; ++j) finite = isfinite(cm(zero_design, i, j));
  for (size_t j = 0; j < options->offset_size && finite; ++j) finite = isfinite(options->offset[j]);
  for (size_t j = 0; j < options->weights_size && finite; ++j)
    finite = options->weights[j] > 0 && isfinite(options->weights[j]);
  int all_zero = 1;
  for (size_t i = 0; i < ncounts; ++i) all_zero &= counts[i] == 0;
  if (p == 0 || q == 0 || n < (p < q ? q : p) || zero_design.rows != n || ncounts != n ||
      (options->offset_size != 0 && options->offset_size != n) ||
      (options->weights_size != 0 && options->weights_size != n) || options->max_iterations == 0 ||
      !(options->tolerance > 0 && options->tolerance < 1) ||
      (!nb && options->family != DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_POISSON) || !finite || all_zero)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "zero-augmented count: invalid inputs or no observed positive counts");
  const size_t limit = SIZE_MAX;
  if (p >= limit - q || p + q + 1 > limit / (p + q + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "zero-augmented count: parameter matrix exceeds capacity");
  datamunge_status st = DATAMUNGE_OK;
  Problem pr = {n, p, q, ldzeros(n * p), ldzeros(n * q), counts, ldzeros(n), ldzeros(n), model};
  ld* x_scale = ldzeros(p);
  ld* z_scale = ldzeros(q);
  Svd count_factor, zero_factor;
  memset(&count_factor, 0, sizeof count_factor);
  memset(&zero_factor, 0, sizeof zero_factor);
  const size_t dmax = p + q + 1;
  ld* ones = ldzeros(n);
  ld* constant = ldzeros(q);
  ld* projected = ldzeros(n);
  ld* rough = ldzeros(n);
  ld* adjusted = ldzeros(n);
  ld* mild = ldzeros(p);
  ld* strong = ldzeros(p);
  ld* start = ldzeros(dmax);
  ld* transform = ldzeros(dmax);
  Search search;
  memset(&search, 0, sizeof search);
  search.pr = &pr;
  search.options = options;
  search.best.evaluation.value = -INFINITY;
  search.best.status = DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NUMERICAL_FAILURE;
  if (!pr.x || !pr.z || !pr.offset || !pr.weights || !x_scale || !z_scale || !ones || !constant || !projected ||
      !rough || !adjusted || !mild || !strong || !start || !transform) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) pr.weights[i] = 1;
  if ((st = scale_design(count_design, pr.x, counts, model == HURDLE, x_scale)) != DATAMUNGE_OK) goto done;
  if ((st = scale_design(zero_design, pr.z, counts, 0, z_scale)) != DATAMUNGE_OK) goto done;
  if ((st = svd(pr.x, n, p, &count_factor)) != DATAMUNGE_OK) goto done;
  if ((st = svd(pr.z, n, q, &zero_factor)) != DATAMUNGE_OK) goto done;
  if (datamunge_linalg_SVDDecomposition_rank_ld(count_factor.s, count_factor.k, n, p, -1.0L) != p ||
      datamunge_linalg_SVDDecomposition_rank_ld(zero_factor.s, zero_factor.k, n, q, -1.0L) != q ||
      !count_factor.converged || !zero_factor.converged) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zero-augmented count: rank-deficient design");
    goto done;
  }
  ld weight_sum = 0, zero_weight = 0;
  for (size_t i = 0; i < n; ++i) {
    if (options->offset_size) pr.offset[i] = options->offset[i];
    if (options->weights_size) pr.weights[i] = options->weights[i];
    weight_sum += pr.weights[i];
    if (counts[i] == 0) zero_weight += pr.weights[i];
  }
  if (!isfinite(weight_sum)) {
    st = datamunge_error(DATAMUNGE_OVERFLOW, "zero-augmented count: sum of weights exceeds working range");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) pr.weights[i] /= weight_sum;
  const ld zero_fraction = zero_weight / weight_sum;
  for (size_t i = 0; i < n; ++i) ones[i] = 1;
  if ((st = svd_solve(&zero_factor, ones, constant)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(pr.z, n, q), datamunge_cvec_ld_of(constant, q),
                                             datamunge_vec_ld_of(projected, n))) != DATAMUNGE_OK)
    goto done;
  int supports_boundary = 1;
  for (size_t i = 0; i < n; ++i) supports_boundary &= projected[i] > 1e-10L;
  for (size_t i = 0; i < n; ++i) {
    rough[i] = logl(counts[i] + .5L) - pr.offset[i];
    adjusted[i] = logl(counts[i] == 0 ? 1.5L : counts[i] + .1L) - pr.offset[i];
  }
  if ((st = svd_solve(&count_factor, rough, mild)) != DATAMUNGE_OK) goto done;
  if ((st = svd_solve(&count_factor, adjusted, strong)) != DATAMUNGE_OK) goto done;
  static const double alphas[2] = {.15, 1.5};
  if (supports_boundary && (model == ZERO_INFLATED || zero_weight == 0)) {
    const Layout plain = {0, 0};
    if ((st = consider(&search, mild, p, plain)) != DATAMUNGE_OK) goto done;
    if (nb)
      for (int a = 0; a < 2; ++a) {
        memcpy(start, mild, p * sizeof(ld));
        start[p] = log(alphas[a]);
        const Layout dispersed = {0, 1};
        if ((st = consider(&search, start, p + 1, dispersed)) != DATAMUNGE_OK) goto done;
      }
  }
  if (zero_weight > 0 || !supports_boundary) {
    static const ld fractions[3] = {.2L, .55L, .9L};
    for (int f = 0; f < 3; ++f) {
      const ld fraction = fractions[f];
      const ld v = zero_fraction * (model == HURDLE ? 1 : fraction);
      const ld t = v < .005L ? .005L : v;
      const ld pi = .995L < t ? .995L : t; /* std::clamp(v, .005, .995) */
      memcpy(start, fraction < .5L ? mild : strong, p * sizeof(ld));
      const ld logit = logl(pi) - log1pl(-pi);
      for (size_t j = 0; j < q; ++j) start[p + j] = constant[j] * logit;
      const Layout zero_only = {1, 0};
      if ((st = consider(&search, start, p + q, zero_only)) != DATAMUNGE_OK) goto done;
      if (nb)
        for (int a = 0; a < 2; ++a) {
          start[p + q] = log(alphas[a]);
          const Layout both = {1, 1};
          if ((st = consider(&search, start, p + q + 1, both)) != DATAMUNGE_OK) goto done;
        }
    }
  }
  const Fit* best = &search.best;
  if (!best->beta) {
    st = datamunge_error(DATAMUNGE_OVERFLOW, "zero-augmented count: no finite starting likelihood");
    goto done;
  }
  {
    const size_t d = best->d;
    const ld alpha = best->layout.dispersion ? expl(best->beta[d - 1]) : 0;
    out->model = model;
    if ((st = output(alpha, &out->dispersion)) != DATAMUNGE_OK) goto done;
    if ((st = output(weight_sum * best->evaluation.value, &out->log_likelihood)) != DATAMUNGE_OK) goto done;
    out->status = best->status;
    out->count_coefficients = (double*)datamunge_alloc(p * sizeof(double));
    out->zero_coefficients = (double*)datamunge_alloc(q * sizeof(double));
    out->covariance = (double*)datamunge_alloc(d * d * sizeof(double));
    if (!out->count_coefficients || !out->zero_coefficients || !out->covariance) {
      st = no_memory();
      goto done;
    }
    out->count_coefficient_count = p;
    size_t t = 0;
    for (size_t j = 0; j < p; ++j) {
      transform[t++] = 1 / x_scale[j];
      if ((st = output(best->beta[j] * transform[t - 1], &out->count_coefficients[j])) != DATAMUNGE_OK) goto done;
    }
    if (best->layout.zero) {
      out->zero_coefficient_count = q;
      for (size_t j = 0; j < q; ++j) {
        transform[t++] = 1 / z_scale[j];
        if ((st = output(best->beta[p + j] * transform[t - 1], &out->zero_coefficients[j])) != DATAMUNGE_OK) goto done;
      }
    }
    if (best->layout.dispersion) transform[t++] = alpha;
    if (best->status == DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_CONVERGED) {
      if ((st = covariance(&pr, best, transform, weight_sum, out->covariance, &out->covariance_size)) != DATAMUNGE_OK)
        goto done;
      if (out->covariance_size == 0)
        out->status = DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NUMERICAL_FAILURE;
      else if (!best->layout.zero)
        out->status = DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NO_ZERO_COMPONENT;
      else if (nb && !best->layout.dispersion)
        out->status = DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_POISSON_BOUNDARY;
    }
    st = datamunge_stats_zero_augmented_count_predict((int)model, out->count_coefficients, p, out->zero_coefficients,
                                                      out->zero_coefficient_count, out->dispersion, count_design,
                                                      zero_design, options->offset, options->offset_size,
                                                      &out->fitted);
  }
done:
  fit_free(&search.best);
  datamunge_free(pr.x);
  datamunge_free(pr.z);
  datamunge_free(pr.offset);
  datamunge_free(pr.weights);
  datamunge_free(x_scale);
  datamunge_free(z_scale);
  svd_free(&count_factor);
  svd_free(&zero_factor);
  datamunge_free(ones);
  datamunge_free(constant);
  datamunge_free(projected);
  datamunge_free(rough);
  datamunge_free(adjusted);
  datamunge_free(mild);
  datamunge_free(strong);
  datamunge_free(start);
  datamunge_free(transform);
  if (st != DATAMUNGE_OK) datamunge_stats_ZeroAugmentedCountResult_clear(out);
  return st;
}

datamunge_status datamunge_stats_zero_inflated_count_regression(
    datamunge_cmat_f64 count_design, datamunge_cmat_f64 zero_design, const size_t* counts, size_t ncounts,
    const datamunge_stats_ZeroAugmentedCountOptions* options, datamunge_stats_ZeroAugmentedCountResult* out) {
  return fit_count(count_design, zero_design, counts, ncounts, options, ZERO_INFLATED, out);
}

datamunge_status datamunge_stats_hurdle_count_regression(
    datamunge_cmat_f64 count_design, datamunge_cmat_f64 zero_design, const size_t* counts, size_t ncounts,
    const datamunge_stats_ZeroAugmentedCountOptions* options, datamunge_stats_ZeroAugmentedCountResult* out) {
  return fit_count(count_design, zero_design, counts, ncounts, options, HURDLE, out);
}
