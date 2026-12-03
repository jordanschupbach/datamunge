/** @file likelihood_glmm.c
 *  @brief Adaptive group integrals and their derivatives for a single Gaussian random intercept.
 */
#include <datamunge/stats/likelihood_glmm.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include "../random/kernels.h"
#include "likelihood_bfgs.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Error message of every out-of-range output. */
#define LG_OUTPUT_RANGE "likelihood GLMM: result exceeds finite reporting range"

/** @brief Allocation-failure status. */
static datamunge_status lg_no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "likelihood GLMM: out of memory");
}

/** @brief Zeroed long double array of @p n (at least one) elements, or NULL. */
static long double* lg_ld(size_t n) {
  long double* p;
  if (n > SIZE_MAX / sizeof(long double)) return NULL;
  p = (long double*)datamunge_alloc((n ? n : 1) * sizeof(long double));
  if (p) {
    size_t i;
    for (i = 0; i < n; ++i) p[i] = 0;
  }
  return p;
}

/** @brief Midpoint without overflow, correctly rounded where possible (algorithm of P0811R3). */
static long double lg_midpoint(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = a < 0 ? -a : a;
  const long double abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Converts a working number to a finite public output. */
static datamunge_status lg_output(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, LG_OUTPUT_RANGE);
  *out = (double)x;
  return DATAMUNGE_OK;
}

/** @brief Inverse logit evaluated from the smaller tail exponential. */
static long double lg_logistic(long double eta) {
  const long double z = expl(-fabsl(eta));
  return (eta >= 0 ? 1 : z) / (1 + z);
}

/** @brief Compiled data for repeated marginal likelihood evaluations, with work space. */
typedef struct lg_problem {
  long double* x;            /**< Scaled n x p fixed design. */
  size_t n;                  /**< Rows. */
  size_t p;                  /**< Fixed effects. */
  const size_t* counts;      /**< Successes or counts. */
  long double* trials;       /**< Binomial trials per row. */
  long double* offset;       /**< Fixed offsets. */
  long double* constants;    /**< Binomial log combinations. */
  size_t* rows;              /**< Row indices grouped by label (ascending within a group). */
  size_t* group_start;       /**< ngroups + 1 offsets into rows. */
  size_t ngroups;            /**< Observed groups. */
  long double* rule_x;       /**< Hermite nodes. */
  long double* rule_lw;      /**< Log normalized weights. */
  size_t nrule;              /**< Nodes. */
  int poisson;               /**< Poisson in place of binomial. */
  long double* eta;          /**< Work: linear predictor (n). */
  long double* mode_score;   /**< Work: p + 1. */
  long double* lcs;          /**< Work: log-curvature score, p + 1. */
  long double* group_score;  /**< Work: p + 1. */
  long double* node_score;   /**< Work: p + 1. */
} lg_problem;

/** @brief Row log mass and its derivatives with respect to the link predictor. */
typedef struct lg_row {
  long double value;    /**< Log probability of the observed count. */
  long double residual; /**< First derivative of the log mass. */
  long double weight;   /**< Negative second derivative. */
  long double change;   /**< Derivative of the weight. */
} lg_row;

/** @brief Standard-normal mode and negative log posterior curvature in one group. */
typedef struct lg_mode {
  long double u;         /**< Conditional mode of the standardized random intercept. */
  long double curvature; /**< Curvature at u, including the prior. */
} lg_mode;

/** @brief std::min(0.0L, v). */
static long double lg_min0(long double v) { return v < 0.0L ? v : 0.0L; }

/** @brief Evaluates an observed outcome and its link-scale likelihood derivatives. */
static lg_row lg_evaluate_row(const lg_problem* pr, size_t i, long double eta) {
  const long double y = (long double)pr->counts[i];
  lg_row r;
  if (!isfinite(eta)) {
    r.value = -(long double)INFINITY;
    r.residual = -eta;
    r.weight = 0;
    r.change = 0;
    return r;
  }
  if (pr->poisson) {
    const long double mean = expl(eta);
    r.value = isfinite(mean) ? datamunge_random_poisson_log_mass(y, eta, mean) : -(long double)INFINITY;
    r.residual = y - mean;
    r.weight = mean;
    r.change = mean;
    return r;
  }
  {
    const long double e = expl(-fabsl(eta)), a = log1pl(e);
    const long double p = (eta >= 0 ? 1 : e) / (1 + e), q = (eta >= 0 ? e : 1) / (1 + e);
    const long double failures = pr->trials[i] - y;
    const long double weight = pr->trials[i] * p * q;
    r.value = pr->constants[i] + y * (lg_min0(eta) - a) + failures * (lg_min0(-eta) - a);
    r.residual = y * q - failures * p;
    r.weight = weight;
    r.change = weight * (q - p);
    return r;
  }
}

/** @brief Group score and negative second derivative along the standardized intercept at @p u. */
static void lg_group_eval(const lg_problem* pr, const long double* eta, const size_t* rows, size_t nrows,
                          long double sigma, long double u, long double* score, long double* curvature) {
  long double residual = 0, weight = 0;
  size_t k;
  for (k = 0; k < nrows; ++k) {
    const lg_row row = lg_evaluate_row(pr, rows[k], eta[rows[k]] + sigma * u);
    residual += row.residual;
    weight += row.weight;
  }
  *score = sigma * residual - u;
  *curvature = 1 + sigma * sigma * weight;
}

/** @brief Concave score and information along the standardized random intercept. */
static lg_mode lg_conditional_mode(const lg_problem* pr, const long double* eta, const size_t* rows, size_t nrows,
                                   long double sigma) {
  const lg_mode zero = {0, 0};
  long double score, curvature, lower = 0, upper = 0, u = 0, s, h;
  int j;
  lg_group_eval(pr, eta, rows, nrows, sigma, 0, &score, &curvature);
  if (score == 0 && isfinite(curvature)) {
    lg_mode m;
    m.u = 0;
    m.curvature = curvature;
    return m;
  }
  if (isnan(score)) return zero;
  if (score > 0) {
    upper = 1;
    for (j = 0; j < 200; ++j) {
      lg_group_eval(pr, eta, rows, nrows, sigma, upper, &s, &h);
      if (!(s > 0)) break;
      upper *= 2;
    }
    lg_group_eval(pr, eta, rows, nrows, sigma, upper, &s, &h);
    if (!(s <= 0)) return zero;
  } else {
    lower = -1;
    for (j = 0; j < 200; ++j) {
      lg_group_eval(pr, eta, rows, nrows, sigma, lower, &s, &h);
      if (!(s < 0)) break;
      lower *= 2;
    }
    lg_group_eval(pr, eta, rows, nrows, sigma, lower, &s, &h);
    if (!(s >= 0)) return zero;
  }
  for (j = 0; j < 256; ++j) {
    long double change, margin, big, trial, next;
    lg_group_eval(pr, eta, rows, nrows, sigma, u, &s, &h);
    change = s / h;
    /* std::max({1, |u|, 1 / sigma}) */
    big = 1.0L;
    if (big < fabsl(u)) big = fabsl(u);
    if (big < 1 / sigma) big = 1 / sigma;
    margin = 32 * LDBL_EPSILON * big;
    if (isfinite(h) && (s == 0 || fabsl(change) <= margin / (1.0L < sigma ? sigma : 1.0L))) {
      lg_mode m;
      m.u = u;
      m.curvature = h;
      return m;
    }
    if (s > 0) lower = u;
    else upper = u;
    trial = u + change;
    next = trial > lower && trial < upper ? trial : lg_midpoint(lower, upper);
    if (next == u) {
      lg_mode m;
      m.u = u;
      m.curvature = isfinite(h) ? h : 0;
      return m;
    }
    u = next;
  }
  return zero;
}

/** @brief Adds one group's adaptive integral and full score (@p value, @p score of p + 1). */
static int lg_integrate_group(lg_problem* pr, const long double* eta, const size_t* rows, size_t nrows,
                              long double sigma, long double* value, long double* score) {
  const lg_mode mode = lg_conditional_mode(pr, eta, rows, nrows, sigma);
  const size_t p = pr->p;
  long double variance, sum_weight = 0, sum_change = 0, spread, peak, sum = 0;
  long double* mode_score = pr->mode_score;
  long double* lcs = pr->lcs;
  long double* gs = pr->group_score;
  long double* ns = pr->node_score;
  size_t j, k, r;
  if (!(mode.curvature > 0)) return 0;
  variance = sigma * sigma;
  for (j = 0; j <= p; ++j) mode_score[j] = lcs[j] = gs[j] = 0;
  for (k = 0; k < nrows; ++k) {
    const size_t i = rows[k];
    const lg_row row = lg_evaluate_row(pr, i, eta[i] + sigma * mode.u);
    sum_weight += row.weight;
    sum_change += row.change;
    for (j = 0; j < p; ++j) {
      mode_score[j] -= sigma * row.weight * pr->x[i * p + j];
      lcs[j] += row.change * pr->x[i * p + j];
    }
  }
  for (j = 0; j < p; ++j) {
    mode_score[j] /= mode.curvature;
    lcs[j] = (variance / mode.curvature) * (lcs[j] + sigma * mode_score[j] * sum_change);
  }
  mode_score[p] = mode.u * (1 - variance * sum_weight) / mode.curvature;
  lcs[p] = (variance / mode.curvature) * (2 * sum_weight + sigma * (mode.u + mode_score[p]) * sum_change);

  spread = sqrtl(2 / mode.curvature);
  peak = -(long double)INFINITY;
  for (r = 0; r < pr->nrule; ++r) {
    const long double rx = pr->rule_x[r];
    const long double shift = spread * rx, u = mode.u + shift;
    long double v = pr->rule_lw[r] + rx * rx - .5L * u * u, residual = 0, derivative_u, weight;
    for (j = 0; j <= p; ++j) ns[j] = 0;
    for (k = 0; k < nrows; ++k) {
      const size_t i = rows[k];
      const lg_row row = lg_evaluate_row(pr, i, eta[i] + sigma * u);
      v += row.value;
      residual += row.residual;
      for (j = 0; j < p; ++j) ns[j] += row.residual * pr->x[i * p + j];
    }
    if (!isfinite(v)) continue;
    ns[p] = sigma * u * residual;
    derivative_u = sigma * residual - u;
    for (j = 0; j <= p; ++j) ns[j] += derivative_u * (mode_score[j] - .5L * shift * lcs[j]);
    if (v > peak) {
      const long double rescale = expl(peak - v);
      sum *= rescale;
      for (j = 0; j <= p; ++j) gs[j] *= rescale;
      peak = v;
    }
    weight = expl(v - peak);
    sum += weight;
    for (j = 0; j <= p; ++j) gs[j] += weight * ns[j];
  }
  if (!(sum > 0)) return 0;
  *value += peak + logl(sum) - .5L * logl(mode.curvature);
  for (j = 0; j <= p; ++j) score[j] += gs[j] / sum - .5L * lcs[j];
  return 1;
}

/** @brief Forms fixed-effect predictors with their known offsets into @p eta. */
static void lg_linear_predictor(const lg_problem* pr, const long double* beta, long double* eta) {
  size_t i, j;
  for (i = 0; i < pr->n; ++i) eta[i] = pr->offset[i];
  for (i = 0; i < pr->n; ++i)
    for (j = 0; j < pr->p; ++j) eta[i] = fmal(pr->x[i * pr->p + j], beta[j], eta[i]);
}

/** @brief Evaluates the fixed-effect boundary (d = p) or integrated (d = p + 1) likelihood: on
 *         success *has_score = 1 with the per-observation value and score (d values), otherwise
 *         *has_score = 0 and *value = -inf (an empty evaluation). */
static void lg_evaluate(lg_problem* pr, const long double* beta, size_t d, int random, long double* value,
                        long double* score, int* has_score) {
  long double* eta = pr->eta;
  long double v = 0;
  size_t i, j;
  *has_score = 0;
  *value = -(long double)INFINITY;
  lg_linear_predictor(pr, beta, eta);
  for (j = 0; j < d; ++j) score[j] = 0;
  if (random) {
    const long double sigma = expl(beta[d - 1]);
    size_t g;
    if (!(sigma > 0) || !isfinite(sigma * sigma)) return;
    for (g = 0; g < pr->ngroups; ++g)
      if (!lg_integrate_group(pr, eta, pr->rows + pr->group_start[g], pr->group_start[g + 1] - pr->group_start[g],
                              sigma, &v, score))
        return;
  } else {
    for (i = 0; i < pr->n; ++i) {
      const lg_row row = lg_evaluate_row(pr, i, eta[i]);
      v += row.value;
      for (j = 0; j < d; ++j) score[j] += row.residual * pr->x[i * pr->p + j];
    }
  }
  if (!isfinite(v)) return;
  for (j = 0; j < d; ++j)
    if (!isfinite(score[j])) return;
  v /= (long double)pr->n;
  for (j = 0; j < d; ++j) score[j] /= (long double)pr->n;
  *value = v;
  *has_score = 1;
}

/** @brief One fitted candidate, including its optimization outcome. */
typedef struct lg_candidate {
  long double* beta;  /**< Working fixed coefficients and optional log SD (d values). */
  size_t d;           /**< Parameters. */
  long double value;  /**< Objective at beta (-inf when empty). */
  long double* score; /**< Score at beta (d values). */
  int has_score;      /**< Whether the evaluation is nonempty. */
  datamunge_stats_LikelihoodGLMMStatus status; /**< Optimization status before the covariance. */
  int random;         /**< Includes a positive random-intercept SD. */
} lg_candidate;

/** @brief Releases a candidate. */
static void lg_candidate_free(lg_candidate* c) {
  datamunge_free(c->beta);
  datamunge_free(c->score);
  c->beta = c->score = NULL;
}

/** @brief Copies @p src into @p dst (allocating). */
static datamunge_status lg_candidate_copy(lg_candidate* dst, const lg_candidate* src) {
  *dst = *src;
  dst->beta = lg_ld(src->d);
  dst->score = lg_ld(src->d);
  if (!dst->beta || !dst->score) {
    lg_candidate_free(dst);
    return lg_no_memory();
  }
  memcpy(dst->beta, src->beta, src->d * sizeof(long double));
  memcpy(dst->score, src->score, src->d * sizeof(long double));
  return DATAMUNGE_OK;
}

/** @brief BFGS objective state: two evaluation slots. */
typedef struct lg_objective {
  lg_problem* pr;          /**< The problem. */
  int random;              /**< Likelihood selector. */
  long double value[2];    /**< Slot values. */
  long double* score[2];   /**< Slot scores (d each). */
  int has_score[2];        /**< Slot emptiness. */
  int filled[2];           /**< Whether a slot holds an evaluation. */
} lg_objective;

/** @brief Evaluates into a slot (likelihood_bfgs callback). */
static datamunge_status lg_objective_evaluate(void* user, const long double* parameters, size_t d, int slot,
                                              long double* value, long double* score, int* has_score) {
  lg_objective* o = (lg_objective*)user;
  lg_evaluate(o->pr, parameters, d, o->random, &o->value[slot], o->score[slot], &o->has_score[slot]);
  o->filled[slot] = 1;
  *value = o->value[slot];
  *has_score = o->has_score[slot];
  if (o->has_score[slot]) memcpy(score, o->score[slot], d * sizeof(long double));
  return DATAMUNGE_OK;
}

/** @brief Accepts the trial (slot 1 becomes slot 0). */
static datamunge_status lg_objective_accept(void* user) {
  lg_objective* o = (lg_objective*)user;
  long double* t = o->score[0];
  o->value[0] = o->value[1];
  o->score[0] = o->score[1];
  o->score[1] = t;
  o->has_score[0] = o->has_score[1];
  o->filled[0] = o->filled[1];
  return DATAMUNGE_OK;
}

/** @brief Maximizes either likelihood from @p start (d values, consumed into the candidate). */
static datamunge_status lg_maximize(lg_problem* pr, long double* start, size_t d, int random,
                                    const datamunge_stats_LikelihoodGLMMOptions* options, lg_candidate* out) {
  lg_objective o;
  datamunge_stats_LikelihoodObjective objective;
  datamunge_stats_LikelihoodStatus code = DATAMUNGE_STATS_LIKELIHOOD_NUMERICAL_FAILURE;
  datamunge_status st;
  memset(&o, 0, sizeof o);
  memset(out, 0, sizeof *out);
  o.pr = pr;
  o.random = random;
  o.score[0] = lg_ld(d);
  o.score[1] = lg_ld(d);
  if (!o.score[0] || !o.score[1]) {
    datamunge_free(o.score[0]);
    datamunge_free(o.score[1]);
    datamunge_free(start);
    return lg_no_memory();
  }
  objective.evaluate = lg_objective_evaluate;
  objective.accept = lg_objective_accept;
  objective.user = &o;
  st = datamunge_stats_maximize_likelihood(start, d, options->max_iterations, options->tolerance, &objective, &code);
  datamunge_free(o.score[1]);
  if (st != DATAMUNGE_OK) {
    datamunge_free(o.score[0]);
    datamunge_free(start);
    return st;
  }
  out->beta = start;
  out->d = d;
  out->value = o.value[0];
  out->score = o.score[0];
  out->has_score = o.has_score[0];
  out->status = code == DATAMUNGE_STATS_LIKELIHOOD_CONVERGED         ? DATAMUNGE_STATS_LIKELIHOOD_GLMM_CONVERGED
                : code == DATAMUNGE_STATS_LIKELIHOOD_ITERATION_LIMIT ? DATAMUNGE_STATS_LIKELIHOOD_GLMM_ITERATION_LIMIT
                                                                     : DATAMUNGE_STATS_LIKELIHOOD_GLMM_NUMERICAL_FAILURE;
  out->random = random;
  return DATAMUNGE_OK;
}

/** @brief Inverts the observed information and transforms the log SD to SD; *ok = 0 when unavailable. */
static datamunge_status lg_covariance(lg_problem* pr, const lg_candidate* fit, const long double* scales,
                                      double* out, int* ok) {
  const size_t d = fit->d;
  long double* jac = lg_ld(d * d);
  long double* corr = lg_ld(d * d);
  long double* L = lg_ld(d * d);
  long double* eye = lg_ld(d * d);
  long double* inv = lg_ld(d * d);
  long double* beta = lg_ld(d);
  long double* coordinate = lg_ld(d);
  long double* restore = lg_ld(d);
  long double* s4 = lg_ld(4 * d);
  datamunge_status st = DATAMUNGE_OK;
  size_t i, j;
  int chol_ok = 0;
  *ok = 0;
  if (!jac || !corr || !L || !eye || !inv || !beta || !coordinate || !restore || !s4) {
    st = lg_no_memory();
    goto done;
  }
  for (j = 0; j < d; ++j) {
    const long double h = .0002L * (1.0L < fabsl(fit->beta[j]) ? fabsl(fit->beta[j]) : 1.0L);
    const long double steps[4] = {-2 * h, -h, h, 2 * h};
    int k, has = 0;
    long double v;
    memcpy(beta, fit->beta, d * sizeof(long double));
    for (k = 0; k < 4; ++k) {
      beta[j] = fit->beta[j] + steps[k];
      lg_evaluate(pr, beta, d, fit->random, &v, s4 + (size_t)k * d, &has);
      if (!has) goto done;
    }
    for (i = 0; i < d; ++i) {
      const long double* a = s4;
      const long double* b = s4 + d;
      const long double* c = s4 + 2 * d;
      const long double* e = s4 + 3 * d;
      jac[i * d + j] = ((e[i] - a[i]) - 8 * (c[i] - b[i])) / (12 * h);
    }
  }
  for (i = 0; i < d; ++i) {
    if (!(jac[i * d + i] > 0) || !isfinite(jac[i * d + i])) goto done;
    coordinate[i] = sqrtl(jac[i * d + i]);
    corr[i * d + i] = 1;
    for (j = 0; j < i; ++j) {
      corr[i * d + j] = .5L * (jac[i * d + j] + jac[j * d + i]) / coordinate[i] / coordinate[j];
      if (!isfinite(corr[i * d + j])) goto done;
    }
  }
  st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(corr, d, d), datamunge_mat_ld_of(L, d, d), &chol_ok);
  if (st != DATAMUNGE_OK || !chol_ok) goto done;
  for (i = 0; i < d; ++i)
    if (!(L[i * d + i] > 1e-7L)) goto done;
  for (i = 0; i < d; ++i) eye[i * d + i] = 1;
  st = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(datamunge_cmat_ld_of(L, d, d), chol_ok,
                                                              datamunge_cmat_ld_of(eye, d, d),
                                                              datamunge_mat_ld_of(inv, d, d));
  if (st != DATAMUNGE_OK) goto done;
  for (j = 0; j < pr->p; ++j) restore[j] = 1 / scales[j] / coordinate[j];
  if (fit->random) restore[d - 1] = expl(fit->beta[d - 1]) / coordinate[d - 1];
  for (i = 0; i < d; ++i)
    for (j = 0; j <= i; ++j) {
      double r = 0;
      st = lg_output(inv[i * d + j] * restore[i] * restore[j] / (long double)pr->n, &r);
      if (st != DATAMUNGE_OK) goto done;
      out[i * d + j] = out[j * d + i] = r;
    }
  *ok = 1;
done:
  datamunge_free(jac);
  datamunge_free(corr);
  datamunge_free(L);
  datamunge_free(eye);
  datamunge_free(inv);
  datamunge_free(beta);
  datamunge_free(coordinate);
  datamunge_free(restore);
  datamunge_free(s4);
  return st;
}

/** @brief Builds the Gauss-Hermite rule for the normalized exp(-x^2) measure from the Jacobi matrix. */
static datamunge_status lg_quadrature(size_t points, lg_problem* pr) {
  long double* jacobi;
  long double* values;
  long double* vectors;
  datamunge_status st;
  size_t j;
  pr->rule_x = lg_ld(points);
  pr->rule_lw = lg_ld(points);
  if (!pr->rule_x || !pr->rule_lw) return lg_no_memory();
  pr->nrule = points;
  if (points == 1) return DATAMUNGE_OK; /* {0, 0} */
  jacobi = lg_ld(points * points);
  values = lg_ld(points);
  vectors = lg_ld(points * points);
  if (!jacobi || !values || !vectors) {
    st = lg_no_memory();
    goto done;
  }
  for (j = 1; j < points; ++j) jacobi[j * points + j - 1] = jacobi[(j - 1) * points + j] = sqrtl(j / 2.0L);
  st = datamunge_linalg_symmetric_eigen_ld(datamunge_cmat_ld_of(jacobi, points, points), values,
                                           datamunge_mat_ld_of(vectors, points, points));
  if (st != DATAMUNGE_OK) goto done;
  for (j = 0; j < points; ++j) {
    const long double weight = fabsl(vectors[j]);
    if (!(weight > 0) || !isfinite(weight) || !isfinite(values[j])) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "likelihood GLMM: invalid Gauss–Hermite rule");
      goto done;
    }
    pr->rule_x[j] = values[j];
    pr->rule_lw[j] = 2 * logl(weight);
  }
done:
  datamunge_free(jacobi);
  datamunge_free(values);
  datamunge_free(vectors);
  return st;
}

/** @brief Releases a problem's arrays. */
static void lg_problem_free(lg_problem* pr) {
  datamunge_free(pr->x);
  datamunge_free(pr->trials);
  datamunge_free(pr->offset);
  datamunge_free(pr->constants);
  datamunge_free(pr->rows);
  datamunge_free(pr->group_start);
  datamunge_free(pr->rule_x);
  datamunge_free(pr->rule_lw);
  datamunge_free(pr->eta);
  datamunge_free(pr->mode_score);
  datamunge_free(pr->lcs);
  datamunge_free(pr->group_score);
  datamunge_free(pr->node_score);
}

void datamunge_stats_LikelihoodGLMMFit_free(datamunge_stats_LikelihoodGLMMFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->group_levels);
  datamunge_free(fit->group_modes);
  datamunge_free(fit->fitted);
  datamunge_free(fit->covariance);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_likelihood_glmm_predict(datamunge_stats_GLMMFamily family,
                                                         const double* coefficients, size_t ncoefficients,
                                                         const size_t* levels, size_t nlevels, const double* modes,
                                                         size_t nmodes, const double* design, size_t m, size_t cols,
                                                         const size_t* groups, size_t ngroups, const double* offset,
                                                         size_t noffset, double* out) {
  size_t i, j;
  int bad = cols != ncoefficients || (ngroups != 0 && ngroups != m) || (noffset != 0 && noffset != m) ||
            nlevels != nmodes || (family != DATAMUNGE_STATS_GLMM_BINOMIAL && family != DATAMUNGE_STATS_GLMM_POISSON);
  for (i = 1; !bad && i < nlevels; ++i)
    if (levels[i] < levels[i - 1]) bad = 1;
  for (i = 0; !bad && i < nmodes; ++i)
    if (!isfinite(modes[i])) bad = 1;
  for (i = 0; !bad && i < ncoefficients; ++i)
    if (!isfinite(coefficients[i])) bad = 1;
  for (i = 0; !bad && i < m * cols; ++i)
    if (!isfinite(design[i])) bad = 1;
  for (i = 0; !bad && i < noffset; ++i)
    if (!isfinite(offset[i])) bad = 1;
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "likelihood GLMM: invalid prediction input");
  for (i = 0; i < m; ++i) {
    long double eta = noffset == 0 ? 0 : offset[i];
    for (j = 0; j < cols; ++j) eta = fmal((long double)design[i * cols + j], coefficients[j], eta);
    if (ngroups != 0) {
      size_t lo = 0, hi = nlevels; /* lower_bound */
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (levels[mid] < groups[i]) lo = mid + 1;
        else hi = mid;
      }
      if (lo != nlevels && levels[lo] == groups[i]) eta += modes[lo];
    }
    DATAMUNGE_TRY(lg_output(family == DATAMUNGE_STATS_GLMM_POISSON ? expl(eta) : lg_logistic(eta), &out[i]));
  }
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of row indices by group label (@p tmp has n slots). */
static void lg_sort_rows(size_t* idx, size_t* tmp, size_t n, const size_t* groups) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = groups[idx[j]] < groups[idx[i]] ? idx[j++] : idx[i++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

datamunge_status datamunge_stats_fit_likelihood_glmm(const double* design, size_t n, size_t p, const size_t* counts,
                                                     size_t ncounts, const size_t* groups, size_t ngroups,
                                                     const datamunge_stats_LikelihoodGLMMOptions* options,
                                                     datamunge_stats_LikelihoodGLMMFit* out) {
  static const long double log_sds[3] = {-.7L, .4L, 1.25L};
  const int poisson = options->family == DATAMUNGE_STATS_GLMM_POISSON;
  const size_t capacity = (size_t)PTRDIFF_MAX / sizeof(long double); /* std::vector<long double>::max_size() */
  lg_problem pr;
  datamunge_stats_LikelihoodGLMMFit result;
  lg_candidate fixed, best, trial;
  long double *rough = NULL, *scales = NULL, *svd_u = NULL, *svd_s = NULL, *svd_v = NULL, *start = NULL;
  size_t* tmp = NULL;
  size_t i, j, g, s;
  int positive = 0, failure = 0, have_best = 0;
  datamunge_status st = DATAMUNGE_OK;
  memset(&pr, 0, sizeof pr);
  memset(&result, 0, sizeof result);
  memset(&fixed, 0, sizeof fixed);
  memset(&best, 0, sizeof best);
  memset(&trial, 0, sizeof trial);
  {
    int bad = p == 0 || n < p || n != ncounts || n != ngroups ||
              (!poisson && options->family != DATAMUNGE_STATS_GLMM_BINOMIAL) ||
              (options->ntrials != 0 && (poisson || options->ntrials != n)) ||
              (options->noffset != 0 && options->noffset != n) || options->quadrature_points == 0 ||
              options->quadrature_points > 48 || options->max_iterations == 0 ||
              !(options->tolerance > 0 && options->tolerance < 1);
    for (i = 0; !bad && i < n * p; ++i)
      if (!isfinite(design[i])) bad = 1;
    for (i = 0; !bad && i < options->noffset; ++i)
      if (!isfinite(options->offset[i])) bad = 1;
    if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "likelihood GLMM: invalid designs, family or controls");
  }
  if (p >= capacity || p + 1 > capacity / (p + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "likelihood GLMM: coefficient information exceeds storage capacity");

  pr.n = n;
  pr.p = p;
  pr.counts = counts;
  pr.poisson = poisson;
  pr.x = lg_ld(n * p);
  pr.trials = lg_ld(n);
  pr.offset = lg_ld(n);
  pr.constants = lg_ld(n);
  pr.eta = lg_ld(n);
  pr.mode_score = lg_ld(p + 1);
  pr.lcs = lg_ld(p + 1);
  pr.group_score = lg_ld(p + 1);
  pr.node_score = lg_ld(p + 1);
  pr.rows = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  pr.group_start = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  rough = lg_ld(n);
  scales = lg_ld(p);
  if (!pr.x || !pr.trials || !pr.offset || !pr.constants || !pr.eta || !pr.mode_score || !pr.lcs ||
      !pr.group_score || !pr.node_score || !pr.rows || !pr.group_start || !tmp || !rough || !scales) {
    st = lg_no_memory();
    goto done;
  }
  for (i = 0; i < n; ++i) pr.trials[i] = 1;
  if ((st = lg_quadrature(options->quadrature_points, &pr)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i) {
    const size_t trials = options->ntrials == 0 ? 1 : options->trials[i];
    if (options->noffset != 0) pr.offset[i] = options->offset[i];
    if (!poisson && (trials == 0 || counts[i] > trials)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "likelihood GLMM: binomial successes exceed trials or trials are zero");
      goto done;
    }
    positive |= counts[i] > 0;
    failure |= counts[i] < trials;
    if (poisson) {
      rough[i] = logl(counts[i] + .5L) - pr.offset[i];
    } else {
      const size_t other = trials - counts[i];
      long double small, large;
      pr.trials[i] = (long double)trials;
      rough[i] = logl(counts[i] + .5L) - logl(other + .5L) - pr.offset[i];
      small = (long double)(other < counts[i] ? other : counts[i]);
      large = (long double)(counts[i] < other ? other : counts[i]);
      pr.constants[i] = datamunge_random_gamma_increment(large + 1, small) - lgammal(small + 1);
    }
  }
  /* Rows grouped by label in ascending label order (std::map), ascending within a group. */
  for (i = 0; i < n; ++i) pr.rows[i] = i;
  lg_sort_rows(pr.rows, tmp, n, groups);
  for (i = 0; i < n; ++i)
    if (i == 0 || groups[pr.rows[i]] != groups[pr.rows[i - 1]]) pr.group_start[pr.ngroups++] = i;
  pr.group_start[pr.ngroups] = n;
  if (!positive || (!poisson && !failure) || pr.ngroups < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "likelihood GLMM: need outcome variation and at least two groups");
    goto done;
  }
  for (j = 0; j < p; ++j) {
    for (i = 0; i < n; ++i) {
      const long double a = fabsl((long double)design[i * p + j]);
      if (scales[j] < a) scales[j] = a;
    }
    if (scales[j] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "likelihood GLMM: zero fixed design column");
      goto done;
    }
    for (i = 0; i < n; ++i) pr.x[i * p + j] = design[i * p + j] / scales[j];
  }
  {
    datamunge_linalg_SVDInfo info;
    memset(&info, 0, sizeof info);
    svd_u = lg_ld(n * p);
    svd_s = lg_ld(p);
    svd_v = lg_ld(p * p);
    start = lg_ld(p);
    if (!svd_u || !svd_s || !svd_v || !start) {
      st = lg_no_memory();
      goto done;
    }
    st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(pr.x, n, p), 0, 60, datamunge_mat_ld_of(svd_u, n, p), svd_s,
                                 datamunge_mat_ld_of(svd_v, p, p), &info);
    if (st != DATAMUNGE_OK) goto done;
    if (!info.converged || datamunge_linalg_SVDDecomposition_rank_ld(svd_s, p, n, p, -1) != p) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "likelihood GLMM: rank-deficient fixed design");
      goto done;
    }
    st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(svd_u, n, p), svd_s,
                                                    datamunge_cmat_ld_of(svd_v, p, p), -1,
                                                    datamunge_cvec_ld_of(rough, n), datamunge_vec_ld_of(start, p));
    if (st != DATAMUNGE_OK) goto done;
  }
  result.family = options->family;
  result.status = DATAMUNGE_STATS_LIKELIHOOD_GLMM_NUMERICAL_FAILURE;
  result.ngroups = pr.ngroups;
  result.group_levels = (size_t*)datamunge_alloc(pr.ngroups * sizeof(size_t));
  result.group_modes = (double*)datamunge_alloc(pr.ngroups * sizeof(double));
  result.coefficients = (double*)datamunge_alloc(p * sizeof(double));
  result.fitted = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!result.group_levels || !result.group_modes || !result.coefficients || !result.fitted) {
    st = lg_no_memory();
    goto done;
  }
  for (g = 0; g < pr.ngroups; ++g) {
    result.group_levels[g] = groups[pr.rows[pr.group_start[g]]];
    result.group_modes[g] = 0;
  }

  st = lg_maximize(&pr, start, p, 0, options, &fixed);
  start = NULL;
  if (st != DATAMUNGE_OK) goto done;
  if (!fixed.has_score) {
    long double* zeros = lg_ld(p);
    lg_candidate_free(&fixed);
    if (!zeros) {
      st = lg_no_memory();
      goto done;
    }
    if ((st = lg_maximize(&pr, zeros, p, 0, options, &fixed)) != DATAMUNGE_OK) goto done;
  }
  if ((st = lg_candidate_copy(&best, &fixed)) != DATAMUNGE_OK) goto done;
  have_best = 1;
  for (s = 0; s < 3; ++s) {
    long double gap, near_;
    long double* begin = lg_ld(p + 1);
    if (!begin) {
      st = lg_no_memory();
      goto done;
    }
    memcpy(begin, fixed.beta, p * sizeof(long double));
    begin[p] = log_sds[s];
    if ((st = lg_maximize(&pr, begin, p + 1, 1, options, &trial)) != DATAMUNGE_OK) goto done;
    gap = trial.value - best.value;
    near_ = 1e-12L * (1 + fabsl(trial.value));
    if (trial.has_score &&
        (!best.has_score || gap > near_ ||
         (fabsl(gap) <= near_ && best.status != DATAMUNGE_STATS_LIKELIHOOD_GLMM_CONVERGED &&
          trial.status == DATAMUNGE_STATS_LIKELIHOOD_GLMM_CONVERGED))) {
      lg_candidate_free(&best);
      best = trial;
      memset(&trial, 0, sizeof trial);
    } else {
      lg_candidate_free(&trial);
    }
  }
  if (!best.has_score) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "likelihood GLMM: no usable fixed or random-effect candidate");
    goto done;
  }
  {
    const long double sigma = best.random ? expl(best.beta[best.d - 1]) : 0;
    if ((st = lg_output(sigma, &result.random_intercept_sd)) != DATAMUNGE_OK) goto done;
    if ((st = lg_output(best.value * n, &result.log_likelihood)) != DATAMUNGE_OK) goto done;
    for (j = 0; j < p; ++j)
      if ((st = lg_output(best.beta[j] / scales[j], &result.coefficients[j])) != DATAMUNGE_OK) goto done;
    result.ncoefficients = p;
    if (best.random) {
      lg_linear_predictor(&pr, best.beta, pr.eta);
      for (g = 0; g < pr.ngroups; ++g) {
        const lg_mode mode = lg_conditional_mode(&pr, pr.eta, pr.rows + pr.group_start[g],
                                                 pr.group_start[g + 1] - pr.group_start[g], sigma);
        if ((st = lg_output(sigma * mode.u, &result.group_modes[g])) != DATAMUNGE_OK) goto done;
      }
    }
  }
  result.status = best.status;
  if (best.status == DATAMUNGE_STATS_LIKELIHOOD_GLMM_CONVERGED) {
    const size_t d = best.d;
    int ok = 0;
    result.covariance = (double*)datamunge_alloc(d * d * sizeof(double));
    if (!result.covariance) {
      st = lg_no_memory();
      goto done;
    }
    if ((st = lg_covariance(&pr, &best, scales, result.covariance, &ok)) != DATAMUNGE_OK) goto done;
    if (!ok) {
      datamunge_free(result.covariance);
      result.covariance = NULL;
      result.status = DATAMUNGE_STATS_LIKELIHOOD_GLMM_NUMERICAL_FAILURE;
    } else {
      result.covariance_dim = d;
      if (!best.random) result.status = DATAMUNGE_STATS_LIKELIHOOD_GLMM_ZERO_VARIANCE;
    }
  }
  result.nfitted = n;
  st = datamunge_stats_likelihood_glmm_predict(result.family, result.coefficients, p, result.group_levels,
                                               result.ngroups, result.group_modes, result.ngroups, design, n, p, groups,
                                               ngroups, options->offset, options->noffset, result.fitted);
done:
  (void)have_best;
  lg_candidate_free(&fixed);
  lg_candidate_free(&best);
  lg_candidate_free(&trial);
  lg_problem_free(&pr);
  datamunge_free(tmp);
  datamunge_free(rough);
  datamunge_free(scales);
  datamunge_free(svd_u);
  datamunge_free(svd_s);
  datamunge_free(svd_v);
  datamunge_free(start);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_LikelihoodGLMMFit_free(&result);
    return st;
  }
  *out = result;
  return DATAMUNGE_OK;
}
