/** @file firth_logistic.c
 *  @brief Firth-penalized logistic regression by safeguarded quasi-Newton adjusted scoring. */
#include <datamunge/stats/firth_logistic.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "firth_logistic: out of memory");
}

static long double* lalloc(size_t count) {
  return (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
}

static long double max_l(long double a, long double b) { return a < b ? b : a; }

static long double roundoff(long double value) { return 64 * LDBL_EPSILON * max_l(1.0L, fabsl(value)); }

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "firth_logistic: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static long double probability(long double eta) {
  const long double tail = expl(-fabsl(eta));
  const long double smaller = tail / (1 + tail);
  return eta >= 0 ? 1 - smaller : smaller;
}

/* Scoring state at one coefficient vector. */
typedef struct {
  long double *probabilities, *score, *U, *s, *V;
  long double value;
} Eval;

static int eval_alloc(Eval* e, size_t n, size_t p) {
  memset(e, 0, sizeof *e);
  e->probabilities = lalloc(n);
  e->score = lalloc(p);
  e->U = lalloc(n * p);
  e->s = lalloc(p);
  e->V = lalloc(p * p);
  return e->probabilities && e->score && e->U && e->s && e->V;
}

static void eval_free(Eval* e) {
  datamunge_free(e->probabilities);
  datamunge_free(e->score);
  datamunge_free(e->U);
  datamunge_free(e->s);
  datamunge_free(e->V);
}

static void eval_swap(Eval* a, Eval* b) {
  const Eval t = *a;
  *a = *b;
  *b = t;
}

typedef struct {
  size_t n, p;
  const long double* design;           /* n x p, columns scaled to unit max. */
  const long double *successes, *failures, *weights;
  size_t max_iterations;
  double tolerance;
  /* Scratch. */
  long double *weighted, *raw_score, *adjustment;
  long double *metric, *direction, *shifts, *candidate, *shift, *change, *projected, *column;
  Eval trial;
} Problem;

/* Evaluates at beta into e; *ok is zero when the point is unusable. */
static datamunge_status evaluate(Problem* pr, const long double* beta, Eval* e, int* ok) {
  const size_t n = pr->n, p = pr->p;
  *ok = 0;
  long double log_likelihood = 0;
  for (size_t i = 0; i < n; ++i) {
    long double eta = 0.0L;
    for (size_t j = 0; j < p; ++j) eta = fmal(pr->design[i * p + j], beta[j], eta);
    if (!isfinite(eta)) return DATAMUNGE_OK;
    const long double successes = pr->successes[i], failures = pr->failures[i], weight = pr->weights[i];
    const long double count = successes + failures;
    const long double exp_tail = expl(-fabsl(eta));
    const long double smaller = exp_tail / (1 + exp_tail);
    const long double loss = log1pl(exp_tail);
    const long double adverse = eta >= 0 ? failures : successes;
    log_likelihood -= weight * (count * loss + adverse * fabsl(eta));
    e->probabilities[i] = eta >= 0 ? 1 - smaller : smaller;
    pr->raw_score[i] = weight * (eta >= 0 ? count * smaller - failures : successes - count * smaller);
    pr->adjustment[i] = eta >= 0 ? smaller - .5L : .5L - smaller;
    const long double root = sqrtl(weight * count) * sqrtl(exp_tail) / (1 + exp_tail);
    for (size_t j = 0; j < p; ++j) pr->weighted[i * p + j] = root * pr->design[i * p + j];
  }
  if (!isfinite(log_likelihood)) return DATAMUNGE_OK;
  for (size_t a = 0; a < n * p; ++a) e->U[a] = 0.0L;
  for (size_t a = 0; a < p * p; ++a) e->V[a] = 0.0L;
  for (size_t a = 0; a < p; ++a) e->s[a] = 0.0L;
  datamunge_linalg_SVDInfo info;
  memset(&info, 0, sizeof info);
  DATAMUNGE_TRY(datamunge_linalg_svd_ld(datamunge_cmat_ld_of(pr->weighted, n, p), 0.0L, 60, datamunge_mat_ld_of(e->U, n, p),
                                        e->s, datamunge_mat_ld_of(e->V, p, p), &info));
  if (!info.converged || datamunge_linalg_SVDDecomposition_rank_ld(e->s, p, n, p, -1.0L) != p) return DATAMUNGE_OK;
  for (size_t j = 0; j < p; ++j) log_likelihood += logl(e->s[j]);
  for (size_t j = 0; j < p; ++j) e->score[j] = 0.0L;
  for (size_t i = 0; i < n; ++i) {
    long double leverage = 0;
    for (size_t j = 0; j < p; ++j) leverage += e->U[i * p + j] * e->U[i * p + j];
    const long double adjusted = pr->raw_score[i] + leverage * pr->adjustment[i];
    for (size_t j = 0; j < p; ++j) e->score[j] += pr->design[i * p + j] * adjusted;
  }
  e->value = log_likelihood;
  *ok = 1;
  return DATAMUNGE_OK;
}

static long double inverse_entry(const Eval* e, size_t p, size_t row, size_t column) {
  long double value = 0;
  for (size_t j = 0; j < p; ++j) value += (e->V[row * p + j] / e->s[j]) * (e->V[column * p + j] / e->s[j]);
  return value;
}

static void scoring_metric(Problem* pr, const Eval* e, size_t fixed) {
  const size_t p = pr->p;
  long double* metric = pr->metric;
  long double* column = pr->column;
  for (size_t a = 0; a < p * p; ++a) metric[a] = 0.0L;
  for (size_t j = 0; j < p; ++j) column[j] = 0.0L;
  long double variance = 1;
  if (fixed < p) {
    for (size_t j = 0; j < p; ++j) column[j] = inverse_entry(e, p, j, fixed);
    variance = column[fixed];
  }
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k <= j; ++k)
      if (j != fixed && k != fixed)
        metric[j * p + k] = metric[k * p + j] = inverse_entry(e, p, j, k) - (column[j] / variance) * column[k];
}

static datamunge_status update_metric(Problem* pr, const long double* old_beta, const long double* new_beta,
                                      const long double* old_score, const long double* new_score, size_t fixed) {
  const size_t p = pr->p;
  long double *shift = pr->shift, *change = pr->change, *projected = pr->projected, *metric = pr->metric;
  long double curvature = 0, shift_norm = 0, change_norm = 0;
  for (size_t j = 0; j < p; ++j) {
    shift[j] = 0.0L;
    change[j] = 0.0L;
  }
  for (size_t j = 0; j < p; ++j) {
    if (j == fixed) continue;
    shift[j] = new_beta[j] - old_beta[j];
    change[j] = old_score[j] - new_score[j];
    curvature += shift[j] * change[j];
    shift_norm = hypotl(shift_norm, shift[j]);
    change_norm = hypotl(change_norm, change[j]);
  }
  if (!(curvature > 64 * LDBL_EPSILON * shift_norm * change_norm)) return DATAMUNGE_OK;
  for (size_t j = 0; j < p; ++j) projected[j] = 0.0L;
  DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(metric, p, p), datamunge_cvec_ld_of(change, p),
                                                 datamunge_vec_ld_of(projected, p)));
  long double quadratic = 0;
  for (size_t j = 0; j < p; ++j) quadratic += projected[j] * change[j];
  const long double coefficient = 1 + quadratic / curvature;
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k <= j; ++k) {
      const long double change_jk =
          shift[j] / curvature * (coefficient * shift[k] - projected[k]) - projected[j] * (shift[k] / curvature);
      metric[k * p + j] = metric[j * p + k] = metric[j * p + k] + change_jk;
    }
  return DATAMUNGE_OK;
}

static long double score_norm(const Problem* pr, const Eval* e, size_t fixed) {
  const size_t p = pr->p;
  long double norm = 0;
  for (size_t j = 0; j < p; ++j) {
    if (j == fixed) continue;
    long double information = 0;
    for (size_t k = 0; k < p; ++k) {
      const long double value = e->V[j * p + k] * e->s[k];
      information += value * value;
    }
    norm = max_l(norm, fabsl(e->score[j]) / sqrtl(information));
  }
  return norm;
}

/* Maximizes from (beta, current) with coefficient `fixed` held (none when fixed >= p). */
static datamunge_status maximize(Problem* pr, long double* beta, Eval* current, size_t fixed) {
  const size_t n = pr->n, p = pr->p;
  scoring_metric(pr, current, fixed);
  for (size_t iteration = 0; iteration < pr->max_iterations; ++iteration) {
    const long double norm = score_norm(pr, current, fixed);
    if (norm <= pr->tolerance) return DATAMUNGE_OK;
    int accepted = 0;
    for (int restart = 0; restart < 2 && !accepted; ++restart) {
      if (restart > 0) scoring_metric(pr, current, fixed);
      for (size_t j = 0; j < p; ++j) pr->direction[j] = 0.0L;
      DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(pr->metric, p, p),
                                                     datamunge_cvec_ld_of(current->score, p),
                                                     datamunge_vec_ld_of(pr->direction, p)));
      long double predicted = 0, effect = 0;
      for (size_t j = 0; j < p; ++j) predicted += pr->direction[j] * current->score[j];
      for (size_t i = 0; i < n; ++i) pr->shifts[i] = 0.0L;
      DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(pr->design, n, p),
                                                     datamunge_cvec_ld_of(pr->direction, p),
                                                     datamunge_vec_ld_of(pr->shifts, n)));
      for (size_t i = 0; i < n; ++i) effect = max_l(effect, fabsl(pr->shifts[i]));
      long double scale = effect > 5 ? 5 / effect : 1;
      for (int j = 0; j < 64 && predicted > 0 && isfinite(predicted); ++j, scale /= 2) {
        int same = 1;
        for (size_t k = 0; k < p; ++k) {
          pr->candidate[k] = beta[k] + scale * pr->direction[k];
          if (pr->candidate[k] != beta[k]) same = 0;
        }
        if (same) break;
        int ok = 0;
        DATAMUNGE_TRY(evaluate(pr, pr->candidate, &pr->trial, &ok));
        if (ok && pr->trial.value - current->value >= 1e-4L * scale * predicted - roundoff(current->value)) {
          DATAMUNGE_TRY(update_metric(pr, beta, pr->candidate, current->score, pr->trial.score, fixed));
          eval_swap(current, &pr->trial);
          memcpy(beta, pr->candidate, p * sizeof *beta);
          accepted = 1;
          break;
        }
      }
    }
    if (!accepted) {
      const long double numerical_floor = 32 * sqrtl(LDBL_EPSILON);
      if (norm <= max_l((long double)pr->tolerance, numerical_floor)) return DATAMUNGE_OK;
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "firth_logistic: adjusted scoring could not find a stationary point");
    }
  }
  if (score_norm(pr, current, fixed) <= pr->tolerance) return DATAMUNGE_OK;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "firth_logistic: iteration budget exhausted");
}

/* State of the profile callback. */
typedef struct {
  Problem* pr;
  const long double* beta;   /* Fitted coefficients. */
  const Eval* solution;      /* Fitted state. */
  long double baseline;      /* Fitted penalized log likelihood. */
  size_t j;                  /* Profiled coefficient. */
  double estimate;           /* Its estimate. */
  const long double* slope;  /* Conditional nuisance slopes. */
  long double* work_beta;    /* Profile coefficients. */
  Eval current;              /* Profile state. */
  long double* higher_beta;  /* A restricted fit beating the baseline. */
  Eval higher;               /* Its state. */
  int found_higher;          /* Nonzero when higher_* hold such a fit. */
} ProfileCtx;

static datamunge_status profile_fn(void* user, double value, double* out) {
  ProfileCtx* c = (ProfileCtx*)user;
  Problem* pr = c->pr;
  const size_t p = pr->p, j = c->j;
  if (value == c->estimate) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  long double* beta = c->work_beta;
  memcpy(beta, c->beta, p * sizeof *beta);
  const long double change = (long double)value - beta[j];
  for (size_t k = 0; k < p; ++k) beta[k] += change * c->slope[k];
  beta[j] = value;
  int ok = 0;
  DATAMUNGE_TRY(evaluate(pr, beta, &c->current, &ok));
  if (!ok && p > 1) {
    for (size_t k = 0; k < p; ++k) beta[k] = 0;
    beta[j] = value;
    DATAMUNGE_TRY(evaluate(pr, beta, &c->current, &ok));
  }
  if (!ok) {
    if (p == 1) {
      *out = -INFINITY;
      return DATAMUNGE_OK;
    }
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "firth_logistic: cannot initialize a nuisance fit for this profile value");
  }
  DATAMUNGE_TRY(maximize(pr, beta, &c->current, j));
  const long double difference = c->current.value - c->baseline;
  const long double tolerance = max_l(roundoff(c->baseline), 32.0L * pr->tolerance * pr->tolerance);
  if (difference > tolerance) {
    memcpy(c->higher_beta, beta, p * sizeof *beta);
    eval_swap(&c->higher, &c->current);
    c->found_higher = 1;
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "firth_logistic: profiling found a higher likelihood");
  }
  if (difference < -DBL_MAX) {
    *out = -INFINITY;
    return DATAMUNGE_OK;
  }
  return output(difference < 0.0L ? difference : 0.0L, out);
}

static datamunge_status profile_intervals(ProfileCtx* c, const long double* scales, double confidence,
                                          long double* slope, datamunge_stats_ProfileLikelihoodInterval* result) {
  const size_t p = c->pr->p;
  for (size_t j = 0; j < p; ++j) {
    double estimate = 0;
    DATAMUNGE_TRY(output(c->beta[j], &estimate));
    const long double variance = inverse_entry(c->solution, p, j, j);
    for (size_t k = 0; k < p; ++k) slope[k] = inverse_entry(c->solution, p, k, j) / variance;
    double step = 0;
    DATAMUNGE_TRY(output(sqrtl(variance), &step));
    const datamunge_stats_ProfileLikelihoodOptions o = {confidence, -INFINITY, INFINITY, step, 1e-8, 64, 128};
    c->j = j;
    c->estimate = estimate;
    c->slope = slope;
    datamunge_stats_ProfileLikelihoodInterval interval;
    memset(&interval, 0, sizeof interval);
    const datamunge_status st = datamunge_stats_profile_likelihood_interval(estimate, profile_fn, c, &o, &interval);
    if (st != DATAMUNGE_OK) return st;
    DATAMUNGE_TRY(output((long double)interval.lower.value / scales[j], &interval.lower.value));
    DATAMUNGE_TRY(output((long double)interval.upper.value / scales[j], &interval.upper.value));
    result[j] = interval;
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_FirthLogisticResult_clear(datamunge_stats_FirthLogisticResult* r) {
  if (!r) return;
  datamunge_free(r->coefficients);
  datamunge_free(r->covariance);
  datamunge_free(r->fitted);
  datamunge_free(r->intervals);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_firth_logistic_predict(const double* coefficients, size_t p, datamunge_cmat_f64 design,
                                                        double* out) {
  int valid = design.cols == p;
  for (size_t i = 0; valid && i < design.rows; ++i)
    for (size_t j = 0; j < design.cols; ++j)
      if (!isfinite(AT(design, i, j))) valid = 0;
  for (size_t j = 0; valid && j < p; ++j)
    if (!isfinite(coefficients[j])) valid = 0;
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "firth_logistic: invalid prediction design or coefficients");
  for (size_t i = 0; i < design.rows; ++i) {
    long double eta = 0;
    for (size_t j = 0; j < design.cols; ++j) {
      /* Materialize both long-double arguments before the call for TinyCC. */
      const long double predictor = AT(design, i, j);
      const long double coefficient = coefficients[j];
      eta = fmal(predictor, coefficient, eta);
    }
    if (!isfinite(eta)) return datamunge_error(DATAMUNGE_OVERFLOW, "firth_logistic: nonfinite query linear predictor");
    out[i] = (double)probability(eta);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_firth_logistic(datamunge_cmat_f64 design, const double* successes, size_t successes_size,
                                                const datamunge_stats_FirthLogisticOptions* options,
                                                datamunge_stats_FirthLogisticResult* out) {
  memset(out, 0, sizeof *out);
  const size_t n = design.rows, p = design.cols;
  int bad = p == 0 || n < p || successes_size != n || (options->trials_size != 0 && options->trials_size != n) ||
            (options->weights_size != 0 && options->weights_size != n) || options->max_iterations == 0 ||
            !(options->tolerance > 0 && options->tolerance < 1) ||
            !(options->confidence_level > 0 && options->confidence_level < 1);
  if (p != 0 && n >= p)
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < p; ++j)
        if (!isfinite(AT(design, i, j))) bad = 1;
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "firth_logistic: invalid model shape or options");

  Problem pr;
  memset(&pr, 0, sizeof pr);
  pr.n = n;
  pr.p = p;
  pr.max_iterations = options->max_iterations;
  pr.tolerance = options->tolerance;
  long double* x = lalloc(n * p);
  long double* scales = lalloc(p);
  long double* succ = lalloc(n);
  long double* fail = lalloc(n);
  long double* wts = lalloc(n);
  long double* beta = lalloc(p);
  long double* slope = lalloc(p);
  ProfileCtx ctx;
  memset(&ctx, 0, sizeof ctx);
  Eval sol;
  memset(&sol, 0, sizeof sol);
  datamunge_status st = DATAMUNGE_OK;
  pr.weighted = lalloc(n * p);
  pr.raw_score = lalloc(n);
  pr.adjustment = lalloc(n);
  pr.metric = lalloc(p * p);
  pr.direction = lalloc(p);
  pr.shifts = lalloc(n);
  pr.candidate = lalloc(p);
  pr.shift = lalloc(p);
  pr.change = lalloc(p);
  pr.projected = lalloc(p);
  pr.column = lalloc(p);
  ctx.work_beta = lalloc(p);
  ctx.higher_beta = lalloc(p);
  if (!x || !scales || !succ || !fail || !wts || !beta || !slope || !pr.weighted || !pr.raw_score || !pr.adjustment ||
      !pr.metric || !pr.direction || !pr.shifts || !pr.candidate || !pr.shift || !pr.change || !pr.projected ||
      !pr.column || !ctx.work_beta || !ctx.higher_beta || !eval_alloc(&pr.trial, n, p) || !eval_alloc(&sol, n, p) ||
      !eval_alloc(&ctx.current, n, p) || !eval_alloc(&ctx.higher, n, p)) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) scales[j] = max_l(scales[j], fabsl((long double)AT(design, i, j)));
    if (scales[j] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "firth_logistic: design is rank deficient");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) x[i * p + j] = AT(design, i, j) / scales[j];
  }
  for (size_t i = 0; i < n; ++i) {
    const double count = options->trials_size == 0 ? 1.0 : options->trials[i];
    const double weight = options->weights_size == 0 ? 1.0 : options->weights[i];
    const double observed = successes[i];
    if (!(count > 0) || !isfinite(count) || count != floor(count) || !(observed >= 0 && observed <= count) ||
        observed != floor(observed) || !(weight > 0) || !isfinite(weight)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "firth_logistic: invalid counts or weights");
      goto done;
    }
    succ[i] = observed;
    fail[i] = (long double)count - observed;
    wts[i] = weight;
  }
  pr.design = x;
  pr.successes = succ;
  pr.failures = fail;
  pr.weights = wts;
  int ok = 0;
  if ((st = evaluate(&pr, beta, &sol, &ok)) != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "firth_logistic: design is numerically rank deficient at initialization");
    goto done;
  }
  if ((st = maximize(&pr, beta, &sol, p)) != DATAMUNGE_OK) goto done;
  if (options->profile_intervals) {
    out->intervals = (datamunge_stats_ProfileLikelihoodInterval*)datamunge_calloc(
        p, sizeof(datamunge_stats_ProfileLikelihoodInterval));
    if (!out->intervals) {
      st = no_memory();
      goto done;
    }
    out->interval_count = p;
    for (int attempt = 0;; ++attempt) {
      ctx.pr = &pr;
      ctx.beta = beta;
      ctx.solution = &sol;
      ctx.baseline = sol.value;
      ctx.found_higher = 0;
      st = profile_intervals(&ctx, scales, options->confidence_level, slope, out->intervals);
      if (st == DATAMUNGE_OK) break;
      if (!ctx.found_higher) goto done;
      if (attempt == 8) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "firth_logistic: profiling repeatedly found a higher likelihood");
        goto done;
      }
      memcpy(beta, ctx.higher_beta, p * sizeof *beta);
      eval_swap(&sol, &ctx.higher);
      if ((st = maximize(&pr, beta, &sol, p)) != DATAMUNGE_OK) goto done;
    }
  }
  {
    long double log_likelihood = sol.value;
    for (size_t j = 0; j < p; ++j) log_likelihood += logl(scales[j]);
    if ((st = output(log_likelihood, &out->penalized_log_likelihood)) != DATAMUNGE_OK) goto done;
  }
  out->p = p;
  out->n = n;
  out->coefficients = (double*)datamunge_calloc(p, sizeof(double));
  out->covariance = (double*)datamunge_calloc(p * p, sizeof(double));
  out->fitted = (double*)datamunge_calloc(n, sizeof(double));
  if (!out->coefficients || !out->covariance || !out->fitted) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    if ((st = output(beta[j] / scales[j], &out->coefficients[j])) != DATAMUNGE_OK) goto done;
    for (size_t k = 0; k <= j; ++k) {
      double c = 0;
      if ((st = output(inverse_entry(&sol, p, j, k) / scales[j] / scales[k], &c)) != DATAMUNGE_OK) goto done;
      out->covariance[j * p + k] = out->covariance[k * p + j] = c;
    }
  }
  for (size_t i = 0; i < n; ++i)
    if ((st = output(sol.probabilities[i], &out->fitted[i])) != DATAMUNGE_OK) goto done;
done:
  datamunge_free(x);
  datamunge_free(scales);
  datamunge_free(succ);
  datamunge_free(fail);
  datamunge_free(wts);
  datamunge_free(beta);
  datamunge_free(slope);
  datamunge_free(pr.weighted);
  datamunge_free(pr.raw_score);
  datamunge_free(pr.adjustment);
  datamunge_free(pr.metric);
  datamunge_free(pr.direction);
  datamunge_free(pr.shifts);
  datamunge_free(pr.candidate);
  datamunge_free(pr.shift);
  datamunge_free(pr.change);
  datamunge_free(pr.projected);
  datamunge_free(pr.column);
  datamunge_free(ctx.work_beta);
  datamunge_free(ctx.higher_beta);
  eval_free(&pr.trial);
  eval_free(&sol);
  eval_free(&ctx.current);
  eval_free(&ctx.higher);
  if (st != DATAMUNGE_OK) datamunge_stats_FirthLogisticResult_clear(out);
  return st;
}
