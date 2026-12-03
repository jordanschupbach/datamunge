/** @file negative_binomial_regression.c
 *  @brief NB2 likelihood at fixed dispersion, Newton coefficient fits and a golden-section
 *         profile over log dispersion.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/stats/negative_binomial_regression.h>

#include "../random/kernels.h"
#include "likelihood_newton.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
typedef datamunge_stats_NegativeBinomialRegressionStatus Status;

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "negative_binomial_regression: out of memory");
}

static long double ld_max(long double a, long double b) { return a < b ? b : a; }

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "negative_binomial_regression: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief A scaled NB2 design and the fixed per-row inputs. */
typedef struct Problem {
  const long double* x; /**< n x p column-scaled design */
  const size_t* counts;
  const long double* offsets;
  const long double* weights;
  size_t n, p;
  long double alpha;   /**< Dispersion of the current coefficient fit. */
  long double* linear; /**< n */
  long double* score[2];
  long double* info[2];
} Problem;

/** @brief Count log mass: Poisson at alpha = 0, else NB2. */
static long double log_mass(size_t count, long double eta, long double mean, long double alpha) {
  if (alpha == 0) return datamunge_random_poisson_log_mass((long double)count, eta, mean);
  return datamunge_random_negative_binomial_log_mass(count, mean, 1 / alpha, alpha * mean);
}

static datamunge_status linear_of(const Problem* pr, const long double* beta, long double* out) {
  return datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(pr->x, pr->n, pr->p), datamunge_cvec_ld_of(beta, pr->p),
                                          datamunge_vec_ld_of(out, pr->n));
}

/** @brief Likelihood, score and information at fixed alpha into @p sc / @p in; *ok is 0 when a
 *         mean is not positive and finite (value -inf). */
static datamunge_status evaluate_into(Problem* pr, const long double* beta, long double alpha, long double* value,
                                      long double* sc, long double* in, int* ok) {
  const size_t p = pr->p;
  DATAMUNGE_TRY(linear_of(pr, beta, pr->linear));
  memset(sc, 0, p * sizeof(long double));
  memset(in, 0, p * p * sizeof(long double));
  long double total = 0;
  *ok = 1;
  for (size_t i = 0; i < pr->n; ++i) {
    const long double eta = pr->linear[i] + pr->offsets[i];
    const long double mu = expl(eta);
    if (!(mu > 0) || !isfinite(mu) || !isfinite(alpha * mu)) {
      *ok = 0;
      *value = -(long double)INFINITY;
      return DATAMUNGE_OK;
    }
    const size_t count = pr->counts[i];
    const long double weight = pr->weights[i];
    total += weight * log_mass(count, eta, mu, alpha);
    const long double reciprocal = 1 / (1 + alpha * mu);
    const long double score = weight * (count - mu) * reciprocal;
    const long double info = weight * (mu * reciprocal) * ((1 + alpha * count) * reciprocal);
    const long double* xi = pr->x + i * p;
    for (size_t j = 0; j < p; ++j) {
      sc[j] += score * xi[j];
      for (size_t k = 0; k <= j; ++k) in[j * p + k] += info * xi[j] * xi[k];
    }
  }
  *value = total;
  return DATAMUNGE_OK;
}

static datamunge_status model_evaluate(void* user, const long double* beta, size_t d, int slot, long double* value,
                                       const long double** score, size_t* score_size, datamunge_cmat_ld* info) {
  Problem* pr = (Problem*)user;
  (void)d;
  int ok = 0;
  DATAMUNGE_TRY(evaluate_into(pr, beta, pr->alpha, value, pr->score[slot], pr->info[slot], &ok));
  *score = pr->score[slot];
  *score_size = ok ? pr->p : 0;
  *info = ok ? datamunge_cmat_ld_of(pr->info[slot], pr->p, pr->p) : datamunge_cmat_ld_of(pr->info[slot], 0, 0);
  return DATAMUNGE_OK;
}

static datamunge_status model_accept(void* user) {
  Problem* pr = (Problem*)user;
  long double* t = pr->score[0];
  pr->score[0] = pr->score[1];
  pr->score[1] = t;
  t = pr->info[0];
  pr->info[0] = pr->info[1];
  pr->info[1] = t;
  return DATAMUNGE_OK;
}

static datamunge_status model_step_effect(void* user, const long double* step, size_t dim, long double* maximum_out,
                                          int* separates) {
  Problem* pr = (Problem*)user;
  (void)dim;
  DATAMUNGE_TRY(linear_of(pr, step, pr->linear));
  long double maximum = 0, violation = 0, improvement = 0;
  for (size_t i = 0; i < pr->n; ++i) {
    const long double value = pr->linear[i];
    if (!isfinite(value)) {
      *maximum_out = (long double)INFINITY;
      *separates = 0;
      return DATAMUNGE_OK;
    }
    maximum = ld_max(maximum, fabsl(value));
    if (pr->counts[i] == 0) {
      violation = ld_max(violation, value);
      improvement = ld_max(improvement, -value);
    } else {
      violation = ld_max(violation, fabsl(value));
    }
  }
  const long double rounding = 64 * LDBL_EPSILON * maximum;
  *maximum_out = maximum;
  *separates = violation <= rounding && improvement > rounding;
  return DATAMUNGE_OK;
}

/** @brief A coefficient fit at fixed alpha. */
typedef struct Fit {
  long double* beta;
  datamunge_stats_NewtonFit nf;
  Status status;
} Fit;

static void fit_clear(Fit* f) {
  datamunge_free(f->beta);
  datamunge_stats_NewtonFit_clear(&f->nf);
  memset(f, 0, sizeof *f);
}

/** @brief Conditional coefficient fit from @p initial at dispersion @p alpha; *found is 0 when the
 *         starting information is singular. */
static datamunge_status fit_coefficients(Problem* pr, const long double* initial, long double alpha,
                                         const datamunge_stats_NegativeBinomialRegressionOptions* opt, Fit* out,
                                         int* found) {
  memset(out, 0, sizeof *out);
  out->beta = (long double*)datamunge_alloc(pr->p * sizeof(long double));
  if (!out->beta) return no_memory();
  memcpy(out->beta, initial, pr->p * sizeof(long double));
  pr->alpha = alpha;
  const datamunge_stats_NewtonObjective objective = {model_evaluate, model_accept, model_step_effect, pr};
  datamunge_status st = datamunge_stats_maximize_likelihood_newton(out->beta, pr->p, opt->max_iterations,
                                                                   opt->tolerance, 1, &objective, &out->nf);
  if (st != DATAMUNGE_OK) {
    fit_clear(out);
    return st;
  }
  *found = out->nf.found;
  switch (out->nf.status) {
    case DATAMUNGE_STATS_NEWTON_CONVERGED: out->status = DATAMUNGE_STATS_NEGATIVE_BINOMIAL_CONVERGED; break;
    case DATAMUNGE_STATS_NEWTON_ITERATION_LIMIT: out->status = DATAMUNGE_STATS_NEGATIVE_BINOMIAL_ITERATION_LIMIT; break;
    case DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE:
      out->status = DATAMUNGE_STATS_NEGATIVE_BINOMIAL_NUMERICAL_FAILURE;
      break;
    case DATAMUNGE_STATS_NEWTON_SEPARATED: out->status = DATAMUNGE_STATS_NEGATIVE_BINOMIAL_SEPARATED; break;
  }
  if (!*found) fit_clear(out);
  return DATAMUNGE_OK;
}

/** @brief The selected point of the dispersion profile. */
typedef struct Profile {
  Fit fit;
  long double alpha;
  Status status;
} Profile;

/** @brief State of the profile objective. */
typedef struct ProfileState {
  Problem* pr;
  const Fit* poisson;
  const datamunge_stats_NegativeBinomialRegressionOptions* opt;
  Profile* best;
  long double threshold;
  bool evaluated;
} ProfileState;

/** @brief Profile log likelihood at log dispersion @p log_alpha, recording the best converged point. */
static datamunge_status profile_value(ProfileState* s, long double log_alpha, long double* out) {
  const long double alpha = expl(log_alpha);
  Fit fit;
  int found = 0;
  DATAMUNGE_TRY(fit_coefficients(s->pr, s->poisson->beta, alpha, s->opt, &fit, &found));
  if (!found || fit.status != DATAMUNGE_STATS_NEGATIVE_BINOMIAL_CONVERGED) {
    fit_clear(&fit);
    *out = -(long double)INFINITY;
    return DATAMUNGE_OK;
  }
  s->evaluated = true;
  const long double likelihood = fit.nf.value;
  if (likelihood > s->best->fit.nf.value && likelihood > s->poisson->nf.value + s->threshold) {
    if (s->best->fit.beta != s->poisson->beta) fit_clear(&s->best->fit);
    s->best->fit = fit;
    s->best->alpha = alpha;
    s->best->status = DATAMUNGE_STATS_NEGATIVE_BINOMIAL_CONVERGED;
  } else {
    fit_clear(&fit);
  }
  *out = likelihood;
  return DATAMUNGE_OK;
}

/** @brief Grows an array of long doubles. */
static datamunge_status push(long double** a, size_t* n, size_t* cap, long double v) {
  if (*n == *cap) {
    const size_t c = *cap ? 2 * *cap : 64;
    long double* b = (long double*)datamunge_realloc(*a, c * sizeof(long double));
    if (!b) return no_memory();
    *a = b;
    *cap = c;
  }
  (*a)[(*n)++] = v;
  return DATAMUNGE_OK;
}

/** @brief Brackets and refines positive dispersion modes against the Poisson fit. @p best starts
 *         as a borrowed copy of @p poisson (its beta pointer equal to poisson's). */
static datamunge_status profile(Problem* pr, const Fit* poisson,
                                const datamunge_stats_NegativeBinomialRegressionOptions* opt, Profile* best) {
  best->fit = *poisson;
  best->alpha = 0;
  best->status = poisson->status;
  if (poisson->status != DATAMUNGE_STATS_NEGATIVE_BINOMIAL_CONVERGED) return DATAMUNGE_OK;
  const long double av = fabsl(poisson->nf.value);
  ProfileState s = {pr, poisson, opt, best, 128 * LDBL_EPSILON * (1.0L < av ? av : 1.0L), false};
  best->status = DATAMUNGE_STATS_NEGATIVE_BINOMIAL_POISSON_BOUNDARY;
  size_t top = 0;
  for (size_t i = 0; i < pr->n; ++i)
    if (top < pr->counts[i]) top = pr->counts[i];
  const size_t scale = 1 < top ? top : 1;
  const long double lower = -36 - logl((long double)scale);
  const long double cap = logl((long double)DBL_MAX);
  long double *grid = NULL, *scores = NULL;
  size_t ng = 0, ns = 0, cg = 0, cs = 0;
  datamunge_status st = DATAMUNGE_OK;
  for (long double x = lower; x <= 20; x += 2) {
    long double v = 0;
    if ((st = push(&grid, &ng, &cg, x)) != DATAMUNGE_OK) goto done;
    if ((st = profile_value(&s, x, &v)) != DATAMUNGE_OK) goto done;
    if ((st = push(&scores, &ns, &cs, v)) != DATAMUNGE_OK) goto done;
  }
  while (scores[ns - 1] > scores[ns - 2] && scores[ns - 1] > poisson->nf.value + s.threshold &&
         grid[ng - 1] + 2 < cap) {
    long double v = 0;
    if ((st = push(&grid, &ng, &cg, grid[ng - 1] + 2)) != DATAMUNGE_OK) goto done;
    if ((st = profile_value(&s, grid[ng - 1], &v)) != DATAMUNGE_OK) goto done;
    if ((st = push(&scores, &ns, &cs, v)) != DATAMUNGE_OK) goto done;
  }
  {
    const long double golden = (sqrtl(5.0L) - 1) / 2;
    for (size_t i = 1; i + 1 < ng; ++i) {
      if (scores[i] <= poisson->nf.value + s.threshold || scores[i] < scores[i - 1] || scores[i] < scores[i + 1])
        continue;
      long double a = grid[i - 1], b = grid[i + 1];
      long double x = datamunge_lerpl(a, b, 1 - golden), y = datamunge_lerpl(a, b, golden);
      long double fx = 0, fy = 0;
      if ((st = profile_value(&s, x, &fx)) != DATAMUNGE_OK) goto done;
      if ((st = profile_value(&s, y, &fy)) != DATAMUNGE_OK) goto done;
      for (size_t j = 0; j < opt->max_iterations && b - a > opt->tolerance; ++j) {
        if (fx < fy) {
          a = x;
          x = y;
          fx = fy;
          y = datamunge_lerpl(a, b, golden);
          if ((st = profile_value(&s, y, &fy)) != DATAMUNGE_OK) goto done;
        } else {
          b = y;
          y = x;
          fy = fx;
          x = datamunge_lerpl(a, b, 1 - golden);
          if ((st = profile_value(&s, x, &fx)) != DATAMUNGE_OK) goto done;
        }
      }
      if (b - a > opt->tolerance && best->alpha > 0 && logl(best->alpha) >= grid[i - 1] &&
          logl(best->alpha) <= grid[i + 1])
        best->status = DATAMUNGE_STATS_NEGATIVE_BINOMIAL_ITERATION_LIMIT;
    }
  }
  if (!s.evaluated || (best->alpha > 0 && best->alpha >= expl(grid[ng - 1])))
    best->status = DATAMUNGE_STATS_NEGATIVE_BINOMIAL_NUMERICAL_FAILURE;
done:
  datamunge_free(grid);
  datamunge_free(scores);
  return st;
}

/** @brief Observed information of the coefficients and log dispersion at an interior fit
 *         ((p + 1) x (p + 1), lower triangle). */
static datamunge_status joint_information(Problem* pr, const Profile* fit, long double* result) {
  const size_t p = pr->p, q = p + 1;
  memset(result, 0, q * q * sizeof(long double));
  long double* sc = (long double*)datamunge_alloc(p * sizeof(long double));
  long double* in = (long double*)datamunge_alloc(p * p * sizeof(long double));
  datamunge_status st = DATAMUNGE_OK;
  if (!sc || !in) {
    st = no_memory();
    goto done;
  }
  {
    long double value = 0;
    int ok = 0;
    if ((st = evaluate_into(pr, fit->fit.beta, fit->alpha, &value, sc, in, &ok)) != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < p; ++j)
      for (size_t k = 0; k <= j; ++k) result[j * q + k] = ok ? in[j * p + k] : 0;
  }
  if ((st = linear_of(pr, fit->fit.beta, pr->linear)) != DATAMUNGE_OK) goto done;
  {
    const long double h = .001L;
    const long double alpha[4] = {fit->alpha * expl(-2 * h), fit->alpha * expl(-h), fit->alpha * expl(h),
                                  fit->alpha * expl(2 * h)};
    for (size_t i = 0; i < pr->n; ++i) {
      const long double eta = pr->linear[i] + pr->offsets[i];
      const long double mu = expl(eta);
      const size_t count = pr->counts[i];
      const long double weight = pr->weights[i];
      const long double reciprocal = 1 / (1 + fit->alpha * mu);
      const long double cross = weight * (count - mu) * (fit->alpha * mu * reciprocal) * reciprocal;
      for (size_t j = 0; j < p; ++j) result[p * q + j] += cross * pr->x[i * p + j];
      const long double base = log_mass(count, eta, mu, fit->alpha);
      const long double inner = (log_mass(count, eta, mu, alpha[1]) - base) + (log_mass(count, eta, mu, alpha[2]) - base);
      const long double outer = (log_mass(count, eta, mu, alpha[0]) - base) + (log_mass(count, eta, mu, alpha[3]) - base);
      result[p * q + p] += weight * (outer - 16 * inner) / (12 * h * h);
    }
  }
done:
  datamunge_free(sc);
  datamunge_free(in);
  return st;
}

datamunge_stats_NegativeBinomialRegressionOptions datamunge_stats_NegativeBinomialRegressionOptions_default(void) {
  datamunge_stats_NegativeBinomialRegressionOptions o;
  memset(&o, 0, sizeof o);
  o.max_iterations = 100;
  o.tolerance = 1e-8;
  return o;
}

void datamunge_stats_NegativeBinomialRegressionResult_clear(datamunge_stats_NegativeBinomialRegressionResult* result) {
  if (!result) return;
  datamunge_free(result->coefficients);
  datamunge_free(result->covariance);
  datamunge_free(result->fitted);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_stats_negative_binomial_regression_predict(const double* coefficients, size_t n_coefficients,
                                                                      datamunge_cmat_f64 design, const double* offset,
                                                                      size_t offset_size, double* out) {
  int ok = !(design.cols != n_coefficients || (offset_size != 0 && offset_size != design.rows));
  for (size_t i = 0; i < design.rows && ok; ++i)
    for (size_t j = 0; j < design.cols && ok; ++j) ok = isfinite(AT(design, i, j));
  for (size_t i = 0; i < offset_size && ok; ++i) ok = isfinite(offset[i]);
  for (size_t j = 0; j < n_coefficients && ok; ++j) ok = isfinite(coefficients[j]);
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative_binomial_regression: invalid prediction design or offset");
  for (size_t i = 0; i < design.rows; ++i) {
    long double eta = offset_size == 0 ? 0 : offset[i];
    for (size_t j = 0; j < design.cols; ++j) eta = fmal((long double)AT(design, i, j), (long double)coefficients[j], eta);
    DATAMUNGE_TRY(output(expl(eta), &out[i]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_negative_binomial_regression(
    datamunge_cmat_f64 design, const size_t* counts, size_t n_counts,
    const datamunge_stats_NegativeBinomialRegressionOptions* options,
    datamunge_stats_NegativeBinomialRegressionResult* out) {
  const datamunge_stats_NegativeBinomialRegressionOptions opt =
      options ? *options : datamunge_stats_NegativeBinomialRegressionOptions_default();
  const size_t n = design.rows, p = design.cols;
  int valid = !(p == 0 || n < p || n_counts != n || (opt.offset_size != 0 && opt.offset_size != n) ||
                (opt.weights_size != 0 && opt.weights_size != n) || opt.max_iterations == 0 ||
                !(opt.tolerance > 0 && opt.tolerance < 1));
  for (size_t i = 0; i < n && valid; ++i)
    for (size_t j = 0; j < p && valid; ++j) valid = isfinite(AT(design, i, j));
  for (size_t i = 0; i < opt.offset_size && valid; ++i) valid = isfinite(opt.offset[i]);
  for (size_t i = 0; i < opt.weights_size && valid; ++i) valid = opt.weights[i] > 0 && isfinite(opt.weights[i]);
  if (valid) {
    int all_zero = 1;
    for (size_t i = 0; i < n_counts && all_zero; ++i) all_zero = counts[i] == 0;
    valid = !all_zero;
  }
  if (!valid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative_binomial_regression: invalid input, or all counts are zero");
  if (p == SIZE_MAX || p + 1 > SIZE_MAX / (p + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "negative_binomial_regression: covariance dimensions exceed capacity");

  datamunge_status st = DATAMUNGE_OK;
  const size_t q = p + 1;
  long double *x = NULL, *offsets = NULL, *weights = NULL, *scales = NULL, *log_response = NULL, *U = NULL, *s = NULL,
              *V = NULL, *start = NULL, *transform = NULL, *joint = NULL, *L = NULL, *ident = NULL, *inverse = NULL;
  Problem pr;
  memset(&pr, 0, sizeof pr);
  Fit poisson;
  memset(&poisson, 0, sizeof poisson);
  Profile fit;
  memset(&fit, 0, sizeof fit);
  datamunge_stats_NegativeBinomialRegressionResult result;
  memset(&result, 0, sizeof result);

  x = (long double*)datamunge_alloc(n * p * sizeof(long double));
  offsets = (long double*)datamunge_calloc(n, sizeof(long double));
  weights = (long double*)datamunge_alloc(n * sizeof(long double));
  scales = (long double*)datamunge_calloc(p, sizeof(long double));
  log_response = (long double*)datamunge_alloc(n * sizeof(long double));
  if (!x || !offsets || !weights || !scales || !log_response) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) scales[j] = ld_max(scales[j], fabsl((long double)AT(design, i, j)));
    if (scales[j] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative_binomial_regression: design has a zero column");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) x[i * p + j] = AT(design, i, j) / scales[j];
  }
  for (size_t i = 0; i < n; ++i) {
    if (opt.offset_size != 0) offsets[i] = opt.offset[i];
    weights[i] = opt.weights_size != 0 ? (long double)opt.weights[i] : 1;
    log_response[i] = logl(counts[i] + .5L) - offsets[i];
  }
  {
    const size_t k = p; /* n >= p */
    U = (long double*)datamunge_calloc(n * k, sizeof(long double));
    s = (long double*)datamunge_calloc(k, sizeof(long double));
    V = (long double*)datamunge_calloc(p * k, sizeof(long double));
    start = (long double*)datamunge_calloc(p, sizeof(long double));
    if (!U || !s || !V || !start) {
      st = no_memory();
      goto done;
    }
    datamunge_linalg_SVDInfo info = {0, 0, 0};
    if ((st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(x, n, p), 0.0L, 60, datamunge_mat_ld_of(U, n, k), s,
                                      datamunge_mat_ld_of(V, p, k), &info)) != DATAMUNGE_OK)
      goto done;
    if (datamunge_linalg_SVDDecomposition_rank_ld(s, k, n, p, -1.0L) != p || !info.converged) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative_binomial_regression: design is numerically rank deficient");
      goto done;
    }
    if ((st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(U, n, k), s, datamunge_cmat_ld_of(V, p, k),
                                                         -1.0L, datamunge_cvec_ld_of(log_response, n),
                                                         datamunge_vec_ld_of(start, p))) != DATAMUNGE_OK)
      goto done;
  }
  pr.x = x, pr.counts = counts, pr.offsets = offsets, pr.weights = weights, pr.n = n, pr.p = p;
  pr.linear = (long double*)datamunge_alloc(n * sizeof(long double));
  for (int sl = 0; sl < 2; ++sl) {
    pr.score[sl] = (long double*)datamunge_alloc(p * sizeof(long double));
    pr.info[sl] = (long double*)datamunge_alloc(p * p * sizeof(long double));
  }
  if (!pr.linear || !pr.score[0] || !pr.score[1] || !pr.info[0] || !pr.info[1]) {
    st = no_memory();
    goto done;
  }
  {
    int found = 0;
    if ((st = fit_coefficients(&pr, start, 0, &opt, &poisson, &found)) != DATAMUNGE_OK) goto done;
    if (!found) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "negative_binomial_regression: initial Poisson information is singular");
      goto done;
    }
  }
  if ((st = profile(&pr, &poisson, &opt, &fit)) != DATAMUNGE_OK) goto done;
  result.status = fit.status;
  result.p = p;
  result.n = n;
  if ((st = output(fit.alpha, &result.dispersion)) != DATAMUNGE_OK) goto done;
  if ((st = output(fit.fit.nf.value, &result.log_likelihood)) != DATAMUNGE_OK) goto done;
  result.coefficients = (double*)datamunge_alloc(p * sizeof(double));
  if (!result.coefficients) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j)
    if ((st = output(fit.fit.beta[j] / scales[j], &result.coefficients[j])) != DATAMUNGE_OK) goto done;
  if (result.status == DATAMUNGE_STATS_NEGATIVE_BINOMIAL_CONVERGED ||
      result.status == DATAMUNGE_STATS_NEGATIVE_BINOMIAL_POISSON_BOUNDARY) {
    transform = (long double*)datamunge_alloc(q * sizeof(long double));
    if (!transform) {
      st = no_memory();
      goto done;
    }
    for (size_t j = 0; j < p; ++j) transform[j] = 1 / scales[j];
    size_t d = p;
    const long double* factor = fit.fit.nf.factor;
    size_t factor_size = fit.fit.nf.factor_size;
    int ok = fit.fit.nf.factor_ok;
    if (fit.alpha > 0) {
      transform[p] = fit.alpha;
      d = q;
      joint = (long double*)datamunge_alloc(q * q * sizeof(long double));
      L = (long double*)datamunge_alloc(q * q * sizeof(long double));
      if (!joint || !L) {
        st = no_memory();
        goto done;
      }
      if ((st = joint_information(&pr, &fit, joint)) != DATAMUNGE_OK) goto done;
      if ((st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(joint, q, q), datamunge_mat_ld_of(L, q, q), &ok)) !=
          DATAMUNGE_OK)
        goto done;
      factor = L;
      factor_size = q;
    }
    if (ok) {
      ident = (long double*)datamunge_alloc(d * d * sizeof(long double));
      inverse = (long double*)datamunge_alloc(factor_size * d * sizeof(long double));
      result.covariance = (double*)datamunge_alloc(d * d * sizeof(double));
      if (!ident || !inverse || !result.covariance) {
        st = no_memory();
        goto done;
      }
      result.covariance_size = d;
      datamunge_linalg_dense_set_identity_ld(datamunge_mat_ld_of(ident, d, d));
      if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(
               datamunge_cmat_ld_of(factor, factor_size, factor_size), ok, datamunge_cmat_ld_of(ident, d, d),
               datamunge_mat_ld_of(inverse, factor_size, d))) != DATAMUNGE_OK)
        goto done;
      for (size_t j = 0; j < d; ++j)
        for (size_t k = 0; k <= j; ++k) {
          double v = 0;
          if ((st = output(transform[j] * inverse[j * d + k] * transform[k], &v)) != DATAMUNGE_OK) goto done;
          result.covariance[j * d + k] = result.covariance[k * d + j] = v;
        }
    } else {
      result.status = DATAMUNGE_STATS_NEGATIVE_BINOMIAL_NUMERICAL_FAILURE;
    }
  }
  result.fitted = (double*)datamunge_alloc(n * sizeof(double));
  if (!result.fitted) {
    st = no_memory();
    goto done;
  }
  if ((st = datamunge_stats_negative_binomial_regression_predict(result.coefficients, p, design, opt.offset,
                                                                 opt.offset_size, result.fitted)) != DATAMUNGE_OK)
    goto done;
  *out = result;
  memset(&result, 0, sizeof result);
done:
  datamunge_stats_NegativeBinomialRegressionResult_clear(&result);
  if (fit.fit.beta != poisson.beta) fit_clear(&fit.fit);
  fit_clear(&poisson);
  datamunge_free(pr.linear);
  for (int sl = 0; sl < 2; ++sl) {
    datamunge_free(pr.score[sl]);
    datamunge_free(pr.info[sl]);
  }
  datamunge_free(x);
  datamunge_free(offsets);
  datamunge_free(weights);
  datamunge_free(scales);
  datamunge_free(log_response);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(start);
  datamunge_free(transform);
  datamunge_free(joint);
  datamunge_free(L);
  datamunge_free(ident);
  datamunge_free(inverse);
  return st;
}
