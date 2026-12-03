/** @file gls.c
 *  @brief Whitening, least squares, and profiled structured covariance likelihoods. */
#include <datamunge/stats/gls.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define PI_L 3.141592653589793238462643383279502884L

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "GLS: out of memory"); }

static long double* lalloc(size_t count) {
  return (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
}

/* std::lerp for long double, per the P0811R3 reference algorithm. */
static long double lerp_l(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const long double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "GLS: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/* Design followed by response (n x (p + 1) row-major), with column scales. */
typedef struct {
  long double* values;
  long double* predictor_scale;
  long double response_scale;
  size_t n, p;
} ScaledProblem;

static void problem_free(ScaledProblem* s) {
  datamunge_free(s->values);
  datamunge_free(s->predictor_scale);
}

static datamunge_status scale_problem(datamunge_cmat_f64 design, const double* y, size_t y_size, ScaledProblem* out) {
  const size_t n = design.rows, p = design.cols;
  memset(out, 0, sizeof *out);
  int ok = !(p == 0 || n < p || y_size != n);
  for (size_t i = 0; ok && i < y_size; ++i)
    if (!isfinite(y[i])) ok = 0;
  for (size_t i = 0; ok && i < n; ++i)
    for (size_t j = 0; ok && j < p; ++j)
      if (!isfinite(AT(design, i, j))) ok = 0;
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLS: invalid design or response");
  out->n = n;
  out->p = p;
  out->values = lalloc(n * (p + 1));
  out->predictor_scale = lalloc(p);
  if (!out->values || !out->predictor_scale) {
    problem_free(out);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) {
    const long double ay = fabsl((long double)y[i]);
    out->response_scale = out->response_scale < ay ? ay : out->response_scale;
    for (size_t j = 0; j < p; ++j) {
      const long double a = fabsl((long double)AT(design, i, j));
      out->predictor_scale[j] = out->predictor_scale[j] < a ? a : out->predictor_scale[j];
    }
  }
  for (size_t j = 0; j < p; ++j)
    if (out->predictor_scale[j] == 0.0L) {
      problem_free(out);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLS: design is rank deficient");
    }
  if (out->response_scale == 0) out->response_scale = 1;
  for (size_t i = 0; i < n; ++i) {
    out->values[i * (p + 1) + p] = y[i] / out->response_scale;
    for (size_t j = 0; j < p; ++j) out->values[i * (p + 1) + j] = AT(design, i, j) / out->predictor_scale[j];
  }
  return DATAMUNGE_OK;
}

/* Whitened least-squares solution in scaled coefficient units. */
typedef struct {
  long double* coefficients;        /* p */
  long double* inverse_information; /* p x p, or NULL */
  long double ss;
} WhitenedFit;

static void whitened_free(WhitenedFit* f) {
  datamunge_free(f->coefficients);
  datamunge_free(f->inverse_information);
  memset(f, 0, sizeof *f);
}

/* augmented: n x (p + 1) row-major. */
static datamunge_status solve_whitened(const long double* augmented, size_t n, size_t p, int covariance,
                                       int original_design, WhitenedFit* out) {
  const size_t w = p + 1;
  memset(out, 0, sizeof *out);
  long double* design = lalloc(n * p);
  long double* weights = lalloc(p);
  long double* response = lalloc(n);
  long double* U = lalloc(n * p);
  long double* s = lalloc(p);
  long double* V = lalloc(p * p);
  long double* coefficients = lalloc(p);
  datamunge_status st = DATAMUNGE_OK;
  if (!design || !weights || !response || !U || !s || !V || !coefficients) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) {
      const long double a = fabsl(augmented[i * w + j]);
      weights[j] = weights[j] < a ? a : weights[j];
    }
    if (!(weights[j] > 0) || !isfinite(weights[j])) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLS: invalid whitened design column");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) design[i * p + j] = augmented[i * w + j] / weights[j];
  }
  for (size_t i = 0; i < n; ++i) response[i] = augmented[i * w + p];
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  if ((st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(design, n, p), 0.0L, 60, datamunge_mat_ld_of(U, n, p), s,
                                    datamunge_mat_ld_of(V, p, p), &info)) != DATAMUNGE_OK)
    goto done;
  const long double cutoff = (long double)(n < p ? p : n) * DBL_EPSILON;
  if (datamunge_linalg_SVDDecomposition_rank_ld(s, p, n, p, cutoff) != p) {
    st = original_design ? datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLS: design is rank deficient")
                         : datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLS: whitened design lost numerical rank");
    goto done;
  }
  if (!info.converged) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLS: whitened design SVD reached its sweep limit");
    goto done;
  }
  if ((st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(U, n, p), s, datamunge_cmat_ld_of(V, p, p),
                                                       cutoff, datamunge_cvec_ld_of(response, n),
                                                       datamunge_vec_ld_of(coefficients, p))) != DATAMUNGE_OK)
    goto done;
  long double ss = 0;
  for (size_t i = 0; i < n; ++i) {
    long double residual = response[i];
    for (size_t j = 0; j < p; ++j) residual = fmal(-design[i * p + j], coefficients[j], residual);
    ss += residual * residual;
  }
  for (size_t j = 0; j < p; ++j) coefficients[j] /= weights[j];
  if (covariance) {
    long double* inverse = lalloc(p * p);
    if (!inverse) {
      st = no_memory();
      goto done;
    }
    for (size_t i = 0; i < p; ++i)
      for (size_t j = 0; j <= i; ++j) {
        for (size_t k = 0; k < p; ++k) inverse[i * p + j] += (V[i * p + k] / s[k]) * (V[j * p + k] / s[k]);
        inverse[i * p + j] = inverse[j * p + i] = inverse[i * p + j] / weights[i] / weights[j];
      }
    out->inverse_information = inverse;
  }
  out->coefficients = coefficients;
  coefficients = NULL;
  out->ss = ss;
done:
  datamunge_free(design);
  datamunge_free(weights);
  datamunge_free(response);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(coefficients);
  return st;
}

void datamunge_stats_GeneralizedLeastSquaresResult_clear(datamunge_stats_GeneralizedLeastSquaresResult* r) {
  if (!r) return;
  datamunge_free(r->coefficients);
  datamunge_free(r->covariance);
  datamunge_free(r->fitted);
  datamunge_free(r->residuals);
  memset(r, 0, sizeof *r);
}

static datamunge_status finish_fit(const ScaledProblem* problem, const WhitenedFit* fit, long double variance,
                                   long double log_likelihood, datamunge_stats_GeneralizedLeastSquaresResult* r) {
  const size_t n = problem->n, p = problem->p, w = p + 1;
  memset(r, 0, sizeof *r);
  r->p = p;
  r->n = n;
  r->coefficients = (double*)datamunge_calloc(p, sizeof(double));
  r->covariance = (double*)datamunge_calloc(p * p, sizeof(double));
  r->fitted = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
  r->residuals = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!r->coefficients || !r->covariance || !r->fitted || !r->residuals) {
    st = no_memory();
    goto done;
  }
  if ((st = output(log_likelihood, &r->log_likelihood)) != DATAMUNGE_OK) goto done;
  for (size_t j = 0; j < p; ++j) {
    if ((st = output(fit->coefficients[j] * problem->response_scale / problem->predictor_scale[j],
                     &r->coefficients[j])) != DATAMUNGE_OK)
      goto done;
    for (size_t k = 0; k <= j; ++k) {
      double v = 0;
      if ((st = output(fit->inverse_information[j * p + k] * variance / problem->predictor_scale[j] /
                           problem->predictor_scale[k],
                       &v)) != DATAMUNGE_OK)
        goto done;
      r->covariance[k * p + j] = r->covariance[j * p + k] = v;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    long double fitted = 0;
    for (size_t j = 0; j < p; ++j) fitted += problem->values[i * w + j] * fit->coefficients[j];
    if ((st = output(fitted * problem->response_scale, &r->fitted[i])) != DATAMUNGE_OK) goto done;
    if ((st = output((problem->values[i * w + p] - fitted) * problem->response_scale, &r->residuals[i])) != DATAMUNGE_OK)
      goto done;
  }
done:
  if (st != DATAMUNGE_OK) datamunge_stats_GeneralizedLeastSquaresResult_clear(r);
  return st;
}

/* Independent blocks: rows grouped by ascending label, in row order inside each block. */
typedef struct {
  size_t* rows;   /* n row indices, block by block */
  size_t* starts; /* blocks + 1 offsets */
  size_t blocks;
} Blocks;

typedef struct {
  int64_t label;
  size_t row;
} Labeled;

static int labeled_cmp(const void* pa, const void* pb) {
  const Labeled* a = (const Labeled*)pa;
  const Labeled* b = (const Labeled*)pb;
  if (a->label != b->label) return a->label < b->label ? -1 : 1;
  return a->row < b->row ? -1 : (b->row < a->row ? 1 : 0);
}

static datamunge_status group_rows(size_t n, const int64_t* ids, size_t id_count, Blocks* out) {
  memset(out, 0, sizeof *out);
  if (id_count != 0 && id_count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLS: group labels must match the response");
  Labeled* items = (Labeled*)datamunge_alloc((n ? n : 1) * sizeof(Labeled));
  out->rows = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  out->starts = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!items || !out->rows || !out->starts) {
    datamunge_free(items);
    datamunge_free(out->rows);
    datamunge_free(out->starts);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) {
    items[i].label = id_count == 0 ? 0 : ids[i];
    items[i].row = i;
  }
  qsort(items, n, sizeof *items, labeled_cmp);
  for (size_t i = 0; i < n; ++i) {
    if (i == 0 || items[i].label != items[i - 1].label) out->starts[out->blocks++] = i;
    out->rows[i] = items[i].row;
  }
  out->starts[out->blocks] = n;
  datamunge_free(items);
  return DATAMUNGE_OK;
}

/* Applies the structured inverse square root of the correlation to value (n x w) into whitened. */
static long double whiten_blocks(const long double* value, long double* whitened, size_t w, const Blocks* blocks,
                                 int structure, long double rho) {
  long double logdet = 0;
  for (size_t b = 0; b < blocks->blocks; ++b) {
    const size_t* block = blocks->rows + blocks->starts[b];
    const size_t size = blocks->starts[b + 1] - blocks->starts[b];
    if (size == 1) continue;
    const long double count = (long double)(size - 1);
    if (structure == DATAMUNGE_STATS_GLS_CORRELATION_AR1) {
      const long double innovation_variance = (1 - rho) * (1 + rho);
      const long double innovation_scale = sqrtl(innovation_variance);
      logdet += count * logl(innovation_variance);
      for (size_t i = 1; i < size; ++i)
        for (size_t j = 0; j < w; ++j)
          whitened[block[i] * w + j] = fmal(-rho, value[block[i - 1] * w + j], value[block[i] * w + j]) / innovation_scale;
    } else {
      const long double mean_variance = fmal(count, rho, 1.0L);
      logdet += count * log1pl(-rho) + logl(mean_variance);
      const long double mean_scale = sqrtl(mean_variance);
      const long double contrast_scale = sqrtl(1 - rho);
      for (size_t j = 0; j < w; ++j) {
        long double mean = 0;
        for (size_t i = 0; i < size; ++i) mean += value[block[i] * w + j];
        mean /= (long double)size;
        for (size_t i = 0; i < size; ++i)
          whitened[block[i] * w + j] = (value[block[i] * w + j] - mean) / contrast_scale + mean / mean_scale;
      }
    }
  }
  return logdet;
}

static long double profile_likelihood(size_t n, long double ss, long double scale, long double logdet) {
  return -0.5L * (n * (logl(2 * PI_L) + 1 + logl(ss / n) + 2 * logl(scale)) + logdet);
}

datamunge_status datamunge_stats_generalized_least_squares(datamunge_cmat_f64 design, const double* response,
                                                           size_t response_size, datamunge_cmat_f64 residual_covariance,
                                                           datamunge_stats_GeneralizedLeastSquaresResult* out) {
  memset(out, 0, sizeof *out);
  ScaledProblem problem;
  DATAMUNGE_TRY(scale_problem(design, response, response_size, &problem));
  const size_t n = design.rows, p = design.cols, w = p + 1;
  long double *covariance = NULL, *L = NULL, *whitened = NULL;
  WhitenedFit fit;
  memset(&fit, 0, sizeof fit);
  datamunge_status st = DATAMUNGE_OK;
  if (residual_covariance.rows != n || residual_covariance.cols != n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLS: residual covariance must match the observation count");
    goto done;
  }
  covariance = lalloc(n * n);
  L = lalloc(n * n);
  whitened = lalloc(n * w);
  if (!covariance || !L || !whitened) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const double value = AT(residual_covariance, i, j);
      if (!isfinite(value) || value != AT(residual_covariance, j, i)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLS: covariance must be finite and symmetric");
        goto done;
      }
      covariance[i * n + j] = value;
    }
  int ok = 0;
  if ((st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(covariance, n, n), datamunge_mat_ld_of(L, n, n), &ok)) !=
      DATAMUNGE_OK)
    goto done;
  for (size_t i = 0; ok && i < n * n; ++i)
    if (!isfinite(L[i])) ok = 0;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLS: residual covariance must be positive definite");
    goto done;
  }
  memcpy(whitened, problem.values, n * w * sizeof *whitened);
  long double logdet = 0;
  for (size_t i = 0; i < n; ++i) {
    logdet += 2 * logl(L[i * n + i]);
    for (size_t j = 0; j < w; ++j) {
      for (size_t k = 0; k < i; ++k) whitened[i * w + j] -= L[i * n + k] * whitened[k * w + j];
      whitened[i * w + j] /= L[i * n + i];
    }
  }
  if ((st = solve_whitened(whitened, n, p, 1, 1, &fit)) != DATAMUNGE_OK) goto done;
  const long double loglik =
      -0.5L * (n * logl(2 * PI_L) + logdet + fit.ss * problem.response_scale * problem.response_scale);
  st = finish_fit(&problem, &fit, 1, loglik, out);
done:
  problem_free(&problem);
  whitened_free(&fit);
  datamunge_free(covariance);
  datamunge_free(L);
  datamunge_free(whitened);
  return st;
}

typedef struct {
  const ScaledProblem* problem;
  long double* whitened;
  const Blocks* blocks;
  int structure;
  long double best, best_ll;
} Search;

static datamunge_status evaluate(Search* s, long double rho, long double* value) {
  const size_t n = s->problem->n, p = s->problem->p;
  const long double logdet = whiten_blocks(s->problem->values, s->whitened, p + 1, s->blocks, s->structure, rho);
  WhitenedFit fit;
  DATAMUNGE_TRY(solve_whitened(s->whitened, n, p, 0, 0, &fit));
  *value = profile_likelihood(n, fit.ss, s->problem->response_scale, logdet);
  whitened_free(&fit);
  if (*value > s->best_ll) {
    s->best_ll = *value;
    s->best = rho;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_structured_gls(datamunge_cmat_f64 design, const double* response, size_t response_size,
                                                int structure, const datamunge_stats_StructuredGlsOptions* options,
                                                datamunge_stats_StructuredGlsResult* out) {
  memset(out, 0, sizeof *out);
  const size_t n = design.rows;
  if (n <= design.cols ||
      (structure != DATAMUNGE_STATS_GLS_CORRELATION_AR1 && structure != DATAMUNGE_STATS_GLS_CORRELATION_COMPOUND_SYMMETRY) ||
      !isfinite(options->tolerance) || options->tolerance <= 0 || options->max_iterations == 0 ||
      !(options->boundary_margin > 0 && options->boundary_margin < 0.5))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLS: invalid structured covariance inputs or search controls");
  ScaledProblem problem;
  DATAMUNGE_TRY(scale_problem(design, response, response_size, &problem));
  const size_t p = problem.p, w = p + 1;
  Blocks blocks;
  memset(&blocks, 0, sizeof blocks);
  WhitenedFit iid, fit;
  memset(&iid, 0, sizeof iid);
  memset(&fit, 0, sizeof fit);
  long double* whitened = NULL;
  datamunge_status st = group_rows(n, options->groups, options->group_count, &blocks);
  if (st != DATAMUNGE_OK) goto done;
  size_t largest = 0;
  for (size_t b = 0; b < blocks.blocks; ++b) {
    const size_t size = blocks.starts[b + 1] - blocks.starts[b];
    if (largest < size) largest = size;
  }
  if (largest < 2) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "GLS: correlation requires repeated observations within a block");
    goto done;
  }
  if ((st = solve_whitened(problem.values, n, p, 0, 1, &iid)) != DATAMUNGE_OK) goto done;
  const long double precision = 16 * DBL_EPSILON;
  if (!(iid.ss > n * precision * precision)) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "GLS: exact fit has no positive variance estimate");
    goto done;
  }
  const long double lower = structure == DATAMUNGE_STATS_GLS_CORRELATION_AR1 ? -1 : -1.0L / (largest - 1);
  const long double margin = (1 - lower) * options->boundary_margin;
  const long double lo_a = lower + margin, lo_b = (long double)nextafter((double)lower, 1.0);
  const long double lo = lo_a < lo_b ? lo_b : lo_a;
  const long double hi_a = 1 - margin, hi_b = (long double)nextafter(1.0, 0.0);
  const long double hi = hi_b < hi_a ? hi_b : hi_a;
  whitened = lalloc(n * w);
  if (!whitened) {
    st = no_memory();
    goto done;
  }
  memcpy(whitened, problem.values, n * w * sizeof *whitened);
  Search search = {&problem, whitened, &blocks, structure, 0, -(long double)INFINITY};
  enum { INTERVALS = 64 };
  long double grid[INTERVALS + 1], values[INTERVALS + 1];
  for (size_t i = 0; i <= INTERVALS; ++i) {
    const long double angle = PI_L * i / INTERVALS;
    grid[i] = lerp_l(lo, hi, (1 - cosl(angle)) / 2);
    if ((st = evaluate(&search, grid[i], &values[i])) != DATAMUNGE_OK) goto done;
  }
  int converged = 1;
  const long double golden = (sqrtl(5.0L) - 1) / 2;
  for (size_t i = 0; i <= INTERVALS; ++i) {
    if ((i > 0 && values[i] < values[i - 1]) || (i < INTERVALS && values[i] < values[i + 1])) continue;
    long double a = grid[i == 0 ? 0 : i - 1];
    long double b = grid[i + 1 < INTERVALS ? i + 1 : INTERVALS];
    long double x = lerp_l(a, b, 1 - golden);
    long double y = lerp_l(a, b, golden);
    long double fx, fy;
    if ((st = evaluate(&search, x, &fx)) != DATAMUNGE_OK) goto done;
    if ((st = evaluate(&search, y, &fy)) != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < options->max_iterations && b - a > options->tolerance; ++j) {
      if (fx < fy) {
        a = x;
        x = y;
        fx = fy;
        y = lerp_l(a, b, golden);
        if ((st = evaluate(&search, y, &fy)) != DATAMUNGE_OK) goto done;
      } else {
        b = y;
        y = x;
        fy = fx;
        x = lerp_l(a, b, 1 - golden);
        if ((st = evaluate(&search, x, &fx)) != DATAMUNGE_OK) goto done;
      }
    }
    converged &= b - a <= options->tolerance;
  }
  const long double best = search.best;
  const long double logdet = whiten_blocks(problem.values, whitened, w, &blocks, structure, best);
  if ((st = solve_whitened(whitened, n, p, 1, 0, &fit)) != DATAMUNGE_OK) goto done;
  const long double variance = fit.ss / n * problem.response_scale * problem.response_scale;
  double reported_variance = 0;
  if ((st = output(variance, &reported_variance)) != DATAMUNGE_OK) goto done;
  if (!(reported_variance > 0)) {
    st = datamunge_error(DATAMUNGE_OVERFLOW, "GLS: positive residual variance falls below double range");
    goto done;
  }
  const long double d_lo = best - lo, d_hi = hi - best;
  const int boundary = (d_hi < d_lo ? d_hi : d_lo) <= options->tolerance;
  if ((st = finish_fit(&problem, &fit, variance, profile_likelihood(n, fit.ss, problem.response_scale, logdet),
                       &out->fit)) != DATAMUNGE_OK)
    goto done;
  if ((st = output(best, &out->correlation)) != DATAMUNGE_OK) {
    datamunge_stats_GeneralizedLeastSquaresResult_clear(&out->fit);
    goto done;
  }
  out->residual_variance = reported_variance;
  out->converged = converged;
  out->at_boundary = boundary;
done:
  problem_free(&problem);
  datamunge_free(blocks.rows);
  datamunge_free(blocks.starts);
  whitened_free(&iid);
  whitened_free(&fit);
  datamunge_free(whitened);
  return st;
}
