/** @file gee.c
 *  @brief Working-correlation whitening, marginal scoring, and cluster sandwich inference. */
#include <datamunge/stats/gee.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "GEE: out of memory"); }

static long double* lalloc(size_t count) {
  return (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
}

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "GEE: result exceeds finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/* Stable logistic probability p and its independently evaluated complement q. */
static void probability(long double eta, long double* p, long double* q) {
  const long double e = expl(-fabsl(eta));
  if (eta >= 0) {
    *p = 1 / (1 + e);
    *q = e / (1 + e);
  } else {
    *p = e / (1 + e);
    *q = 1 / (1 + e);
  }
}

static int valid_family(int family) {
  return family == DATAMUNGE_STATS_GEE_GAUSSIAN || family == DATAMUNGE_STATS_GEE_BINOMIAL ||
         family == DATAMUNGE_STATS_GEE_POISSON || family == DATAMUNGE_STATS_GEE_GAMMA;
}

static long double dot(const long double* a, const long double* b, size_t n) {
  long double s = 0.0L;
  for (size_t i = 0; i < n; ++i) s = s + a[i] * b[i];
  return s;
}

/* std::lerp for long double, per the P0811R3 reference algorithm. */
static long double lerp_l(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const long double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/* std::midpoint for long double, per the P0811R3 reference algorithm. */
static long double midpoint_l(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/* libstdc++-compatible std::clamp: min(max(v, lo), hi). */
static long double clamp_l(long double v, long double lo, long double hi) {
  const long double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

typedef struct {
  long double* x; /* n x p scaled design */
  const double* y;
  long double* offset;
  long double* trials;
  size_t* rows;   /* grouped row indices */
  size_t* starts; /* groups + 1 */
  size_t groups;
  size_t* visit; /* n, or NULL */
  int family, correlation;
  size_t largest, n, p;
} Problem;

typedef struct {
  long double* eta;
  long double* pearson;
  long double* slope;
  long double phi;
} State;

static datamunge_status state_alloc(State* s, size_t n) {
  s->eta = lalloc(n);
  s->pearson = lalloc(n);
  s->slope = lalloc(n);
  s->phi = 1;
  if (!s->eta || !s->pearson || !s->slope) return no_memory();
  return DATAMUNGE_OK;
}

static void state_free(State* s) {
  datamunge_free(s->eta);
  datamunge_free(s->pearson);
  datamunge_free(s->slope);
}

/* Standardized residuals and mean derivatives at beta; *ok = 0 when not usable. */
static datamunge_status evaluate(const Problem* problem, const long double* beta, State* state, int* ok) {
  const size_t n = problem->n;
  *ok = 0;
  DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(problem->x, n, problem->p),
                                                 datamunge_cvec_ld_of(beta, problem->p),
                                                 datamunge_vec_ld_of(state->eta, n)));
  state->phi = 1;
  for (size_t i = 0; i < n; ++i) state->pearson[i] = state->slope[i] = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double eta = state->eta[i] += problem->offset[i];
    if (!isfinite(eta)) return DATAMUNGE_OK;
    const long double y = problem->y[i];
    switch (problem->family) {
      case DATAMUNGE_STATS_GEE_GAUSSIAN:
        state->pearson[i] = y - eta;
        state->slope[i] = 1;
        break;
      case DATAMUNGE_STATS_GEE_BINOMIAL: {
        long double p, q;
        probability(eta, &p, &q);
        state->slope[i] = sqrtl(problem->trials[i] * p * q);
        state->pearson[i] = (y * q - (problem->trials[i] - y) * p) / state->slope[i];
        break;
      }
      case DATAMUNGE_STATS_GEE_POISSON: {
        const long double mu = expl(eta);
        state->slope[i] = sqrtl(mu);
        state->pearson[i] = (y - mu) / state->slope[i];
        break;
      }
      default: {
        const long double mu = expl(eta);
        if (!(mu > 0) || !isfinite(mu)) return DATAMUNGE_OK;
        state->pearson[i] = y / mu - 1;
        state->slope[i] = 1;
        break;
      }
    }
    if (!isfinite(state->pearson[i]) || !(state->slope[i] > 0) || !isfinite(state->slope[i])) return DATAMUNGE_OK;
  }
  if (problem->family == DATAMUNGE_STATS_GEE_GAUSSIAN || problem->family == DATAMUNGE_STATS_GEE_GAMMA) {
    state->phi = dot(state->pearson, state->pearson, n) / (n - problem->p);
    if (!isfinite(state->phi)) return DATAMUNGE_OK;
  }
  *ok = 1;
  return DATAMUNGE_OK;
}

static long double lag_power(long double rho, size_t gap) {
  const long double magnitude = powl(fabsl(rho), (long double)gap);
  return rho < 0 && gap % 2 != 0 ? -magnitude : magnitude;
}

typedef struct {
  size_t lag;
  long double sum, count;
} Moment;

typedef struct {
  Moment* items;
  size_t size;
  long double phi;
} Lags;

static long double moment_slope(const Lags* lags, long double parameter) {
  long double result = 0;
  for (size_t m = 0; m < lags->size; ++m) {
    const Moment* moment = &lags->items[m];
    result += moment->lag * lag_power(parameter, moment->lag - 1) *
              (moment->sum / lags->phi - moment->count * lag_power(parameter, moment->lag));
  }
  return result;
}

static void consider(const Lags* lags, long double parameter, long double* best, long double* rho) {
  long double result = 0;
  for (size_t m = 0; m < lags->size; ++m) {
    const Moment* moment = &lags->items[m];
    const long double target = lag_power(parameter, moment->lag);
    result += target * (2 * moment->sum / lags->phi - moment->count * target);
  }
  if (result > *best || (result == *best && fabsl(parameter) < fabsl(*rho))) {
    *best = result;
    *rho = parameter;
  }
}

static datamunge_status estimate_correlation(const Problem* problem, const State* state,
                                             const datamunge_stats_GEEOptions* options, long double* out) {
  if (options->has_fixed_correlation) {
    *out = options->fixed_correlation;
    return DATAMUNGE_OK;
  }
  *out = 0;
  if (problem->correlation == DATAMUNGE_STATS_GEE_INDEPENDENCE || problem->largest < 2 || state->phi == 0)
    return DATAMUNGE_OK;
  if (problem->correlation == DATAMUNGE_STATS_GEE_EXCHANGEABLE) {
    long double total = 0, pairs = 0;
    for (size_t g = 0; g < problem->groups; ++g) {
      long double prefix = 0;
      const size_t size = problem->starts[g + 1] - problem->starts[g];
      for (size_t r = problem->starts[g]; r < problem->starts[g + 1]; ++r) {
        const size_t i = problem->rows[r];
        total += prefix * state->pearson[i];
        prefix += state->pearson[i];
      }
      pairs += (long double)size * (size - 1) / 2;
    }
    *out = clamp_l(total / pairs / state->phi, -.99L / (problem->largest - 1), .99L);
    return DATAMUNGE_OK;
  }
  /* AR(1): per-lag moments in ascending lag order (sorted array; sums accumulate in pair order). */
  Lags lags = {NULL, 0, state->phi};
  size_t capacity = 0;
  for (size_t g = 0; g < problem->groups; ++g) {
    const size_t* group = problem->rows + problem->starts[g];
    const size_t size = problem->starts[g + 1] - problem->starts[g];
    for (size_t j = 1; j < size; ++j)
      for (size_t i = 0; i < j; ++i) {
        const size_t a = group[i], b = group[j];
        const size_t lag = problem->visit[b] - problem->visit[a];
        size_t lo = 0, hi = lags.size;
        while (lo < hi) {
          const size_t mid = lo + (hi - lo) / 2;
          if (lags.items[mid].lag < lag)
            lo = mid + 1;
          else
            hi = mid;
        }
        if (lo == lags.size || lags.items[lo].lag != lag) {
          if (lags.size == capacity) {
            const size_t cap = capacity ? 2 * capacity : 16;
            Moment* grown = (Moment*)datamunge_realloc(lags.items, cap * sizeof(Moment));
            if (!grown) {
              datamunge_free(lags.items);
              return no_memory();
            }
            lags.items = grown;
            capacity = cap;
          }
          memmove(lags.items + lo + 1, lags.items + lo, (lags.size - lo) * sizeof(Moment));
          lags.items[lo].lag = lag;
          lags.items[lo].sum = 0;
          lags.items[lo].count = 0;
          ++lags.size;
        }
        lags.items[lo].sum += state->pearson[a] * state->pearson[b];
        ++lags.items[lo].count;
      }
  }
  if (lags.size == 1 && lags.items[0].lag == 1) {
    *out = clamp_l(lags.items[0].sum / lags.items[0].count / state->phi, -.99L, .99L);
    datamunge_free(lags.items);
    return DATAMUNGE_OK;
  }
  int can_be_negative = 0;
  for (size_t m = 0; m < lags.size; ++m)
    if (lags.items[m].lag % 2 != 0) can_be_negative = 1;
  long double best = 0, rho = 0;
  enum { INTERVALS = 64 };
  long double previous = can_be_negative ? -.99L : 0;
  long double previous_slope = moment_slope(&lags, previous);
  consider(&lags, previous, &best, &rho);
  for (size_t i = 1; i <= INTERVALS; ++i) {
    const long double next = lerp_l(can_be_negative ? -.99L : 0, .99L, (long double)i / INTERVALS);
    const long double next_slope = moment_slope(&lags, next);
    consider(&lags, next, &best, &rho);
    if (previous_slope > 0 && next_slope < 0) {
      long double lo = previous, hi = next;
      for (int j = 0; j < 60; ++j) {
        const long double mid = midpoint_l(lo, hi);
        if (moment_slope(&lags, mid) > 0)
          lo = mid;
        else
          hi = mid;
      }
      consider(&lags, midpoint_l(lo, hi), &best, &rho);
    }
    previous = next;
    previous_slope = next_slope;
  }
  datamunge_free(lags.items);
  *out = rho;
  return DATAMUNGE_OK;
}

/* Whitens one cluster's augmented block (size x w) with its working correlation. */
static void whiten(long double* block, size_t w, const Problem* problem, const size_t* group, size_t size,
                   long double rho) {
  if (rho == 0 || size == 1) return;
  if (problem->correlation == DATAMUNGE_STATS_GEE_EXCHANGEABLE) {
    const long double within = 1 / sqrtl(1 - rho);
    const long double shared = 1 / sqrtl(1 + (size - 1) * rho);
    for (size_t j = 0; j < w; ++j) {
      long double average = 0;
      for (size_t i = 0; i < size; ++i) average += block[i * w + j] / size;
      for (size_t i = 0; i < size; ++i) block[i * w + j] = (block[i * w + j] - average) * within + average * shared;
    }
  } else if (problem->correlation == DATAMUNGE_STATS_GEE_AR1) {
    /* Work backwards so the preceding row is still untransformed. */
    for (size_t i = size; --i > 0;) {
      const size_t lag = problem->visit[group[i]] - problem->visit[group[i - 1]];
      const long double r = lag_power(rho, lag);
      const long double sd = sqrtl((1 - r) * (1 + r));
      for (size_t j = 0; j < w; ++j) block[i * w + j] = (block[i * w + j] - r * block[(i - 1) * w + j]) / sd;
    }
  }
}

typedef struct {
  long double* score; /* p */
  long double* bread; /* p x p (lower) */
  long double* meat;  /* p x p, or NULL */
} Equation;

static void equation_free(Equation* e) {
  datamunge_free(e->score);
  datamunge_free(e->bread);
  datamunge_free(e->meat);
  memset(e, 0, sizeof *e);
}

static datamunge_status equations(const Problem* problem, const State* state, long double rho, int robust,
                                  Equation* result) {
  const size_t p = problem->p;
  memset(result, 0, sizeof *result);
  const size_t capacity = (size_t)PTRDIFF_MAX / sizeof(long double);
  if (p && p > capacity / p)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GEE: working matrix exceeds storage capacity");
  const size_t w = p + 1;
  result->score = lalloc(p);
  result->bread = lalloc(p * p);
  result->meat = robust ? lalloc(p * p) : NULL;
  size_t largest = 1;
  for (size_t g = 0; g < problem->groups; ++g) {
    const size_t size = problem->starts[g + 1] - problem->starts[g];
    if (largest < size) largest = size;
  }
  long double* block = lalloc(largest * w);
  long double* score = lalloc(p);
  if (!result->score || !result->bread || (robust && !result->meat) || !block || !score) {
    datamunge_free(block);
    datamunge_free(score);
    equation_free(result);
    return no_memory();
  }
  for (size_t g = 0; g < problem->groups; ++g) {
    const size_t* group = problem->rows + problem->starts[g];
    const size_t size = problem->starts[g + 1] - problem->starts[g];
    for (size_t i = 0; i < size; ++i) {
      for (size_t j = 0; j < p; ++j) block[i * w + j] = state->slope[group[i]] * problem->x[group[i] * p + j];
      block[i * w + p] = state->pearson[group[i]];
    }
    whiten(block, w, problem, group, size, rho);
    memset(score, 0, p * sizeof *score);
    for (size_t i = 0; i < size; ++i)
      for (size_t j = 0; j < p; ++j) {
        score[j] += block[i * w + j] * block[i * w + p];
        for (size_t k = 0; k <= j; ++k) result->bread[j * p + k] += block[i * w + j] * block[i * w + k];
      }
    for (size_t j = 0; j < p; ++j) {
      result->score[j] += score[j];
      if (robust)
        for (size_t k = 0; k <= j; ++k) result->meat[j * p + k] += score[j] * score[k];
    }
  }
  if (robust)
    for (size_t j = 0; j < p; ++j)
      for (size_t k = 0; k < j; ++k) result->meat[k * p + j] = result->meat[j * p + k];
  datamunge_free(block);
  datamunge_free(score);
  return DATAMUNGE_OK;
}

/* Inverse of the working information after scaling its diagonal to one; *out NULL on failure. */
static datamunge_status inverse_bread(const long double* information, size_t p, long double** out) {
  *out = NULL;
  long double* correlation = lalloc(p * p);
  long double* diagonal = lalloc(p);
  long double* L = lalloc(p * p);
  long double* identity = lalloc(p * p);
  long double* result = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!correlation || !diagonal || !L || !identity) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    const long double d = information[j * p + j];
    if (!(d > 0) || !isfinite(d)) goto done;
    diagonal[j] = sqrtl(d);
    correlation[j * p + j] = 1;
    for (size_t k = 0; k < j; ++k) {
      correlation[j * p + k] = information[j * p + k] / diagonal[j] / diagonal[k];
      if (!isfinite(correlation[j * p + k])) goto done;
    }
  }
  int ok = 0;
  if ((st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(correlation, p, p), datamunge_mat_ld_of(L, p, p), &ok)) !=
      DATAMUNGE_OK)
    goto done;
  if (!ok) goto done;
  for (size_t j = 0; j < p; ++j)
    if (!(L[j * p + j] > 8 * sqrtl(LDBL_EPSILON))) goto done;
  for (size_t j = 0; j < p; ++j) identity[j * p + j] = 1;
  result = lalloc(p * p);
  if (!result) {
    st = no_memory();
    goto done;
  }
  if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(datamunge_cmat_ld_of(L, p, p), ok,
                                                                   datamunge_cmat_ld_of(identity, p, p),
                                                                   datamunge_mat_ld_of(result, p, p))) != DATAMUNGE_OK)
    goto done;
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k <= j; ++k)
      result[j * p + k] = result[k * p + j] = result[j * p + k] / diagonal[j] / diagonal[k];
  *out = result;
  result = NULL;
done:
  datamunge_free(correlation);
  datamunge_free(diagonal);
  datamunge_free(L);
  datamunge_free(identity);
  datamunge_free(result);
  return st;
}

datamunge_status datamunge_stats_gee_predict(int family, const double* coefficients, size_t p, datamunge_cmat_f64 design,
                                             const double* offset, size_t offset_count, double* out) {
  int ok = !(design.cols != p || (offset_count != 0 && offset_count != design.rows) || !valid_family(family));
  for (size_t i = 0; ok && i < design.rows; ++i)
    for (size_t j = 0; ok && j < design.cols; ++j)
      if (!isfinite(AT(design, i, j))) ok = 0;
  for (size_t j = 0; ok && j < p; ++j)
    if (!isfinite(coefficients[j])) ok = 0;
  for (size_t i = 0; ok && i < offset_count; ++i)
    if (!isfinite(offset[i])) ok = 0;
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GEE: invalid prediction shape or values");
  for (size_t i = 0; i < design.rows; ++i) {
    long double eta = offset_count == 0 ? 0 : offset[i];
    for (size_t j = 0; j < design.cols; ++j) {
      /* Materialize the long-double operands before the call for TinyCC. */
      const long double predictor = AT(design, i, j);
      const long double coefficient = coefficients[j];
      eta = fmal(predictor, coefficient, eta);
    }
    long double mean;
    if (family == DATAMUNGE_STATS_GEE_GAUSSIAN) {
      mean = eta;
    } else if (family == DATAMUNGE_STATS_GEE_BINOMIAL) {
      long double q;
      probability(eta, &mean, &q);
    } else {
      mean = expl(eta);
    }
    DATAMUNGE_TRY(output(mean, &out[i]));
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_GEEFit_clear(datamunge_stats_GEEFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->fitted);
  datamunge_free(fit->model_covariance);
  datamunge_free(fit->sandwich_covariance);
  memset(fit, 0, sizeof *fit);
}

typedef struct {
  size_t key, row;
} Keyed;

static int keyed_cmp(const void* pa, const void* pb) {
  const Keyed* a = (const Keyed*)pa;
  const Keyed* b = (const Keyed*)pb;
  if (a->key != b->key) return a->key < b->key ? -1 : 1;
  return a->row < b->row ? -1 : (b->row < a->row ? 1 : 0);
}

static int all_finite(const double* x, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) return 0;
  return 1;
}

datamunge_status datamunge_stats_fit_gee(datamunge_cmat_f64 design, const double* response, size_t response_size,
                                         const size_t* cluster, size_t cluster_size,
                                         const datamunge_stats_GEEOptions* options, datamunge_stats_GEEFit* out) {
  memset(out, 0, sizeof *out);
  const size_t n = design.rows, p = design.cols;
  const int binomial = options->family == DATAMUNGE_STATS_GEE_BINOMIAL;
  const int ar = options->correlation == DATAMUNGE_STATS_GEE_AR1;
  const int exchangeable = options->correlation == DATAMUNGE_STATS_GEE_EXCHANGEABLE;
  int valid = !(p == 0 || n <= p || response_size != n || cluster_size != n || !valid_family(options->family) ||
                (!ar && !exchangeable && options->correlation != DATAMUNGE_STATS_GEE_INDEPENDENCE) ||
                (options->visit_count != 0 && (!ar || options->visit_count != n)) ||
                (options->trials_count != 0 && (!binomial || options->trials_count != n)) ||
                (options->offset_count != 0 && options->offset_count != n) || options->max_iterations == 0 ||
                !(options->tolerance > 0 && options->tolerance < 1));
  for (size_t i = 0; valid && i < n; ++i)
    for (size_t j = 0; valid && j < p; ++j)
      if (!isfinite(AT(design, i, j))) valid = 0;
  if (valid && (!all_finite(response, response_size) || !all_finite(options->offset, options->offset_count))) valid = 0;
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GEE: invalid family, correlation, dimensions, or controls");
  const size_t capacity = (size_t)PTRDIFF_MAX / sizeof(long double);
  if (p > capacity / p || p >= capacity || n > capacity / (p + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GEE: working matrix exceeds storage capacity");

  Problem problem;
  memset(&problem, 0, sizeof problem);
  problem.n = n;
  problem.p = p;
  problem.y = response;
  problem.family = options->family;
  problem.correlation = options->correlation;
  State state, next;
  memset(&state, 0, sizeof state);
  memset(&next, 0, sizeof next);
  Equation current, trial_eq, final_eq;
  memset(&current, 0, sizeof current);
  memset(&trial_eq, 0, sizeof trial_eq);
  memset(&final_eq, 0, sizeof final_eq);
  Keyed* keyed = NULL;
  long double *rough = NULL, *scales = NULL, *U = NULL, *s = NULL, *V = NULL, *beta = NULL, *trial = NULL;
  long double *inverse = NULL, *direction = NULL, *effect = NULL, *metric = NULL, *covariance = NULL;
  long double *product = NULL, *robust = NULL;
  datamunge_status st = DATAMUNGE_OK;

  problem.x = lalloc(n * p);
  problem.offset = lalloc(n);
  problem.trials = lalloc(n);
  problem.rows = (size_t*)datamunge_alloc(n * sizeof(size_t));
  problem.starts = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  keyed = (Keyed*)datamunge_alloc(n * sizeof(Keyed));
  if (!problem.x || !problem.offset || !problem.trials || !problem.rows || !problem.starts || !keyed) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) problem.trials[i] = 1;
  for (size_t i = 0; i < n; ++i) {
    keyed[i].key = cluster[i];
    keyed[i].row = i;
  }
  qsort(keyed, n, sizeof *keyed, keyed_cmp);
  for (size_t i = 0; i < n; ++i) {
    if (i == 0 || keyed[i].key != keyed[i - 1].key) problem.starts[problem.groups++] = i;
    problem.rows[i] = keyed[i].row;
  }
  problem.starts[problem.groups] = n;
  if (problem.groups < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GEE: need two or more clusters");
    goto done;
  }
  if (ar) {
    problem.visit = (size_t*)datamunge_calloc(n, sizeof(size_t));
    if (!problem.visit) {
      st = no_memory();
      goto done;
    }
    if (options->visit_count) memcpy(problem.visit, options->visit, n * sizeof(size_t));
  }
  for (size_t g = 0; g < problem.groups; ++g) {
    size_t* group = problem.rows + problem.starts[g];
    const size_t size = problem.starts[g + 1] - problem.starts[g];
    problem.largest = problem.largest < size ? size : problem.largest;
    if (options->visit_count) {
      for (size_t j = 0; j < size; ++j) {
        keyed[j].key = options->visit[group[j]];
        keyed[j].row = group[j];
      }
      qsort(keyed, size, sizeof *keyed, keyed_cmp);
      for (size_t j = 0; j < size; ++j) group[j] = keyed[j].row;
      for (size_t j = 1; j < size; ++j)
        if (options->visit[group[j]] == options->visit[group[j - 1]]) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GEE: AR(1) visits must be distinct within each cluster");
          goto done;
        }
    } else if (ar) {
      for (size_t j = 0; j < size; ++j) problem.visit[group[j]] = j;
    }
  }
  if (options->has_fixed_correlation) {
    const long double rho = options->fixed_correlation;
    const long double lower = exchangeable && problem.largest > 1 ? -1.0L / (problem.largest - 1) : -1.0L;
    if (!(rho > lower && rho < 1) || (!ar && !exchangeable && rho != 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GEE: fixed correlation is outside the admissible interval");
      goto done;
    }
  }

  rough = lalloc(n);
  scales = lalloc(p);
  if (!rough || !scales) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    const double y = response[i];
    if (options->offset_count) problem.offset[i] = options->offset[i];
    const size_t trials = options->trials_count == 0 ? 1 : options->trials[i];
    if (binomial || options->family == DATAMUNGE_STATS_GEE_POISSON) {
      const long double observed = y;
      const long double total = (long double)trials;
      if (y < 0 || trunc(y) != y || (binomial && (trials == 0 || observed > total))) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GEE: counts outside their admissible domain");
        goto done;
      }
      problem.trials[i] = (long double)trials;
      const long double log_count = logl(observed + .5L);
      rough[i] = binomial ? log_count - logl(total - observed + .5L) : log_count;
    } else if (options->family == DATAMUNGE_STATS_GEE_GAMMA) {
      if (!(y > 0)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GEE: Gamma responses must be positive");
        goto done;
      }
      rough[i] = logl((long double)y);
    } else {
      rough[i] = y;
    }
    rough[i] -= problem.offset[i];
  }
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) {
      const long double a = fabsl((long double)AT(design, i, j));
      scales[j] = scales[j] < a ? a : scales[j];
    }
    if (scales[j] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GEE: zero fixed design column");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) problem.x[i * p + j] = AT(design, i, j) / scales[j];
  }
  U = lalloc(n * p);
  s = lalloc(p);
  V = lalloc(p * p);
  beta = lalloc(p);
  trial = lalloc(p);
  direction = lalloc(p);
  effect = lalloc(n);
  metric = lalloc(p);
  if (!U || !s || !V || !beta || !trial || !direction || !effect || !metric) {
    st = no_memory();
    goto done;
  }
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  if ((st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(problem.x, n, p), 0.0L, 60, datamunge_mat_ld_of(U, n, p), s,
                                    datamunge_mat_ld_of(V, p, p), &info)) != DATAMUNGE_OK)
    goto done;
  if (!info.converged || datamunge_linalg_SVDDecomposition_rank_ld(s, p, n, p, -1.0L) != p) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GEE: rank-deficient fixed design");
    goto done;
  }
  if ((st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(U, n, p), s, datamunge_cmat_ld_of(V, p, p),
                                                       -1.0L, datamunge_cvec_ld_of(rough, n),
                                                       datamunge_vec_ld_of(beta, p))) != DATAMUNGE_OK)
    goto done;
  if ((st = state_alloc(&state, n)) != DATAMUNGE_OK || (st = state_alloc(&next, n)) != DATAMUNGE_OK) goto done;
  int ok = 0;
  if ((st = evaluate(&problem, beta, &state, &ok)) != DATAMUNGE_OK) goto done;
  if (!ok) {
    for (size_t j = 0; j < p; ++j) beta[j] = 0;
    if ((st = evaluate(&problem, beta, &state, &ok)) != DATAMUNGE_OK) goto done;
  }
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GEE: no usable initial mean");
    goto done;
  }
  datamunge_stats_GEEStatus status = DATAMUNGE_STATS_GEE_ITERATION_LIMIT;
  size_t iterations = 0;
  long double rho = 0;
  for (;;) {
    if ((st = estimate_correlation(&problem, &state, options, &rho)) != DATAMUNGE_OK) goto done;
    equation_free(&current);
    if ((st = equations(&problem, &state, rho, 0, &current)) != DATAMUNGE_OK) goto done;
    datamunge_free(inverse);
    if ((st = inverse_bread(current.bread, p, &inverse)) != DATAMUNGE_OK) goto done;
    if (!inverse) {
      status = DATAMUNGE_STATS_GEE_NUMERICAL_FAILURE;
      break;
    }
    if ((st = datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(inverse, p, p), datamunge_cvec_ld_of(current.score, p),
                                               datamunge_vec_ld_of(direction, p))) != DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(problem.x, n, p), datamunge_cvec_ld_of(direction, p),
                                               datamunge_vec_ld_of(effect, n))) != DATAMUNGE_OK)
      goto done;
    long double change = 0;
    int effect_finite = 1;
    for (size_t i = 0; i < n; ++i) {
      const long double c = fabsl(effect[i]) / (1 + fabsl(state.eta[i] - problem.offset[i]));
      change = change < c ? c : change;
    }
    for (size_t i = 0; i < n; ++i)
      if (!isfinite(effect[i])) effect_finite = 0;
    if (change <= options->tolerance && effect_finite) {
      status = DATAMUNGE_STATS_GEE_CONVERGED;
      break;
    }
    if (iterations == options->max_iterations) break;
    const long double previous = dot(current.score, direction, p);
    int accepted = 0;
    for (long double step = 1; step >= ldexpl(1.L, -50); step /= 2) {
      int same = 1;
      for (size_t j = 0; j < p; ++j) {
        trial[j] = beta[j] + step * direction[j];
        if (trial[j] != beta[j]) same = 0;
      }
      if (same) break;
      if ((st = evaluate(&problem, trial, &next, &ok)) != DATAMUNGE_OK) goto done;
      if (!ok) continue;
      /* Hold the working correlation and metric fixed while testing whether this step brings the
       * estimating score toward zero. */
      equation_free(&trial_eq);
      if ((st = equations(&problem, &next, rho, 0, &trial_eq)) != DATAMUNGE_OK) goto done;
      if ((st = datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(inverse, p, p),
                                                 datamunge_cvec_ld_of(trial_eq.score, p),
                                                 datamunge_vec_ld_of(metric, p))) != DATAMUNGE_OK)
        goto done;
      if (dot(trial_eq.score, metric, p) < previous) {
        long double* t = beta;
        beta = trial;
        trial = t;
        const State tmp = state;
        state = next;
        next = tmp;
        ++iterations;
        accepted = 1;
        break;
      }
    }
    if (!accepted) {
      status = DATAMUNGE_STATS_GEE_NUMERICAL_FAILURE;
      break;
    }
  }

  out->family = options->family;
  out->p = p;
  out->n = n;
  out->status = status;
  out->iterations = iterations;
  out->coefficients = (double*)datamunge_calloc(p, sizeof(double));
  out->fitted = (double*)datamunge_calloc(n, sizeof(double));
  if (!out->coefficients || !out->fitted) {
    st = no_memory();
    goto done;
  }
  if ((st = output(rho, &out->correlation_parameter)) != DATAMUNGE_OK) goto done;
  if ((st = output(state.phi, &out->dispersion)) != DATAMUNGE_OK) goto done;
  for (size_t j = 0; j < p; ++j)
    if ((st = output(beta[j] / scales[j], &out->coefficients[j])) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_stats_gee_predict(options->family, out->coefficients, p, design, options->offset,
                                        options->offset_count, out->fitted)) != DATAMUNGE_OK)
    goto done;
  if ((st = equations(&problem, &state, rho, 1, &final_eq)) != DATAMUNGE_OK) goto done;
  if ((st = inverse_bread(final_eq.bread, p, &covariance)) != DATAMUNGE_OK) goto done;
  if (covariance) {
    product = lalloc(p * p);
    robust = lalloc(p * p);
    out->model_covariance = (double*)datamunge_calloc(p * p, sizeof(double));
    out->sandwich_covariance = (double*)datamunge_calloc(p * p, sizeof(double));
    if (!product || !robust || !out->model_covariance || !out->sandwich_covariance) {
      st = no_memory();
      goto done;
    }
    out->covariance_size = p;
    if ((st = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(covariance, p, p),
                                               datamunge_cmat_ld_of(final_eq.meat, p, p),
                                               datamunge_mat_ld_of(product, p, p))) != DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(product, p, p), datamunge_cmat_ld_of(covariance, p, p),
                                               datamunge_mat_ld_of(robust, p, p))) != DATAMUNGE_OK)
      goto done;
    for (size_t j = 0; j < p; ++j)
      for (size_t k = 0; k <= j; ++k) {
        double v = 0;
        if ((st = output(state.phi * covariance[j * p + k] / scales[j] / scales[k], &v)) != DATAMUNGE_OK) goto done;
        out->model_covariance[j * p + k] = out->model_covariance[k * p + j] = v;
        if ((st = output(.5L * (robust[j * p + k] + robust[k * p + j]) / scales[j] / scales[k], &v)) != DATAMUNGE_OK)
          goto done;
        out->sandwich_covariance[j * p + k] = out->sandwich_covariance[k * p + j] = v;
      }
  }
done:
  datamunge_free(problem.x);
  datamunge_free(problem.offset);
  datamunge_free(problem.trials);
  datamunge_free(problem.rows);
  datamunge_free(problem.starts);
  datamunge_free(problem.visit);
  datamunge_free(keyed);
  state_free(&state);
  state_free(&next);
  equation_free(&current);
  equation_free(&trial_eq);
  equation_free(&final_eq);
  datamunge_free(rough);
  datamunge_free(scales);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(beta);
  datamunge_free(trial);
  datamunge_free(inverse);
  datamunge_free(direction);
  datamunge_free(effect);
  datamunge_free(metric);
  datamunge_free(covariance);
  datamunge_free(product);
  datamunge_free(robust);
  if (st != DATAMUNGE_OK) datamunge_stats_GEEFit_clear(out);
  return st;
}
