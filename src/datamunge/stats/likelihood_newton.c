/** @file likelihood_newton.c
 *  @brief Safeguarded Newton / Fisher-scoring maximization in long double (private). */
#include "likelihood_newton.h"

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "maximize_likelihood: out of memory");
}

/* One evaluation: exposed score/information and its Cholesky factor. */
typedef struct {
  long double value;
  const long double* score;
  size_t score_size;
  datamunge_cmat_ld info;
  long double* L;
  size_t n;
  int ok;
} Eval;

static int all_finite(const long double* x, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) return 0;
  return 1;
}

/* cholesky(info) into e->L (zero-initialized, partial when !ok). */
static datamunge_status factorize(Eval* e) {
  datamunge_free(e->L);
  e->L = NULL;
  e->n = e->info.rows;
  e->ok = 0;
  if (e->info.cols != e->info.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cholesky: matrix must be square");
  e->L = (long double*)datamunge_calloc((e->n * e->n) != 0 ? e->n * e->n : 1, sizeof(long double));
  if (!e->L) return no_memory();
  return datamunge_linalg_cholesky_ld(e->info, datamunge_mat_ld_of(e->L, e->n, e->n), &e->ok);
}

/* factor.solve(score) into x (n values). */
static datamunge_status solve(const Eval* e, long double* x) {
  return datamunge_linalg_CholeskyDecomposition_solve_ld(datamunge_cmat_ld_of(e->L, e->n, e->n), e->ok,
                                                        datamunge_cvec_ld_of(e->score, e->score_size),
                                                        datamunge_vec_ld_of(x, e->n));
}

static long double dot(const long double* a, const long double* b, size_t n) {
  long double s = 0.0L;
  for (size_t i = 0; i < n; ++i) s = s + a[i] * b[i];
  return s;
}

void datamunge_stats_NewtonFit_clear(datamunge_stats_NewtonFit* fit) {
  if (!fit) return;
  datamunge_free(fit->factor);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_maximize_likelihood_newton(long double* beta, size_t d, size_t max_iterations,
                                                           double tolerance, int allow_separated,
                                                           const datamunge_stats_NewtonObjective* obj,
                                                           datamunge_stats_NewtonFit* out) {
  memset(out, 0, sizeof *out);
  Eval state, next;
  memset(&state, 0, sizeof state);
  memset(&next, 0, sizeof next);
  long double* step = NULL;
  long double* candidate = NULL;
  long double* next_step = NULL;
  datamunge_status st = obj->evaluate(obj->user, beta, d, 0, &state.value, &state.score, &state.score_size,
                                      &state.info);
  if (st != DATAMUNGE_OK) return st;
  if (!isfinite(state.value) || state.info.rows != d || state.info.cols != d || state.score_size != d)
    return DATAMUNGE_OK;
  const long double null_value = state.value;
  if ((st = factorize(&state)) != DATAMUNGE_OK) goto done;
  {
    long double largest = 0, smallest = (long double)INFINITY;
    for (size_t j = 0; j < d; ++j) {
      const long double l = state.L[j * d + j];
      largest = largest < l ? l : largest;
      smallest = l < smallest ? l : smallest;
    }
    if (!state.ok || smallest <= largest * sqrtl(64 * LDBL_EPSILON)) goto done;
  }
  candidate = (long double*)datamunge_alloc((d ? d : 1) * sizeof(long double));
  if (!candidate) {
    st = no_memory();
    goto done;
  }

  datamunge_stats_NewtonStatus status = DATAMUNGE_STATS_NEWTON_ITERATION_LIMIT;
  size_t iterations = 0;
  for (;;) {
    if (!state.ok) {
      status = DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE;
      break;
    }
    datamunge_free(step);
    step = (long double*)datamunge_alloc((state.n ? state.n : 1) * sizeof(long double));
    if (!step) {
      st = no_memory();
      goto done;
    }
    if ((st = solve(&state, step)) != DATAMUNGE_OK) goto done;
    const size_t k = state.n;
    if (!all_finite(step, k)) {
      status = DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE;
      break;
    }
    long double maximum = 0;
    int separates = 0;
    if ((st = obj->step_effect(obj->user, step, k, &maximum, &separates)) != DATAMUNGE_OK) goto done;
    if (!isfinite(maximum)) {
      status = DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE;
      break;
    }
    if (maximum <= tolerance) {
      status = DATAMUNGE_STATS_NEWTON_CONVERGED;
      break;
    }
    if (allow_separated && separates) {
      status = DATAMUNGE_STATS_NEWTON_SEPARATED;
      break;
    }
    if (iterations == max_iterations) break;
    if (k < d) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "maximize_likelihood: information has fewer rows than coefficients");
      goto done;
    }
    const long double predicted = dot(step, state.score, k);
    long double scale = maximum > 5 ? 5 / maximum : 1.0L;
    const long double magnitude = fabsl(state.value);
    const long double rounding = 64 * LDBL_EPSILON * (1.0L < magnitude ? magnitude : 1.0L);
    int accepted = 0;
    for (int trial = 0; trial < 64 && predicted > 0 && isfinite(predicted); ++trial, scale /= 2) {
      int same = 1;
      for (size_t j = 0; j < d; ++j) {
        candidate[j] = beta[j] + scale * step[j];
        if (candidate[j] != beta[j]) same = 0;
      }
      if (same) break;
      if (!all_finite(candidate, d)) continue;
      if ((st = obj->evaluate(obj->user, candidate, d, 1, &next.value, &next.score, &next.score_size, &next.info)) !=
          DATAMUNGE_OK)
        goto done;
      const long double required_gain = 1e-4L * scale * predicted;
      if (!(next.value - state.value >= required_gain - rounding)) continue;
      if ((st = factorize(&next)) != DATAMUNGE_OK) goto done;
      if (scale * predicted <= rounding && next.ok) {
        /* Near roundoff, compare the local information-weighted score norms to avoid accepting a
         * cycle of trial steps. */
        datamunge_free(next_step);
        next_step = (long double*)datamunge_alloc((next.n ? next.n : 1) * sizeof(long double));
        if (!next_step) {
          st = no_memory();
          goto done;
        }
        if ((st = solve(&next, next_step)) != DATAMUNGE_OK) goto done;
        const long double next_norm = dot(next_step, next.score, next.n);
        if (!(next_norm < predicted)) continue;
      }
      if ((st = obj->accept(obj->user)) != DATAMUNGE_OK) goto done;
      memcpy(beta, candidate, d * sizeof *beta);
      datamunge_free(state.L);
      state = next;
      next.L = NULL;
      ++iterations;
      accepted = 1;
      break;
    }
    if (!accepted) {
      status = DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE;
      break;
    }
  }
  out->found = 1;
  out->value = state.value;
  out->null_value = null_value;
  out->factor = state.L;
  out->factor_size = state.n;
  out->factor_ok = state.ok;
  out->iterations = iterations;
  out->status = status;
  state.L = NULL;
done:
  datamunge_free(state.L);
  datamunge_free(next.L);
  datamunge_free(step);
  datamunge_free(candidate);
  datamunge_free(next_step);
  return st;
}
