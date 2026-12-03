/** @file graphical_lasso.c
 *  @brief Sparse precision via exact component screening and ADMM behind datamunge/stats/graphical_lasso.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/graphical_lasso.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "empirical_covariance.h"

typedef long double LD;

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "graphical lasso: out of memory");
}

#define TRYG(expr)                     \
  if ((st = (expr)) != DATAMUNGE_OK) \
  goto done

datamunge_stats_GraphicalLassoOptions datamunge_stats_graphical_lasso_defaults(void) {
  datamunge_stats_GraphicalLassoOptions o = {2000, 1e-8};
  return o;
}

void datamunge_stats_GraphicalLassoResult_free(datamunge_stats_GraphicalLassoResult* r) {
  if (!r) return;
  datamunge_free(r->precision);
  datamunge_free(r->covariance);
  datamunge_free(r->edges);
  memset(r, 0, sizeof *r);
}

/** @brief std::max for long double. */
static LD maxl(LD a, LD b) { return a < b ? b : a; }

/** @brief std::midpoint for long double (P0811R3 reference algorithm). */
static LD midpointl(LD a, LD b) {
  const LD lo = LDBL_MIN * 2, hi = LDBL_MAX / 2, abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

static datamunge_status validate(double penalty, const datamunge_stats_GraphicalLassoOptions* o) {
  if (!(penalty >= 0 && isfinite(penalty)) || o->max_iterations == 0 || !(o->tolerance > 0 && o->tolerance < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "graphical lasso: invalid penalty or solver controls");
  return DATAMUNGE_OK;
}

/** @brief Checked conversion to the reporting precision. */
static datamunge_status output(LD value, int require_nonzero, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "graphical lasso: fitted result exceeds the finite reporting range");
  const double result = (double)value;
  if (require_nonzero && value != 0 && result == 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "graphical lasso: a fitted entry underflows double precision");
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Identity into an m x m buffer. */
static void identity(LD* a, size_t m) {
  memset(a, 0, m * m * sizeof(LD));
  for (size_t i = 0; i < m; ++i) a[i * m + i] = 1;
}

static datamunge_status cholesky(const LD* a, size_t m, LD* L, int* ok) {
  memset(L, 0, m * m * sizeof(LD));
  datamunge_cmat_ld av = {a, m, m, (ptrdiff_t)m, 1};
  datamunge_mat_ld lv = {L, m, m, (ptrdiff_t)m, 1};
  return datamunge_linalg_cholesky_ld(av, lv, ok);
}

/** @brief X = (L L')^-1 using @p eye (identity scratch). */
static datamunge_status chol_inverse(const LD* L, size_t m, LD* eye, LD* X) {
  identity(eye, m);
  datamunge_cmat_ld lv = {L, m, m, (ptrdiff_t)m, 1};
  datamunge_cmat_ld bv = {eye, m, m, (ptrdiff_t)m, 1};
  datamunge_mat_ld xv = {X, m, m, (ptrdiff_t)m, 1};
  return datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(lv, 1, bv, xv);
}

/** @brief One block's fit (buffers m x m, owned by the block workspace). */
typedef struct BlockFit {
  LD* precision;
  LD* covariance;
  LD kkt;
  LD objective;
  size_t iterations;
} BlockFit;

/** @brief Fills fit->covariance and diagnostics for fit->precision with Cholesky factor @p L. */
static datamunge_status evaluate(BlockFit* fit, const LD* L, LD* eye, const LD* sample, const LD* penalty, size_t m,
                                 size_t iterations) {
  DATAMUNGE_TRY(chol_inverse(L, m, eye, fit->covariance));
  fit->kkt = 0;
  fit->objective = 0;
  fit->iterations = iterations;
  LD* cov = fit->covariance;
  const LD* prec = fit->precision;
  for (size_t j = 0; j < m; ++j) {
    fit->kkt = maxl(fit->kkt, fabsl(cov[j * m + j] - sample[j * m + j]));
    fit->objective += sample[j * m + j] * prec[j * m + j] - 2 * logl(L[j * m + j]);
    for (size_t k = 0; k < j; ++k) {
      const LD c = midpointl(cov[j * m + k], cov[k * m + j]);
      cov[j * m + k] = cov[k * m + j] = c;
      const LD residual = c - sample[j * m + k];
      const LD entry = prec[j * m + k];
      const LD violation = entry == 0 ? maxl(0.0L, fabsl(residual) - penalty[j * m + k])
                                      : fabsl(residual - copysignl(penalty[j * m + k], entry));
      fit->kkt = maxl(fit->kkt, violation);
      fit->objective += 2 * (sample[j * m + k] * entry + penalty[j * m + k] * fabsl(entry));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Block workspace. */
typedef struct Block {
  size_t m;
  LD *sample, *penalty, *z, *dual, *x, *shifted, *vals, *vecs, *L, *eye, *trial_prec, *trial_cov;
} Block;

static datamunge_status block_alloc(Block* b, size_t m) {
  memset(b, 0, sizeof *b);
  b->m = m;
  const size_t mm = m * m * sizeof(LD);
  LD** mats[] = {&b->sample, &b->penalty, &b->z, &b->dual, &b->x, &b->shifted,
                 &b->vecs,   &b->L,       &b->eye, &b->trial_prec, &b->trial_cov};
  for (size_t i = 0; i < sizeof mats / sizeof mats[0]; ++i)
    if (!(*mats[i] = (LD*)datamunge_calloc(1, mm))) return no_memory();
  if (!(b->vals = (LD*)datamunge_alloc(m * sizeof(LD)))) return no_memory();
  return DATAMUNGE_OK;
}

static void block_free(Block* b) {
  LD* mats[] = {b->sample, b->penalty, b->z,   b->dual,       b->x,         b->shifted,
                b->vecs,   b->L,       b->eye, b->trial_prec, b->trial_cov, b->vals};
  for (size_t i = 0; i < sizeof mats / sizeof mats[0]; ++i) datamunge_free(mats[i]);
}

/** @brief b->x = positive-definite log-det proximal step of rho (z - dual) - sample. */
static datamunge_status update_precision(Block* b, LD rho) {
  const size_t m = b->m;
  for (size_t i = 0; i < m * m; ++i) b->shifted[i] = rho * (b->z[i] - b->dual[i]) - b->sample[i];
  datamunge_cmat_ld av = {b->shifted, m, m, (ptrdiff_t)m, 1};
  datamunge_mat_ld vv = {b->vecs, m, m, (ptrdiff_t)m, 1};
  DATAMUNGE_TRY(datamunge_linalg_symmetric_eigen_ld(av, b->vals, vv));
  memset(b->x, 0, m * m * sizeof(LD));
  for (size_t r = 0; r < m; ++r) {
    const LD value = b->vals[r];
    const LD root = hypotl(value, 2 * sqrtl(rho));
    const LD eigenvalue = value >= 0 ? (root + value) / (2 * rho) : 2 / (root - value);
    for (size_t j = 0; j < m; ++j)
      for (size_t k = 0; k <= j; ++k) b->x[j * m + k] += eigenvalue * b->vecs[j * m + r] * b->vecs[k * m + r];
  }
  for (size_t j = 0; j < m; ++j)
    for (size_t k = 0; k < j; ++k) b->x[k * m + j] = b->x[j * m + k];
  return DATAMUNGE_OK;
}

/** @brief Solves one component; the result lives in b->trial_prec / b->trial_cov. */
static datamunge_status solve_block(Block* b, int unpenalized, const datamunge_stats_GraphicalLassoOptions* o,
                                    BlockFit* fit) {
  const size_t m = b->m;
  fit->precision = b->trial_prec;
  fit->covariance = b->trial_cov;
  if (m == 1) {
    fit->precision[0] = 1;
    fit->covariance[0] = 1;
    fit->kkt = 0;
    fit->objective = 1;
    fit->iterations = 0;
    return DATAMUNGE_OK;
  }
  int ok = 0;
  if (unpenalized) {
    DATAMUNGE_TRY(cholesky(b->sample, m, b->L, &ok));
    if (!ok)
      return datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                             "graphical lasso: zero penalty requires a positive-definite covariance");
    DATAMUNGE_TRY(chol_inverse(b->L, m, b->eye, fit->precision));
    LD* P = fit->precision;
    for (size_t j = 0; j < m; ++j)
      for (size_t k = 0; k < j; ++k) P[j * m + k] = P[k * m + j] = midpointl(P[j * m + k], P[k * m + j]);
    DATAMUNGE_TRY(cholesky(P, m, b->L, &ok));
    if (!ok) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "graphical lasso: covariance inverse is numerically singular");
    return evaluate(fit, b->L, b->eye, b->sample, b->penalty, m, 0);
  }
  identity(b->z, m);
  memset(b->dual, 0, m * m * sizeof(LD));
  LD rho = 1;
  for (size_t iteration = 0; iteration < o->max_iterations; ++iteration) {
    const size_t count = iteration + 1;
    DATAMUNGE_TRY(update_precision(b, rho));
    LD residual = 0, dual_residual = 0, norm = 0;
    for (size_t j = 0; j < m; ++j)
      for (size_t k = 0; k <= j; ++k) {
        const LD previous = b->z[j * m + k], input = b->x[j * m + k] + b->dual[j * m + k];
        const LD threshold = b->penalty[j * m + k] / rho;
        const LD value = copysignl(maxl(0.0L, fabsl(input) - threshold), input);
        const LD difference = b->x[j * m + k] - value;
        b->z[j * m + k] = b->z[k * m + j] = value;
        b->dual[j * m + k] = b->dual[k * m + j] = b->dual[j * m + k] + difference;
        residual = maxl(residual, fabsl(difference));
        dual_residual = maxl(dual_residual, rho * fabsl(value - previous));
        norm = maxl(norm, fabsl(value));
      }
    if (count == o->max_iterations || maxl(residual, dual_residual) <= o->tolerance * maxl(1.0L, norm)) {
      DATAMUNGE_TRY(cholesky(b->z, m, b->L, &ok));
      if (count == o->max_iterations) {
        for (int attempt = 0; !ok && attempt < 64; ++attempt) {
          for (size_t j = 0; j < m; ++j)
            for (size_t k = 0; k < j; ++k) {
              b->z[j * m + k] *= .5L;
              b->z[k * m + j] = b->z[j * m + k];
            }
          DATAMUNGE_TRY(cholesky(b->z, m, b->L, &ok));
        }
        if (!ok) {
          identity(b->z, m);
          identity(b->L, m);
        }
        memcpy(fit->precision, b->z, m * m * sizeof(LD));
        return evaluate(fit, b->L, b->eye, b->sample, b->penalty, m, count);
      }
      if (ok) {
        memcpy(fit->precision, b->z, m * m * sizeof(LD));
        DATAMUNGE_TRY(evaluate(fit, b->L, b->eye, b->sample, b->penalty, m, count));
        if (fit->kkt <= o->tolerance) return DATAMUNGE_OK;
      }
    }
    if (count % 20 == 0) {
      const LD previous_rho = rho;
      if (residual > 10 * dual_residual && rho < 1e6L)
        rho *= 2;
      else if (dual_residual > 10 * residual && rho > 1e-6L)
        rho *= .5L;
      if (rho != previous_rho)
        for (size_t i = 0; i < m * m; ++i) b->dual[i] *= previous_rho / rho;
    }
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "graphical lasso: optimizer exited without an iterate");
}

static int cmp_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

static int cmp_edge(const void* a, const void* b) {
  const datamunge_stats_GraphicalLassoEdge *x = (const datamunge_stats_GraphicalLassoEdge*)a,
                                           *y = (const datamunge_stats_GraphicalLassoEdge*)b;
  if (x->first != y->first) return x->first < y->first ? -1 : 1;
  return (x->second > y->second) - (x->second < y->second);
}

/** @brief Standardizes, solves independent blocks and restores original units (takes @p sample). */
static datamunge_status fit_covariance(LD* sample, size_t p, LD penalty, LD scale, int validate_psd,
                                       const datamunge_stats_GraphicalLassoOptions* o,
                                       datamunge_stats_GraphicalLassoResult* out) {
  datamunge_status st = DATAMUNGE_OK;
  LD* weights = (LD*)datamunge_calloc(p * p, sizeof(LD));
  LD* dev = (LD*)datamunge_alloc(p * sizeof(LD));
  LD *ev = NULL, *evec = NULL;
  size_t* order = (size_t*)datamunge_alloc(p * sizeof(size_t));
  unsigned char* visited = (unsigned char*)datamunge_calloc(p, 1);
  Block blk;
  memset(&blk, 0, sizeof blk);
  if (!weights || !dev || !order || !visited) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    if (!(sample[j * p + j] > 0)) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "graphical lasso: all variables must have positive variance");
      goto done;
    }
    dev[j] = sqrtl(sample[j * p + j]);
  }
  for (size_t j = 0; j < p; ++j) {
    sample[j * p + j] = 1;
    for (size_t k = 0; k < j; ++k) {
      const LD product = dev[j] * dev[k];
      sample[j * p + k] = sample[k * p + j] = sample[j * p + k] / product;
      weights[j * p + k] = weights[k * p + j] = penalty / product;
    }
  }
  if (validate_psd && penalty > 0) {
    ev = (LD*)datamunge_alloc(p * sizeof(LD));
    evec = (LD*)datamunge_alloc(p * p * sizeof(LD));
    if (!ev || !evec) {
      st = no_memory();
      goto done;
    }
    datamunge_cmat_ld av = {sample, p, p, (ptrdiff_t)p, 1};
    datamunge_mat_ld vv = {evec, p, p, (ptrdiff_t)p, 1};
    TRYG(datamunge_linalg_symmetric_eigen_ld(av, ev, vv));
    const LD cutoff = (double)(64 * p) * DBL_EPSILON * maxl(1.0L, ev[0]);
    if (ev[p - 1] < -cutoff) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "graphical lasso: empirical covariance is indefinite");
      goto done;
    }
  }
  out->p = p;
  out->precision = (double*)datamunge_calloc(p * p, sizeof(double));
  out->covariance = (double*)datamunge_calloc(p * p, sizeof(double));
  out->edges = (datamunge_stats_GraphicalLassoEdge*)datamunge_alloc((p * (p - 1) / 2 + 1) *
                                                                    sizeof(datamunge_stats_GraphicalLassoEdge));
  if (!out->precision || !out->covariance || !out->edges) {
    st = no_memory();
    goto done;
  }
  LD objective = 0;
  for (size_t j = 0; j < p; ++j) {
    dev[j] *= scale;
    objective += 2 * logl(dev[j]);
  }
  for (size_t start = 0; start < p; ++start) {
    if (visited[start]) continue;
    size_t m = 0;
    order[m++] = start;
    visited[start] = 1;
    for (size_t k = 0; k < m; ++k) {
      const size_t node = order[k];
      for (size_t j = 0; j < p; ++j)
        if (!visited[j] && fabsl(sample[node * p + j]) > weights[node * p + j]) {
          order[m++] = j;
          visited[j] = 1;
        }
    }
    qsort(order, m, sizeof(size_t), cmp_size); /* unique indices: the sorted order is unique */
    TRYG(block_alloc(&blk, m));
    for (size_t j = 0; j < m; ++j)
      for (size_t k = 0; k < m; ++k) {
        blk.sample[j * m + k] = sample[order[j] * p + order[k]];
        blk.penalty[j * m + k] = weights[order[j] * p + order[k]];
      }
    BlockFit fit;
    TRYG(solve_block(&blk, penalty == 0, o, &fit));
    objective += fit.objective;
    out->iterations = out->iterations < fit.iterations ? fit.iterations : out->iterations;
    double kkt = 0;
    TRYG(output(fit.kkt, 0, &kkt));
    out->max_kkt_violation = out->max_kkt_violation < kkt ? kkt : out->max_kkt_violation;
    for (size_t j = 0; j < m; ++j)
      for (size_t k = 0; k <= j; ++k) {
        const size_t a = order[j], b = order[k];
        const LD covariance = (fit.covariance[j * m + k] * dev[a]) * dev[b];
        const LD precision = (fit.precision[j * m + k] / dev[a]) / dev[b];
        double v = 0;
        TRYG(output(precision, 1, &v));
        out->precision[a * p + b] = out->precision[b * p + a] = v;
        TRYG(output(covariance, a == b, &v));
        out->covariance[a * p + b] = out->covariance[b * p + a] = v;
        if (k != j && precision != 0) {
          const LD partial =
              (-fit.precision[j * m + k] / sqrtl(fit.precision[j * m + j])) / sqrtl(fit.precision[k * m + k]);
          datamunge_stats_GraphicalLassoEdge* e = &out->edges[out->edge_count];
          e->first = b;
          e->second = a;
          TRYG(output(partial, 0, &e->partial_correlation));
          ++out->edge_count;
        }
      }
    block_free(&blk);
    memset(&blk, 0, sizeof blk);
  }
  qsort(out->edges, out->edge_count, sizeof *out->edges, cmp_edge); /* unique (first, second) keys */
  TRYG(output(objective, 0, &out->objective));
  out->converged = out->max_kkt_violation <= o->tolerance;
done:
  block_free(&blk);
  datamunge_free(weights);
  datamunge_free(dev);
  datamunge_free(ev);
  datamunge_free(evec);
  datamunge_free(order);
  datamunge_free(visited);
  return st;
}

datamunge_status datamunge_stats_graphical_lasso(datamunge_cmat_f64 cov, double penalty,
                                                 const datamunge_stats_GraphicalLassoOptions* o,
                                                 datamunge_stats_GraphicalLassoResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(penalty, o));
  const size_t p = cov.rows;
#define C(r, c) cov.data[(ptrdiff_t)(r) * cov.row_stride + (ptrdiff_t)(c) * cov.col_stride]
  int bad = p == 0 || p != cov.cols;
  for (size_t r = 0; !bad && r < p; ++r)
    for (size_t c = 0; !bad && c < p; ++c) bad = !isfinite(C(r, c));
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "graphical lasso: expected a finite square covariance");
  if (p > (PTRDIFF_MAX / sizeof(LD)) / p)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "graphical lasso: dense workspace exceeds storage capacity");
  LD* s = (LD*)datamunge_calloc(p * p, sizeof(LD));
  if (!s) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t j = 0; j < p; ++j) {
    if (!(C(j, j) > 0)) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "graphical lasso: all variables must have positive variance");
      goto done;
    }
    s[j * p + j] = C(j, j);
  }
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k < j; ++k) {
      const LD a = C(j, k), b = C(k, j);
      const LD scale = maxl(maxl(fabsl(a), fabsl(b)), sqrtl(s[j * p + j]) * sqrtl(s[k * p + k]));
      if (fabsl(a - b) > 64 * DBL_EPSILON * scale) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "graphical lasso: covariance must be symmetric");
        goto done;
      }
      s[j * p + k] = s[k * p + j] = midpointl(a, b);
    }
#undef C
  st = fit_covariance(s, p, penalty, 1, 1, o, out);
done:
  datamunge_free(s);
  if (st != DATAMUNGE_OK) datamunge_stats_GraphicalLassoResult_free(out);
  return st;
}

datamunge_status datamunge_stats_fit_graphical_lasso(datamunge_cmat_f64 observations, double penalty,
                                                     const datamunge_stats_GraphicalLassoOptions* o,
                                                     datamunge_stats_GraphicalLassoResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(penalty, o));
  datamunge_stats_EmpiricalCovariance ec;
  memset(&ec, 0, sizeof ec);
  DATAMUNGE_TRY(datamunge_stats_empirical_covariance(observations, 0, &ec));
  const datamunge_status st =
      fit_covariance(ec.covariance, ec.cols, ((LD)penalty / ec.scale) / ec.scale, ec.scale, 0, o, out);
  datamunge_stats_EmpiricalCovariance_clear(&ec);
  if (st != DATAMUNGE_OK) datamunge_stats_GraphicalLassoResult_free(out);
  return st;
}
