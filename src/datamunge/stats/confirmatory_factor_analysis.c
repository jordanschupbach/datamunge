/** @file confirmatory_factor_analysis.c
 *  @brief Maximum likelihood CFA by quasi-Newton ascent in log-variance coordinates. */
#include <datamunge/stats/confirmatory_factor_analysis.h>

#include "likelihood_bfgs.h"

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define CFA "confirmatory factor analysis: "

enum { LOADINGS = 0, LATENT = 1, RESIDUAL = 2 };

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, CFA "out of memory"); }

static long double* lalloc(size_t count) {
  return (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
}

static void lzero(long double* a, size_t count) {
  for (size_t i = 0; i < count; ++i) a[i] = 0.0L;
}

static long double max_l(long double a, long double b) { return a < b ? b : a; }

/* std::midpoint for long double, per the P0811R3 reference algorithm. */
static long double midpoint_l(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

static datamunge_status mm(const long double* a, size_t r, size_t c, const long double* b, size_t c2, long double* out) {
  lzero(out, r * c2);
  return datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(a, r, c), datamunge_cmat_ld_of(b, c, c2),
                                          datamunge_mat_ld_of(out, r, c2));
}

static datamunge_status tr(const long double* a, size_t r, size_t c, long double* out) {
  lzero(out, r * c);
  return datamunge_linalg_dense_transpose_ld(datamunge_cmat_ld_of(a, r, c), datamunge_mat_ld_of(out, c, r));
}

static datamunge_status add(const long double* a, const long double* b, size_t r, size_t c, long double* out) {
  lzero(out, r * c);
  return datamunge_linalg_dense_add_ld(datamunge_cmat_ld_of(a, r, c), datamunge_cmat_ld_of(b, r, c),
                                       datamunge_mat_ld_of(out, r, c));
}

static datamunge_status sub(const long double* a, const long double* b, size_t r, size_t c, long double* out) {
  lzero(out, r * c);
  return datamunge_linalg_dense_sub_ld(datamunge_cmat_ld_of(a, r, c), datamunge_cmat_ld_of(b, r, c),
                                       datamunge_mat_ld_of(out, r, c));
}

static datamunge_status scale(const long double* a, size_t r, size_t c, long double s, long double* out) {
  lzero(out, r * c);
  return datamunge_linalg_dense_scale_ld(datamunge_cmat_ld_of(a, r, c), s, datamunge_mat_ld_of(out, r, c));
}

static datamunge_status cholesky(const long double* a, size_t n, long double* L, int* ok) {
  lzero(L, n * n);
  *ok = 0;
  return datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(a, n, n), datamunge_mat_ld_of(L, n, n), ok);
}

static long double log_determinant(const long double* L, size_t n, int ok) {
  if (!ok) return -(long double)INFINITY;
  long double value = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double d = L[i * n + i];
    if (!(d > 0) || !isfinite(d)) return -(long double)INFINITY;
    value += 2 * logl(d);
  }
  return value;
}

static void symmetrize(long double* m, size_t n) {
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j) m[i * n + j] = m[j * n + i] = midpoint_l(m[i * n + j], m[j * n + i]);
}

static datamunge_status check_storage(size_t rows, size_t cols) {
  if (cols && rows > ((size_t)PTRDIFF_MAX / sizeof(long double)) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, CFA "dense workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

/* Symmetric long double copy of a size x size covariance (averaging the two triangles). */
static datamunge_status covariance(datamunge_cmat_f64 values, size_t size, long double* result) {
  int bad = values.rows != size || values.cols != size;
  for (size_t i = 0; !bad && i < values.rows; ++i)
    for (size_t j = 0; j < values.cols; ++j)
      if (!isfinite(AT(values, i, j))) bad = 1;
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, CFA "invalid covariance shape or values");
  for (size_t i = 0; i < size; ++i) {
    result[i * size + i] = AT(values, i, i);
    for (size_t j = 0; j < i; ++j) {
      const long double a = AT(values, i, j), b = AT(values, j, i);
      if (fabsl(a - b) > 64 * DBL_EPSILON * max_l(fabsl(a), fabsl(b)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, CFA "covariance must be symmetric");
      result[i * size + j] = result[j * size + i] = midpoint_l(a, b);
    }
  }
  return DATAMUNGE_OK;
}

typedef struct {
  int block;
  size_t row, col;
  int log_scale;
} Parameter;

typedef struct {
  long double value;
  int has_score;
  long double* score;
  long double* model[3];
  long double* implied;
} Eval;

typedef struct {
  size_t p, k, f;
  Parameter* free;
  long double* initial[3];
  const long double* sample;
  long double sample_log_det;
  Eval slots[2];
  Eval* slot[2];
  /* Scratch (p x p unless noted). */
  long double *L, *I, *T, *weighted, *tmp, *inverse, *inverse_sample, *t1, *t2, *derivative, *t3, *loading_score, *t4,
      *latent_score;
} Ctx;

static size_t block_size(const Ctx* c, int block) {
  return block == LOADINGS ? c->p * c->k : block == LATENT ? c->k * c->k : c->p * c->p;
}

static size_t block_cols(const Ctx* c, int block) { return block == RESIDUAL ? c->p : c->k; }

static int eval_alloc(Eval* e, const Ctx* c) {
  memset(e, 0, sizeof *e);
  e->value = -(long double)INFINITY;
  e->score = lalloc(c->f);
  e->implied = lalloc(c->p * c->p);
  for (int b = 0; b < 3; ++b) e->model[b] = lalloc(block_size(c, b));
  return e->score && e->implied && e->model[0] && e->model[1] && e->model[2];
}

static void eval_free(Eval* e) {
  datamunge_free(e->score);
  datamunge_free(e->implied);
  for (int b = 0; b < 3; ++b) datamunge_free(e->model[b]);
}

static void eval_copy(const Ctx* c, Eval* to, const Eval* from) {
  to->value = from->value;
  to->has_score = from->has_score;
  memcpy(to->score, from->score, (c->f ? c->f : 1) * sizeof *to->score);
  memcpy(to->implied, from->implied, c->p * c->p * sizeof *to->implied);
  for (int b = 0; b < 3; ++b) memcpy(to->model[b], from->model[b], block_size(c, b) * sizeof *to->model[b]);
}

/* model = initial blocks with the free coordinates applied. */
static void unpack(const Ctx* c, const long double* coordinates, long double* model[3]) {
  for (int b = 0; b < 3; ++b) memcpy(model[b], c->initial[b], block_size(c, b) * sizeof *model[b]);
  for (size_t a = 0; a < c->f; ++a) {
    const Parameter* q = &c->free[a];
    long double* m = model[q->block];
    const size_t cols = block_cols(c, q->block);
    m[q->row * cols + q->col] = q->log_scale ? expl(coordinates[a]) : coordinates[a];
    if (q->block != LOADINGS) m[q->col * cols + q->row] = m[q->row * cols + q->col];
  }
}

static datamunge_status identified(const Ctx* c, long double* const model[3], int* result) {
  *result = 1;
  const size_t f = c->f;
  if (f == 0) return DATAMUNGE_OK;
  const size_t p = c->p, k = c->k, entries = p * (p + 1) / 2;
  DATAMUNGE_TRY(check_storage(entries, f));
  const long double* loading = model[LOADINGS];
  long double* jacobian = lalloc(entries * f);
  long double* weighted = lalloc(p * k);
  long double* U = lalloc(entries * f);
  long double* s = lalloc(f);
  long double* V = lalloc(f * f);
  datamunge_status st = DATAMUNGE_OK;
  if (!jacobian || !weighted || !U || !s || !V) {
    st = no_memory();
    goto done;
  }
  if ((st = mm(loading, p, k, model[LATENT], k, weighted)) != DATAMUNGE_OK) goto done;
  for (size_t q = 0; q < f; ++q) {
    const Parameter* par = &c->free[q];
    const size_t i = par->row, j = par->col;
    /* Log coordinates differ by a positive scalar and have the same rank. */
    long double sc = 0;
    size_t row = 0;
    for (size_t a = 0; a < p; ++a)
      for (size_t b = 0; b <= a; ++b) {
        long double value = 0;
        if (par->block == LOADINGS)
          value = (a == i ? weighted[b * k + j] : 0) + (b == i ? weighted[a * k + j] : 0);
        else if (par->block == LATENT)
          value = loading[a * k + i] * loading[b * k + j] + (i == j ? 0 : loading[a * k + j] * loading[b * k + i]);
        else
          value = (a == i && b == j);
        jacobian[row++ * f + q] = value;
        sc = max_l(sc, fabsl(value));
      }
    if (!(sc > 0)) {
      *result = 0;
      goto done;
    }
    for (size_t r = 0; r < entries; ++r) jacobian[r * f + q] /= sc;
  }
  {
    datamunge_linalg_SVDInfo info;
    memset(&info, 0, sizeof info);
    if ((st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(jacobian, entries, f), 0.0L, 60,
                                      datamunge_mat_ld_of(U, entries, f), s, datamunge_mat_ld_of(V, f, f), &info)) !=
        DATAMUNGE_OK)
      goto done;
    if (!info.converged) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, CFA "identification factorization failed");
      goto done;
    }
    const long double rcond = (double)entries * DBL_EPSILON;
    *result = datamunge_linalg_SVDDecomposition_rank_ld(s, f, entries, f, rcond) == f;
  }
done:
  datamunge_free(jacobian);
  datamunge_free(weighted);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  return st;
}

static datamunge_status evaluate(Ctx* c, const long double* coordinates, Eval* e) {
  const size_t p = c->p, k = c->k;
  e->value = -(long double)INFINITY;
  e->has_score = 0;
  unpack(c, coordinates, e->model);
  int ok = 0;
  DATAMUNGE_TRY(cholesky(e->model[LATENT], k, c->L, &ok));
  if (!isfinite(log_determinant(c->L, k, ok))) return DATAMUNGE_OK;
  DATAMUNGE_TRY(cholesky(e->model[RESIDUAL], p, c->L, &ok));
  if (!isfinite(log_determinant(c->L, p, ok))) return DATAMUNGE_OK;
  const long double* loading = e->model[LOADINGS];
  DATAMUNGE_TRY(tr(loading, p, k, c->T));
  DATAMUNGE_TRY(mm(loading, p, k, e->model[LATENT], k, c->weighted));
  DATAMUNGE_TRY(mm(c->weighted, p, k, c->T, p, c->tmp));
  DATAMUNGE_TRY(add(c->tmp, e->model[RESIDUAL], p, p, e->implied));
  symmetrize(e->implied, p);
  DATAMUNGE_TRY(cholesky(e->implied, p, c->L, &ok));
  const long double determinant = log_determinant(c->L, p, ok);
  if (!isfinite(determinant)) return DATAMUNGE_OK;
  lzero(c->I, p * p);
  for (size_t i = 0; i < p; ++i) c->I[i * p + i] = 1.0L;
  lzero(c->inverse, p * p);
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(datamunge_cmat_ld_of(c->L, p, p), ok,
                                                                       datamunge_cmat_ld_of(c->I, p, p),
                                                                       datamunge_mat_ld_of(c->inverse, p, p)));
  DATAMUNGE_TRY(mm(c->inverse, p, p, c->sample, p, c->inverse_sample));
  long double trace = 0;
  for (size_t i = 0; i < p; ++i) trace += c->inverse_sample[i * p + i];
  const long double value = -.5L * (determinant + trace - c->sample_log_det - (long double)p);
  DATAMUNGE_TRY(mm(c->inverse_sample, p, p, c->inverse, p, c->t1));
  DATAMUNGE_TRY(sub(c->t1, c->inverse, p, p, c->t2));
  DATAMUNGE_TRY(scale(c->t2, p, p, .5L, c->derivative));
  symmetrize(c->derivative, p);
  DATAMUNGE_TRY(mm(c->derivative, p, p, c->weighted, k, c->t3));
  DATAMUNGE_TRY(scale(c->t3, p, k, 2.0L, c->loading_score));
  DATAMUNGE_TRY(mm(c->T, k, p, c->derivative, p, c->t4));
  DATAMUNGE_TRY(mm(c->t4, k, p, loading, k, c->latent_score));
  for (size_t a = 0; a < c->f; ++a) {
    const Parameter* q = &c->free[a];
    const size_t i = q->row, j = q->col;
    if (q->block == LOADINGS) {
      e->score[a] = c->loading_score[i * k + j];
    } else {
      const long double* g = q->block == LATENT ? c->latent_score : c->derivative;
      const size_t n = q->block == LATENT ? k : p;
      e->score[a] = q->log_scale ? g[i * n + i] * e->model[q->block][i * n + i] : g[i * n + j] + g[j * n + i];
    }
  }
  if (!isfinite(value)) return DATAMUNGE_OK;
  for (size_t a = 0; a < c->f; ++a)
    if (!isfinite(e->score[a])) return DATAMUNGE_OK;
  e->value = value;
  e->has_score = 1;
  return DATAMUNGE_OK;
}

static datamunge_status objective_evaluate(void* user, const long double* parameters, size_t d, int slot,
                                           long double* value, long double* score, int* has_score) {
  Ctx* c = (Ctx*)user;
  Eval* e = c->slot[slot];
  DATAMUNGE_TRY(evaluate(c, parameters, e));
  *value = e->value;
  *has_score = e->has_score;
  if (e->has_score)
    for (size_t j = 0; j < d; ++j) score[j] = e->score[j];
  return DATAMUNGE_OK;
}

static datamunge_status objective_accept(void* user) {
  Ctx* c = (Ctx*)user;
  Eval* t = c->slot[0];
  c->slot[0] = c->slot[1];
  c->slot[1] = t;
  return DATAMUNGE_OK;
}

/* Appends the free entries of one block (lower triangle for covariances). */
static datamunge_status append_parameters(Parameter* list, size_t* count, const datamunge_stats_CFAParameters* input,
                                          int block) {
  const datamunge_cmat_u8 mask = input->free_entries;
  if (mask.rows == 0 && mask.cols == 0) return DATAMUNGE_OK;
  int bad = mask.rows != input->values.rows || mask.cols != input->values.cols;
  for (size_t i = 0; !bad && i < mask.rows; ++i)
    for (size_t j = 0; j < mask.cols; ++j)
      if (AT(mask, i, j) > 1) bad = 1;
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, CFA "invalid free-entry mask");
  for (size_t i = 0; i < mask.rows; ++i)
    for (size_t j = 0; j < (block == LOADINGS ? mask.cols : i + 1); ++j) {
      if (block != LOADINGS && AT(mask, i, j) != AT(mask, j, i))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, CFA "covariance mask must be symmetric");
      if (AT(mask, i, j)) {
        list[*count].block = block;
        list[*count].row = i;
        list[*count].col = j;
        list[*count].log_scale = block != LOADINGS && i == j;
        ++*count;
      }
    }
  return DATAMUNGE_OK;
}

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, CFA "result exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static datamunge_status restore(const long double* values, size_t r, size_t cols, const long double* rows_scale,
                                const long double* cols_scale, double* out) {
  for (size_t i = 0; i < r; ++i)
    for (size_t j = 0; j < cols; ++j)
      DATAMUNGE_TRY(output((values[i * cols + j] * (rows_scale ? rows_scale[i] : 1.0L)) * (cols_scale ? cols_scale[j] : 1.0L),
                           &out[i * cols + j]));
  return DATAMUNGE_OK;
}

void datamunge_stats_CFAFit_clear(datamunge_stats_CFAFit* fit) {
  if (!fit) return;
  datamunge_free(fit->loadings);
  datamunge_free(fit->factor_covariance);
  datamunge_free(fit->residual_covariance);
  datamunge_free(fit->implied_covariance);
  datamunge_free(fit->covariance_residuals);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_fit_confirmatory_factor_analysis(datamunge_cmat_f64 empirical_covariance,
                                                                  const datamunge_stats_CFASpecification* spec,
                                                                  const datamunge_stats_CFAOptions* options,
                                                                  datamunge_stats_CFAFit* out) {
  memset(out, 0, sizeof *out);
  const size_t p = empirical_covariance.rows, k = spec->loadings.values.cols;
  int bad = p == 0 || k == 0 || k > p || options->max_iterations == 0 ||
            !(options->tolerance > 0 && options->tolerance < 1) || spec->loadings.values.rows != p;
  for (size_t i = 0; !bad && i < spec->loadings.values.rows; ++i)
    for (size_t j = 0; j < k; ++j)
      if (!isfinite(AT(spec->loadings.values, i, j))) bad = 1;
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, CFA "invalid model dimensions, loadings or controls");
  DATAMUNGE_TRY(check_storage(p, p));

  Ctx c;
  memset(&c, 0, sizeof c);
  c.p = p;
  c.k = k;
  long double* sample = lalloc(p * p);
  long double* scales = lalloc(p);
  long double* L = lalloc(p * p);
  long double* parameters = NULL;
  long double* coordinates = NULL;
  long double* residuals = NULL;
  long double* check_model[3] = {NULL, NULL, NULL};
  Eval best, fit_state;
  memset(&best, 0, sizeof best);
  memset(&fit_state, 0, sizeof fit_state);
  datamunge_status st = DATAMUNGE_OK;
  c.initial[LOADINGS] = lalloc(p * k);
  c.initial[LATENT] = lalloc(k * k);
  c.initial[RESIDUAL] = lalloc(p * p);
  if (!sample || !scales || !L || !c.initial[0] || !c.initial[1] || !c.initial[2]) {
    st = no_memory();
    goto done;
  }
  if ((st = covariance(empirical_covariance, p, sample)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < p; ++i) {
    if (!(sample[i * p + i] > 0)) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, CFA "nonpositive empirical variance");
      goto done;
    }
    scales[i] = sqrtl(sample[i * p + i]);
  }
  if ((st = covariance(spec->factor_covariance.values, k, c.initial[LATENT])) != DATAMUNGE_OK ||
      (st = covariance(spec->residual_covariance.values, p, c.initial[RESIDUAL])) != DATAMUNGE_OK)
    goto done;
  for (size_t i = 0; i < p; ++i) {
    for (size_t j = 0; j < p; ++j) {
      const long double sc = scales[i] * scales[j];
      sample[i * p + j] /= sc;
      c.initial[RESIDUAL][i * p + j] /= sc;
    }
    for (size_t j = 0; j < k; ++j) c.initial[LOADINGS][i * k + j] = AT(spec->loadings.values, i, j) / scales[i];
  }
  int ok = 0;
  if ((st = cholesky(sample, p, L, &ok)) != DATAMUNGE_OK) goto done;
  c.sample_log_det = log_determinant(L, p, ok);
  c.sample = sample;
  if (!isfinite(c.sample_log_det)) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, CFA "empirical covariance is singular");
    goto done;
  }
  {
    int latent_ok = 0, residual_ok = 0;
    if ((st = cholesky(c.initial[LATENT], k, L, &ok)) != DATAMUNGE_OK) goto done;
    latent_ok = isfinite(log_determinant(L, k, ok));
    if (latent_ok) {
      if ((st = cholesky(c.initial[RESIDUAL], p, L, &ok)) != DATAMUNGE_OK) goto done;
      residual_ok = isfinite(log_determinant(L, p, ok));
    }
    if (!latent_ok || !residual_ok) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, CFA "starting covariances must be positive definite");
      goto done;
    }
  }
  {
    const size_t capacity = p * k + k * k + p * p;
    c.free = (Parameter*)datamunge_calloc(capacity ? capacity : 1, sizeof(Parameter));
    if (!c.free) {
      st = no_memory();
      goto done;
    }
    size_t f = 0;
    if ((st = append_parameters(c.free, &f, &spec->loadings, LOADINGS)) != DATAMUNGE_OK ||
        (st = append_parameters(c.free, &f, &spec->factor_covariance, LATENT)) != DATAMUNGE_OK ||
        (st = append_parameters(c.free, &f, &spec->residual_covariance, RESIDUAL)) != DATAMUNGE_OK)
      goto done;
    c.f = f;
  }
  const size_t entries = p * (p + 1) / 2;
  if (c.f > entries) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, CFA "more parameters than distinct covariance entries");
    goto done;
  }
  if ((st = check_storage(c.f, c.f)) != DATAMUNGE_OK) goto done;
  parameters = lalloc(c.f);
  coordinates = lalloc(c.f);
  residuals = lalloc(p * p);
  c.L = lalloc(p * p);
  c.I = lalloc(p * p);
  c.T = lalloc(k * p);
  c.weighted = lalloc(p * k);
  c.tmp = lalloc(p * p);
  c.inverse = lalloc(p * p);
  c.inverse_sample = lalloc(p * p);
  c.t1 = lalloc(p * p);
  c.t2 = lalloc(p * p);
  c.derivative = lalloc(p * p);
  c.t3 = lalloc(p * k);
  c.loading_score = lalloc(p * k);
  c.t4 = lalloc(k * p);
  c.latent_score = lalloc(k * k);
  for (int b = 0; b < 3; ++b) check_model[b] = lalloc(block_size(&c, b));
  if (!parameters || !coordinates || !residuals || !c.L || !c.I || !c.T || !c.weighted || !c.tmp || !c.inverse ||
      !c.inverse_sample || !c.t1 || !c.t2 || !c.derivative || !c.t3 || !c.loading_score || !c.t4 || !c.latent_score ||
      !check_model[0] || !check_model[1] || !check_model[2] || !eval_alloc(&best, &c) || !eval_alloc(&fit_state, &c) ||
      !eval_alloc(&c.slots[0], &c) || !eval_alloc(&c.slots[1], &c)) {
    st = no_memory();
    goto done;
  }
  c.slot[0] = &c.slots[0];
  c.slot[1] = &c.slots[1];
  for (size_t a = 0; a < c.f; ++a) {
    const Parameter* q = &c.free[a];
    const long double v = c.initial[q->block][q->row * block_cols(&c, q->block) + q->col];
    parameters[a] = q->log_scale ? logl(v) : v;
  }
  datamunge_stats_CFAStatus status = DATAMUNGE_STATS_CFA_NUMERICAL_FAILURE;
  best.value = -(long double)INFINITY;
  if (c.f == 0) {
    if ((st = evaluate(&c, parameters, &best)) != DATAMUNGE_OK) goto done;
    status = DATAMUNGE_STATS_CFA_CONVERGED;
  } else {
    int has_identified_start = 0;
    for (int start = 0; start < 3; ++start) {
      memcpy(coordinates, parameters, c.f * sizeof *coordinates);
      if (start)
        for (size_t a = 0; a < c.f; ++a)
          if (c.free[a].block == LOADINGS) coordinates[a] += .35L * sinl(((long double)a + 1.0L) * (start + 1));
      unpack(&c, coordinates, check_model);
      int id = 0;
      if ((st = identified(&c, check_model, &id)) != DATAMUNGE_OK) goto done;
      if (!id) continue;
      has_identified_start = 1;
      const datamunge_stats_LikelihoodObjective objective = {objective_evaluate, objective_accept, &c};
      datamunge_stats_LikelihoodStatus code = DATAMUNGE_STATS_LIKELIHOOD_NUMERICAL_FAILURE;
      if ((st = datamunge_stats_maximize_likelihood(coordinates, c.f, options->max_iterations, options->tolerance,
                                                    &objective, &code)) != DATAMUNGE_OK)
        goto done;
      const datamunge_stats_CFAStatus fit_status = code == DATAMUNGE_STATS_LIKELIHOOD_CONVERGED ? DATAMUNGE_STATS_CFA_CONVERGED
                                                   : code == DATAMUNGE_STATS_LIKELIHOOD_ITERATION_LIMIT
                                                       ? DATAMUNGE_STATS_CFA_ITERATION_LIMIT
                                                       : DATAMUNGE_STATS_CFA_NUMERICAL_FAILURE;
      const long double rounding = 64 * LDBL_EPSILON;
      const Eval* state = c.slot[0];
      if (state->value > best.value + rounding ||
          (fit_status == DATAMUNGE_STATS_CFA_CONVERGED && status != DATAMUNGE_STATS_CFA_CONVERGED &&
           state->value >= best.value - rounding)) {
        eval_copy(&c, &best, state);
        status = fit_status;
      }
    }
    if (!has_identified_start) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, CFA "model covariance Jacobian is rank deficient");
      goto done;
    }
  }
  if (!isfinite(best.value)) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, CFA "no feasible model covariance found");
    goto done;
  }
  {
    int id = 0;
    if ((st = identified(&c, best.model, &id)) != DATAMUNGE_OK) goto done;
    if (!id) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, CFA "fitted model is locally unidentified");
      goto done;
    }
  }
  out->p = p;
  out->k = k;
  out->loadings = (double*)datamunge_calloc(p * k, sizeof(double));
  out->factor_covariance = (double*)datamunge_calloc(k * k, sizeof(double));
  out->residual_covariance = (double*)datamunge_calloc(p * p, sizeof(double));
  out->implied_covariance = (double*)datamunge_calloc(p * p, sizeof(double));
  out->covariance_residuals = (double*)datamunge_calloc(p * p, sizeof(double));
  if (!out->loadings || !out->factor_covariance || !out->residual_covariance || !out->implied_covariance ||
      !out->covariance_residuals) {
    st = no_memory();
    goto done;
  }
  if ((st = restore(best.model[LOADINGS], p, k, scales, NULL, out->loadings)) != DATAMUNGE_OK ||
      (st = restore(best.model[LATENT], k, k, NULL, NULL, out->factor_covariance)) != DATAMUNGE_OK ||
      (st = restore(best.model[RESIDUAL], p, p, scales, scales, out->residual_covariance)) != DATAMUNGE_OK ||
      (st = restore(best.implied, p, p, scales, scales, out->implied_covariance)) != DATAMUNGE_OK ||
      (st = sub(sample, best.implied, p, p, residuals)) != DATAMUNGE_OK ||
      (st = restore(residuals, p, p, scales, scales, out->covariance_residuals)) != DATAMUNGE_OK)
    goto done;
  {
    const long double d = -2 * best.value;
    if ((st = output(0.0L < d ? d : 0.0L, &out->discrepancy)) != DATAMUNGE_OK) goto done;
  }
  out->degrees_of_freedom = entries - c.f;
  out->status = status;
done:
  datamunge_free(sample);
  datamunge_free(scales);
  datamunge_free(L);
  datamunge_free(parameters);
  datamunge_free(coordinates);
  datamunge_free(residuals);
  for (int b = 0; b < 3; ++b) {
    datamunge_free(check_model[b]);
    datamunge_free(c.initial[b]);
  }
  datamunge_free(c.free);
  datamunge_free(c.L);
  datamunge_free(c.I);
  datamunge_free(c.T);
  datamunge_free(c.weighted);
  datamunge_free(c.tmp);
  datamunge_free(c.inverse);
  datamunge_free(c.inverse_sample);
  datamunge_free(c.t1);
  datamunge_free(c.t2);
  datamunge_free(c.derivative);
  datamunge_free(c.t3);
  datamunge_free(c.loading_score);
  datamunge_free(c.t4);
  datamunge_free(c.latent_score);
  eval_free(&best);
  eval_free(&fit_state);
  eval_free(&c.slots[0]);
  eval_free(&c.slots[1]);
  if (st != DATAMUNGE_OK) datamunge_stats_CFAFit_clear(out);
  return st;
}
