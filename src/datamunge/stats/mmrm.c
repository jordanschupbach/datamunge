/** @file mmrm.c
 *  @brief Profiled ML/REML for repeated measures with an unstructured visit covariance. */
#include <datamunge/stats/mmrm.h>

#include "likelihood_bfgs.h"

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define PI_L 3.141592653589793238462643383279502884L

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "mmrm: out of memory"); }

static long double* lalloc(size_t count) {
  return (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
}

static void lzero(long double* a, size_t count) {
  for (size_t i = 0; i < count; ++i) a[i] = 0.0L;
}

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "mmrm: result exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/* out (r x c2) = a (r x c) * b (c x c2). */
static datamunge_status matmul(const long double* a, size_t r, size_t c, const long double* b, size_t c2,
                               long double* out) {
  lzero(out, r * c2);
  return datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(a, r, c), datamunge_cmat_ld_of(b, c, c2),
                                          datamunge_mat_ld_of(out, r, c2));
}

static datamunge_status matvec(const long double* a, size_t r, size_t c, const long double* x, long double* y) {
  lzero(y, r);
  return datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(a, r, c), datamunge_cvec_ld_of(x, c),
                                          datamunge_vec_ld_of(y, r));
}

static datamunge_status transpose(const long double* a, size_t r, size_t c, long double* out) {
  lzero(out, r * c);
  return datamunge_linalg_dense_transpose_ld(datamunge_cmat_ld_of(a, r, c), datamunge_mat_ld_of(out, c, r));
}

/* Cholesky factor of an n x n matrix into L (zeroed first). */
static datamunge_status cholesky(const long double* a, size_t n, long double* L, int* ok) {
  lzero(L, n * n);
  *ok = 0;
  return datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(a, n, n), datamunge_mat_ld_of(L, n, n), ok);
}

/* L^{-1}-based inverse: solve against the identity (I is n x n scratch). */
static datamunge_status chol_inverse(const long double* L, size_t n, int ok, long double* I, long double* out) {
  lzero(I, n * n);
  for (size_t i = 0; i < n; ++i) I[i * n + i] = 1.0L;
  lzero(out, n * n);
  return datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(datamunge_cmat_ld_of(L, n, n), ok,
                                                                datamunge_cmat_ld_of(I, n, n),
                                                                datamunge_mat_ld_of(out, n, n));
}

/* Log determinant from a factor; -infinity when not positive definite or ill-conditioned. */
static long double log_determinant(const long double* L, size_t n, int ok) {
  if (!ok) return -(long double)INFINITY;
  long double result = 0, smallest = (long double)INFINITY, largest = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double d = L[i * n + i];
    if (!(d > 0) || !isfinite(d)) return -(long double)INFINITY;
    smallest = d < smallest ? d : smallest;
    largest = largest < d ? d : largest;
    result += 2 * logl(d);
  }
  return smallest > largest * 8 * sqrtl(LDBL_EPSILON) ? result : -(long double)INFINITY;
}

typedef struct {
  size_t m;            /* Observed visits. */
  size_t* visits;      /* m positions in the full covariance. */
  size_t count;        /* Subjects. */
  long double* design; /* count blocks of m x p. */
  long double* response; /* count blocks of m. */
  long double* inverse;  /* m x m. */
  long double* wx;       /* count blocks of m x p: inverse * design. */
} Pattern;

typedef struct {
  long double value;
  int has_score;
  long double* score;
  long double* coefficients;
  long double* fixed_covariance;
  long double* visit_covariance;
} Profile;

typedef struct {
  Pattern* patterns;
  size_t pattern_count;
  size_t n, p, q, parameters;
  int reml;
  Profile slots[2];
  Profile* slot[2];
  /* Scratch. */
  long double *lower, *upper, *L, *I, *cov, *gram, *rhs, *Lp, *derivative, *lower_score;
  long double *fitted, *error, *weighted, *tmp, *xt, *adjustment;
} Problem;

static datamunge_status evaluate(Problem* pr, const long double* parameters, Profile* result) {
  const size_t n = pr->n, p = pr->p, q = pr->q;
  result->value = -(long double)INFINITY;
  result->has_score = 0;
  lzero(pr->lower, q * q);
  size_t parameter = 0;
  for (size_t i = 0; i < q; ++i) {
    for (size_t j = 0; j < i; ++j) pr->lower[i * q + j] = parameters[parameter++];
    pr->lower[i * q + i] = expl(parameters[parameter++]);
  }
  DATAMUNGE_TRY(transpose(pr->lower, q, q, pr->upper));
  DATAMUNGE_TRY(matmul(pr->lower, q, q, pr->upper, q, result->visit_covariance));
  int ok = 0;
  DATAMUNGE_TRY(cholesky(result->visit_covariance, q, pr->L, &ok));
  if (!isfinite(log_determinant(pr->L, q, ok))) return DATAMUNGE_OK;

  lzero(pr->gram, p * p);
  lzero(pr->rhs, p);
  long double determinant = 0;
  for (size_t b = 0; b < pr->pattern_count; ++b) {
    Pattern* pat = &pr->patterns[b];
    const size_t m = pat->m;
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < m; ++j) pr->cov[i * m + j] = result->visit_covariance[pat->visits[i] * q + pat->visits[j]];
    DATAMUNGE_TRY(cholesky(pr->cov, m, pr->L, &ok));
    const long double log_det = log_determinant(pr->L, m, ok);
    if (!isfinite(log_det)) return DATAMUNGE_OK;
    determinant += (long double)pat->count * log_det;
    DATAMUNGE_TRY(chol_inverse(pr->L, m, ok, pr->I, pat->inverse));
    for (size_t g = 0; g < pat->count; ++g) {
      const long double* x = pat->design + g * m * p;
      const long double* y = pat->response + g * m;
      long double* wx = pat->wx + g * m * p;
      DATAMUNGE_TRY(matmul(pat->inverse, m, m, x, p, wx));
      for (size_t j = 0; j < p; ++j) {
        for (size_t i = 0; i < m; ++i) pr->rhs[j] += wx[i * p + j] * y[i];
        for (size_t k = 0; k <= j; ++k)
          for (size_t i = 0; i < m; ++i) pr->gram[j * p + k] += x[i * p + j] * wx[i * p + k];
      }
    }
  }
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k < j; ++k) pr->gram[k * p + j] = pr->gram[j * p + k];
  DATAMUNGE_TRY(cholesky(pr->gram, p, pr->Lp, &ok));
  const long double fixed_determinant = log_determinant(pr->Lp, p, ok);
  if (!isfinite(fixed_determinant)) return DATAMUNGE_OK;
  lzero(result->coefficients, p);
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_ld(datamunge_cmat_ld_of(pr->Lp, p, p), ok,
                                                                datamunge_cvec_ld_of(pr->rhs, p),
                                                                datamunge_vec_ld_of(result->coefficients, p)));
  DATAMUNGE_TRY(chol_inverse(pr->Lp, p, ok, pr->I, result->fixed_covariance));

  lzero(pr->derivative, q * q);
  long double quadratic = 0;
  for (size_t b = 0; b < pr->pattern_count; ++b) {
    const Pattern* pat = &pr->patterns[b];
    const size_t m = pat->m;
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < m; ++j)
        pr->derivative[pat->visits[i] * q + pat->visits[j]] -= (long double)pat->count * pat->inverse[i * m + j];
    for (size_t g = 0; g < pat->count; ++g) {
      const long double* x = pat->design + g * m * p;
      const long double* y = pat->response + g * m;
      const long double* wx = pat->wx + g * m * p;
      DATAMUNGE_TRY(matvec(x, m, p, result->coefficients, pr->fitted));
      for (size_t i = 0; i < m; ++i) pr->error[i] = y[i] - pr->fitted[i];
      DATAMUNGE_TRY(matvec(pat->inverse, m, m, pr->error, pr->weighted));
      long double dot = 0.0L;
      for (size_t i = 0; i < m; ++i) dot = dot + pr->error[i] * pr->weighted[i];
      quadratic += dot;
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < m; ++j)
          pr->derivative[pat->visits[i] * q + pat->visits[j]] += pr->weighted[i] * pr->weighted[j];
      if (pr->reml) {
        DATAMUNGE_TRY(matmul(wx, m, p, result->fixed_covariance, p, pr->tmp));
        DATAMUNGE_TRY(transpose(wx, m, p, pr->xt));
        DATAMUNGE_TRY(matmul(pr->tmp, m, p, pr->xt, m, pr->adjustment));
        for (size_t i = 0; i < m; ++i)
          for (size_t j = 0; j < m; ++j)
            pr->derivative[pat->visits[i] * q + pat->visits[j]] += pr->adjustment[i * m + j];
      }
    }
  }
  const size_t df = pr->reml ? n - p : n;
  const long double value =
      -.5L * (determinant + quadratic + (long double)df * logl(2 * PI_L) + (pr->reml ? fixed_determinant : 0)) /
      (long double)n;
  DATAMUNGE_TRY(matmul(pr->derivative, q, q, pr->lower, q, pr->lower_score));
  size_t at = 0;
  for (size_t i = 0; i < q; ++i) {
    for (size_t j = 0; j < i; ++j) result->score[at++] = pr->lower_score[i * q + j] / (long double)n;
    result->score[at++] = pr->lower_score[i * q + i] * pr->lower[i * q + i] / (long double)n;
  }
  if (!isfinite(value)) return DATAMUNGE_OK;
  for (size_t j = 0; j < at; ++j)
    if (!isfinite(result->score[j])) return DATAMUNGE_OK;
  result->value = value;
  result->has_score = 1;
  return DATAMUNGE_OK;
}

static datamunge_status objective_evaluate(void* user, const long double* parameters, size_t d, int slot,
                                           long double* value, long double* score, int* has_score) {
  Problem* pr = (Problem*)user;
  Profile* r = pr->slot[slot];
  DATAMUNGE_TRY(evaluate(pr, parameters, r));
  *value = r->value;
  *has_score = r->has_score;
  if (r->has_score)
    for (size_t j = 0; j < d; ++j) score[j] = r->score[j];
  return DATAMUNGE_OK;
}

static datamunge_status objective_accept(void* user) {
  Problem* pr = (Problem*)user;
  Profile* t = pr->slot[0];
  pr->slot[0] = pr->slot[1];
  pr->slot[1] = t;
  return DATAMUNGE_OK;
}

/* Runs the optimizer from start; the final state is copied into best. */
static datamunge_status optimize(Problem* pr, long double* start, size_t max_iterations, long double tolerance,
                                 Profile* best, datamunge_stats_LikelihoodStatus* code) {
  const datamunge_stats_LikelihoodObjective objective = {objective_evaluate, objective_accept, pr};
  *code = DATAMUNGE_STATS_LIKELIHOOD_NUMERICAL_FAILURE;
  DATAMUNGE_TRY(datamunge_stats_maximize_likelihood(start, pr->parameters, max_iterations, tolerance, &objective, code));
  const Profile* s = pr->slot[0];
  best->value = s->value;
  best->has_score = s->has_score;
  memcpy(best->score, s->score, pr->parameters * sizeof *s->score);
  memcpy(best->coefficients, s->coefficients, pr->p * sizeof *s->coefficients);
  memcpy(best->fixed_covariance, s->fixed_covariance, pr->p * pr->p * sizeof *s->fixed_covariance);
  memcpy(best->visit_covariance, s->visit_covariance, pr->q * pr->q * sizeof *s->visit_covariance);
  return DATAMUNGE_OK;
}

static int profile_alloc(Profile* r, size_t parameters, size_t p, size_t q) {
  memset(r, 0, sizeof *r);
  r->value = -(long double)INFINITY;
  r->score = lalloc(parameters);
  r->coefficients = lalloc(p);
  r->fixed_covariance = lalloc(p * p);
  r->visit_covariance = lalloc(q * q);
  return r->score && r->coefficients && r->fixed_covariance && r->visit_covariance;
}

static void profile_free(Profile* r) {
  datamunge_free(r->score);
  datamunge_free(r->coefficients);
  datamunge_free(r->fixed_covariance);
  datamunge_free(r->visit_covariance);
}

void datamunge_stats_MMRMFit_clear(datamunge_stats_MMRMFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->covariance);
  datamunge_free(fit->visit_levels);
  datamunge_free(fit->visit_covariance);
  datamunge_free(fit->fitted);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_mmrm_predict(const double* coefficients, size_t p, datamunge_cmat_f64 design,
                                              double* out) {
  int finite = design.cols == p;
  for (size_t i = 0; finite && i < design.rows; ++i)
    for (size_t j = 0; j < design.cols; ++j)
      if (!isfinite(AT(design, i, j))) finite = 0;
  for (size_t j = 0; finite && j < p; ++j)
    if (!isfinite(coefficients[j])) finite = 0;
  if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mmrm: incompatible prediction design");
  for (size_t i = 0; i < design.rows; ++i) {
    long double mean = 0;
    for (size_t j = 0; j < design.cols; ++j) mean += (long double)AT(design, i, j) * coefficients[j];
    DATAMUNGE_TRY(output(mean, &out[i]));
  }
  return DATAMUNGE_OK;
}

static int size_cmp(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return x < y ? -1 : (y < x ? 1 : 0);
}

/* Sorted distinct labels (library-allocated) and their count. */
static datamunge_status visit_levels(const size_t* visit, size_t n, size_t** levels, size_t* count) {
  size_t* l = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (!l) return no_memory();
  if (n) memcpy(l, visit, n * sizeof *l);
  qsort(l, n, sizeof *l, size_cmp);
  size_t c = 0;
  for (size_t i = 0; i < n; ++i)
    if (c == 0 || l[c - 1] != l[i]) l[c++] = l[i];
  *levels = l;
  *count = c;
  return DATAMUNGE_OK;
}

static size_t lower_bound(const size_t* levels, size_t count, size_t label) {
  size_t lo = 0, hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (levels[mid] < label)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

/* Row ordering helpers (qsort has no context: keys are copied). */
typedef struct {
  size_t key, row;
} KeyRow;

static int keyrow_cmp(const void* a, const void* b) {
  const KeyRow* x = (const KeyRow*)a;
  const KeyRow* y = (const KeyRow*)b;
  if (x->key != y->key) return x->key < y->key ? -1 : 1;
  return x->row < y->row ? -1 : (y->row < x->row ? 1 : 0);
}

typedef struct {
  const size_t* pattern; /* Visit positions of the subject. */
  size_t m;
  size_t order;          /* Subject order (ascending id). */
  const size_t* rows;    /* Rows sorted by position. */
} SubjectKey;

static int subject_pattern_cmp(const void* a, const void* b) {
  const SubjectKey* x = (const SubjectKey*)a;
  const SubjectKey* y = (const SubjectKey*)b;
  const size_t m = x->m < y->m ? x->m : y->m;
  for (size_t i = 0; i < m; ++i)
    if (x->pattern[i] != y->pattern[i]) return x->pattern[i] < y->pattern[i] ? -1 : 1;
  if (x->m != y->m) return x->m < y->m ? -1 : 1;
  return x->order < y->order ? -1 : (y->order < x->order ? 1 : 0);
}

static int same_pattern(const SubjectKey* x, const SubjectKey* y) {
  return x->m == y->m && memcmp(x->pattern, y->pattern, x->m * sizeof *x->pattern) == 0;
}

static datamunge_status invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

/* Initial log-Cholesky parameters from a pairwise correlation, shrinking it until definite. */
static datamunge_status initial_correlation(long double* correlation, size_t q, long double* L, long double* start) {
  int ok = 0;
  DATAMUNGE_TRY(cholesky(correlation, q, L, &ok));
  while (!isfinite(log_determinant(L, q, ok))) {
    for (size_t i = 0; i < q; ++i)
      for (size_t j = 0; j < i; ++j) {
        correlation[i * q + j] *= .5L;
        correlation[j * q + i] = correlation[i * q + j];
      }
    DATAMUNGE_TRY(cholesky(correlation, q, L, &ok));
  }
  size_t at = 0;
  for (size_t i = 0; i < q; ++i) {
    for (size_t j = 0; j < i; ++j) start[at++] = L[i * q + j];
    start[at++] = logl(L[i * q + i]);
  }
  return DATAMUNGE_OK;
}

static long double max_l(long double a, long double b) { return a < b ? b : a; }

datamunge_status datamunge_stats_fit_mmrm(datamunge_cmat_f64 design, const double* response, size_t response_size,
                                          const size_t* subject, size_t subject_size, const size_t* visit,
                                          size_t visit_size, const datamunge_stats_MMRMOptions* options,
                                          datamunge_stats_MMRMFit* out) {
  memset(out, 0, sizeof *out);
  const size_t n = design.rows, p = design.cols;
  int bad = n <= p || p == 0 || response_size != n || subject_size != n || visit_size != n ||
            !(options->tolerance > 0 && options->tolerance < 1) || options->max_iterations == 0;
  for (size_t i = 0; !bad && i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      if (!isfinite(AT(design, i, j))) bad = 1;
  for (size_t i = 0; !bad && i < n; ++i)
    if (!isfinite(response[i])) bad = 1;
  if (bad) return invalid("mmrm: invalid fixed design, observations, labels or controls");

  size_t* levels = NULL;
  size_t q = 0;
  DATAMUNGE_TRY(visit_levels(visit, n, &levels, &q));
  datamunge_status st = DATAMUNGE_OK;
  size_t* positions = NULL;
  KeyRow* by_subject = NULL;
  size_t* row_order = NULL;
  size_t* patterns_flat = NULL;
  SubjectKey* subjects = NULL;
  size_t* pairs = NULL;
  long double *x = NULL, *y = NULL, *x_scale = NULL, *visit_scale = NULL, *visit_magnitude = NULL;
  long double *U = NULL, *s = NULL, *V = NULL, *initial_beta = NULL, *residual = NULL, *working_scale = NULL;
  long double *correlation = NULL, *start = NULL, *zero_start = NULL;
  Problem pr;
  memset(&pr, 0, sizeof pr);
  Profile best, alternative;
  memset(&best, 0, sizeof best);
  memset(&alternative, 0, sizeof alternative);

  positions = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!positions) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) positions[i] = lower_bound(levels, q, visit[i]);
  {
    const size_t capacity = (size_t)PTRDIFF_MAX / sizeof(long double);
    if (q > capacity / q || n > capacity / p || p > capacity / p) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "mmrm: covariance or design exceeds storage capacity");
      goto done;
    }
    const size_t parameters = q * (q + 1) / 2;
    if (parameters > capacity / parameters) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "mmrm: likelihood information exceeds storage capacity");
      goto done;
    }
    pr.parameters = parameters;
  }

  /* Rows grouped by subject (ascending id, rows ascending), then sorted by visit position. */
  by_subject = (KeyRow*)datamunge_alloc(n * sizeof(KeyRow));
  row_order = (size_t*)datamunge_alloc(n * sizeof(size_t));
  patterns_flat = (size_t*)datamunge_alloc(n * sizeof(size_t));
  subjects = (SubjectKey*)datamunge_alloc(n * sizeof(SubjectKey));
  pairs = (size_t*)datamunge_calloc(q * q, sizeof(size_t));
  if (!by_subject || !row_order || !patterns_flat || !subjects || !pairs) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    by_subject[i].key = subject[i];
    by_subject[i].row = i;
  }
  qsort(by_subject, n, sizeof *by_subject, keyrow_cmp);
  size_t subject_count = 0;
  {
    KeyRow* tmp = (KeyRow*)datamunge_alloc(n * sizeof(KeyRow));
    if (!tmp) {
      st = no_memory();
      goto done;
    }
    for (size_t first = 0; first < n;) {
      size_t last = first;
      while (last < n && by_subject[last].key == by_subject[first].key) ++last;
      ++subject_count;
      first = last;
    }
    if (subject_count < 2) {
      datamunge_free(tmp);
      st = invalid("mmrm: at least two subjects are needed");
      goto done;
    }
    subject_count = 0;
    for (size_t first = 0; first < n;) {
      size_t last = first;
      while (last < n && by_subject[last].key == by_subject[first].key) ++last;
      const size_t m = last - first;
      for (size_t a = 0; a < m; ++a) {
        tmp[a].key = positions[by_subject[first + a].row];
        tmp[a].row = by_subject[first + a].row;
      }
      qsort(tmp, m, sizeof *tmp, keyrow_cmp);
      for (size_t a = 0; a < m; ++a) {
        row_order[first + a] = tmp[a].row;
        patterns_flat[first + a] = tmp[a].key;
      }
      for (size_t a = 1; a < m; ++a)
        if (patterns_flat[first + a] == patterns_flat[first + a - 1]) {
          datamunge_free(tmp);
          st = invalid("mmrm: each subject and visit require a unique row");
          goto done;
        }
      for (size_t a = 0; a < m; ++a)
        for (size_t b = 0; b <= a; ++b) ++pairs[patterns_flat[first + a] * q + patterns_flat[first + b]];
      subjects[subject_count].pattern = patterns_flat + first;
      subjects[subject_count].m = m;
      subjects[subject_count].order = subject_count;
      subjects[subject_count].rows = row_order + first;
      ++subject_count;
      first = last;
    }
    datamunge_free(tmp);
  }
  for (size_t i = 0; i < q; ++i)
    for (size_t j = 0; j < i; ++j)
      if (pairs[i * q + j] == 0) {
        st = invalid("mmrm: each pair of visits requires joint observations");
        goto done;
      }
  qsort(subjects, subject_count, sizeof *subjects, subject_pattern_cmp);

  x = lalloc(n * p);
  y = lalloc(n);
  x_scale = lalloc(p);
  visit_scale = lalloc(q);
  visit_magnitude = lalloc(q);
  U = lalloc(n * p);
  s = lalloc(p);
  V = lalloc(p * p);
  initial_beta = lalloc(p);
  residual = lalloc(n);
  working_scale = lalloc(p);
  if (!x || !y || !x_scale || !visit_scale || !visit_magnitude || !U || !s || !V || !initial_beta || !residual ||
      !working_scale) {
    st = no_memory();
    goto done;
  }
  long double y_scale = 0;
  for (size_t i = 0; i < n; ++i) y_scale = max_l(y_scale, fabsl((long double)response[i]));
  if (y_scale == 0) {
    st = invalid("mmrm: no residual variation");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) y[i] = response[i] / y_scale;
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) x_scale[j] = max_l(x_scale[j], fabsl((long double)AT(design, i, j)));
    if (x_scale[j] == 0) {
      st = invalid("mmrm: zero fixed design column");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) x[i * p + j] = AT(design, i, j) / x_scale[j];
  }
  {
    datamunge_linalg_SVDInfo info;
    memset(&info, 0, sizeof info);
    if ((st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(x, n, p), 0.0L, 60, datamunge_mat_ld_of(U, n, p), s,
                                      datamunge_mat_ld_of(V, p, p), &info)) != DATAMUNGE_OK)
      goto done;
    if (!info.converged || datamunge_linalg_SVDDecomposition_rank_ld(s, p, n, p, -1.0L) != p) {
      st = invalid("mmrm: aliased fixed design");
      goto done;
    }
    /* Translating the response by X times an initial coefficient vector preserves the covariance
     * likelihood and reduces cancellation in GLS. */
    if ((st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(U, n, p), s, datamunge_cmat_ld_of(V, p, p),
                                                         -1.0L, datamunge_cvec_ld_of(y, n),
                                                         datamunge_vec_ld_of(initial_beta, p))) != DATAMUNGE_OK)
      goto done;
  }
  if ((st = matvec(x, n, p, initial_beta, residual)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i) {
    long double* magnitude = &visit_magnitude[positions[i]];
    long double mx = *magnitude;
    if (mx < fabsl(y[i])) mx = fabsl(y[i]);
    if (mx < fabsl(residual[i])) mx = fabsl(residual[i]);
    *magnitude = mx;
    residual[i] = y[i] - residual[i];
    visit_scale[positions[i]] = hypotl(visit_scale[positions[i]], residual[i]);
  }
  for (size_t v = 0; v < q; ++v) {
    visit_scale[v] /= sqrtl((long double)pairs[v * q + v]);
    if (visit_scale[v] <= 64 * LDBL_EPSILON * visit_magnitude[v]) {
      st = invalid("mmrm: a visit has no residual variation");
      goto done;
    }
  }
  for (size_t j = 0; j < p; ++j)
    for (size_t i = 0; i < n; ++i)
      working_scale[j] = max_l(working_scale[j], fabsl(x[i * p + j]) / visit_scale[positions[i]]);

  /* Problem blocks, one per distinct pattern in lexicographic order. */
  pr.n = n;
  pr.p = p;
  pr.q = q;
  pr.reml = options->reml != 0;
  correlation = lalloc(q * q);
  pr.patterns = (Pattern*)datamunge_calloc(subject_count, sizeof(Pattern));
  if (!correlation || !pr.patterns) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < q; ++i) correlation[i * q + i] = 1.0L;
  size_t max_m = 1;
  for (size_t first = 0; first < subject_count;) {
    size_t last = first;
    while (last < subject_count && same_pattern(&subjects[last], &subjects[first])) ++last;
    Pattern* pat = &pr.patterns[pr.pattern_count++];
    const size_t m = subjects[first].m;
    max_m = max_m < m ? m : max_m;
    pat->m = m;
    pat->count = last - first;
    pat->visits = (size_t*)datamunge_alloc(m * sizeof(size_t));
    pat->design = lalloc(pat->count * m * p);
    pat->response = lalloc(pat->count * m);
    pat->inverse = lalloc(m * m);
    pat->wx = lalloc(pat->count * m * p);
    if (!pat->visits || !pat->design || !pat->response || !pat->inverse || !pat->wx) {
      st = no_memory();
      goto done;
    }
    memcpy(pat->visits, subjects[first].pattern, m * sizeof *pat->visits);
    for (size_t g = 0; g < pat->count; ++g) {
      const size_t* indices = subjects[first + g].rows;
      long double* bd = pat->design + g * m * p;
      long double* br = pat->response + g * m;
      for (size_t j = 0; j < m; ++j) {
        const size_t row = indices[j], v = pat->visits[j];
        const long double scale = visit_scale[v];
        br[j] = residual[row] / scale;
        for (size_t k = 0; k < p; ++k) bd[j * p + k] = x[row * p + k] / (scale * working_scale[k]);
        for (size_t k = 0; k < j; ++k) {
          const size_t w = pat->visits[k];
          correlation[v * q + w] += (residual[row] / scale) * (residual[indices[k]] / visit_scale[w]);
        }
      }
    }
    first = last;
  }
  for (size_t i = 0; i < q; ++i)
    for (size_t j = 0; j < i; ++j) {
      const long double r = correlation[i * q + j] / (long double)pairs[i * q + j];
      const long double lo = -.99L, hi = .99L;
      const long double t = r < lo ? lo : r;
      correlation[j * q + i] = correlation[i * q + j] = .75L * (hi < t ? hi : t);
    }

  /* Scratch and slots. */
  {
    const size_t big = q > p ? q : p;
    pr.lower = lalloc(q * q);
    pr.upper = lalloc(q * q);
    pr.L = lalloc(big * big);
    pr.I = lalloc(big * big);
    pr.cov = lalloc(max_m * max_m);
    pr.gram = lalloc(p * p);
    pr.rhs = lalloc(p);
    pr.Lp = lalloc(p * p);
    pr.derivative = lalloc(q * q);
    pr.lower_score = lalloc(q * q);
    pr.fitted = lalloc(max_m);
    pr.error = lalloc(max_m);
    pr.weighted = lalloc(max_m);
    pr.tmp = lalloc(max_m * p);
    pr.xt = lalloc(p * max_m);
    pr.adjustment = lalloc(max_m * max_m);
    start = lalloc(pr.parameters);
    zero_start = lalloc(pr.parameters);
    if (!pr.lower || !pr.upper || !pr.L || !pr.I || !pr.cov || !pr.gram || !pr.rhs || !pr.Lp || !pr.derivative ||
        !pr.lower_score || !pr.fitted || !pr.error || !pr.weighted || !pr.tmp || !pr.xt || !pr.adjustment || !start ||
        !zero_start || !profile_alloc(&pr.slots[0], pr.parameters, p, q) ||
        !profile_alloc(&pr.slots[1], pr.parameters, p, q) || !profile_alloc(&best, pr.parameters, p, q) ||
        !profile_alloc(&alternative, pr.parameters, p, q)) {
      st = no_memory();
      goto done;
    }
    pr.slot[0] = &pr.slots[0];
    pr.slot[1] = &pr.slots[1];
  }
  datamunge_stats_LikelihoodStatus best_code, alternative_code;
  if ((st = optimize(&pr, zero_start, options->max_iterations, options->tolerance, &best, &best_code)) != DATAMUNGE_OK)
    goto done;
  if ((st = initial_correlation(correlation, q, pr.L, start)) != DATAMUNGE_OK) goto done;
  {
    int nonzero = 0;
    for (size_t j = 0; j < pr.parameters; ++j)
      if (start[j] != 0) nonzero = 1;
    if (nonzero) {
      if ((st = optimize(&pr, start, options->max_iterations, options->tolerance, &alternative, &alternative_code)) !=
          DATAMUNGE_OK)
        goto done;
      const long double rounding = 64 * LDBL_EPSILON * max_l(1.0L, fabsl(best.value));
      if (!best.has_score || alternative.value > best.value + rounding ||
          (alternative_code == DATAMUNGE_STATS_LIKELIHOOD_CONVERGED && best_code != DATAMUNGE_STATS_LIKELIHOOD_CONVERGED &&
           alternative.value >= best.value - rounding)) {
        const Profile t = best;
        best = alternative;
        alternative = t;
        best_code = alternative_code;
      }
    }
  }
  if (!best.has_score) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mmrm: no usable positive-definite fit was found");
    goto done;
  }

  out->p = p;
  out->q = q;
  out->n = n;
  out->status = best_code == DATAMUNGE_STATS_LIKELIHOOD_CONVERGED         ? DATAMUNGE_STATS_MMRM_CONVERGED
                : best_code == DATAMUNGE_STATS_LIKELIHOOD_ITERATION_LIMIT ? DATAMUNGE_STATS_MMRM_ITERATION_LIMIT
                                                                          : DATAMUNGE_STATS_MMRM_NUMERICAL_FAILURE;
  out->coefficients = (double*)datamunge_calloc(p, sizeof(double));
  out->covariance = (double*)datamunge_calloc(p * p, sizeof(double));
  out->visit_levels = (size_t*)datamunge_alloc(q * sizeof(size_t));
  out->visit_covariance = (double*)datamunge_calloc(q * q, sizeof(double));
  out->fitted = (double*)datamunge_calloc(n, sizeof(double));
  if (!out->coefficients || !out->covariance || !out->visit_levels || !out->visit_covariance || !out->fitted) {
    st = no_memory();
    goto done;
  }
  memcpy(out->visit_levels, levels, q * sizeof *levels);
  {
    const long double log_y_scale = logl(y_scale);
    long double log_likelihood = (long double)n * best.value;
    for (size_t v = 0; v < q; ++v) log_likelihood -= (long double)pairs[v * q + v] * (log_y_scale + logl(visit_scale[v]));
    for (size_t j = 0; j < p; ++j) {
      const long double scale = (y_scale / x_scale[j]) / working_scale[j];
      if ((st = output((initial_beta[j] + best.coefficients[j] / working_scale[j]) * (y_scale / x_scale[j]),
                       &out->coefficients[j])) != DATAMUNGE_OK)
        goto done;
      for (size_t k = 0; k <= j; ++k) {
        double c = 0;
        if ((st = output(best.fixed_covariance[j * p + k] * scale * ((y_scale / x_scale[k]) / working_scale[k]), &c)) !=
            DATAMUNGE_OK)
          goto done;
        out->covariance[j * p + k] = out->covariance[k * p + j] = c;
      }
      if (pr.reml) log_likelihood -= logl(x_scale[j]) + logl(working_scale[j]) - log_y_scale;
    }
    for (size_t i = 0; i < q; ++i)
      for (size_t j = 0; j <= i; ++j) {
        double c = 0;
        if ((st = output(best.visit_covariance[i * q + j] * (y_scale * visit_scale[i]) * (y_scale * visit_scale[j]),
                         &c)) != DATAMUNGE_OK)
          goto done;
        out->visit_covariance[i * q + j] = out->visit_covariance[j * q + i] = c;
      }
    if ((st = datamunge_stats_mmrm_predict(out->coefficients, p, design, out->fitted)) != DATAMUNGE_OK) goto done;
    st = output(log_likelihood, &out->log_likelihood);
  }
done:
  datamunge_free(levels);
  datamunge_free(positions);
  datamunge_free(by_subject);
  datamunge_free(row_order);
  datamunge_free(patterns_flat);
  datamunge_free(subjects);
  datamunge_free(pairs);
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(x_scale);
  datamunge_free(visit_scale);
  datamunge_free(visit_magnitude);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(initial_beta);
  datamunge_free(residual);
  datamunge_free(working_scale);
  datamunge_free(correlation);
  datamunge_free(start);
  datamunge_free(zero_start);
  if (pr.patterns)
    for (size_t b = 0; b < pr.pattern_count; ++b) {
      datamunge_free(pr.patterns[b].visits);
      datamunge_free(pr.patterns[b].design);
      datamunge_free(pr.patterns[b].response);
      datamunge_free(pr.patterns[b].inverse);
      datamunge_free(pr.patterns[b].wx);
    }
  datamunge_free(pr.patterns);
  datamunge_free(pr.lower);
  datamunge_free(pr.upper);
  datamunge_free(pr.L);
  datamunge_free(pr.I);
  datamunge_free(pr.cov);
  datamunge_free(pr.gram);
  datamunge_free(pr.rhs);
  datamunge_free(pr.Lp);
  datamunge_free(pr.derivative);
  datamunge_free(pr.lower_score);
  datamunge_free(pr.fitted);
  datamunge_free(pr.error);
  datamunge_free(pr.weighted);
  datamunge_free(pr.tmp);
  datamunge_free(pr.xt);
  datamunge_free(pr.adjustment);
  profile_free(&pr.slots[0]);
  profile_free(&pr.slots[1]);
  profile_free(&best);
  profile_free(&alternative);
  if (st != DATAMUNGE_OK) datamunge_stats_MMRMFit_clear(out);
  return st;
}

datamunge_status datamunge_stats_fit_mmrm_means(const double* response, size_t response_size, const size_t* subject,
                                                size_t subject_size, const size_t* visit, size_t visit_size,
                                                const datamunge_stats_MMRMOptions* options,
                                                datamunge_stats_MMRMFit* out) {
  memset(out, 0, sizeof *out);
  if (response_size == 0 || response_size != visit_size || response_size != subject_size)
    return invalid("mmrm: response and labels must have the same nonzero length");
  size_t* levels = NULL;
  size_t q = 0;
  DATAMUNGE_TRY(visit_levels(visit, visit_size, &levels, &q));
  if (response_size > ((size_t)PTRDIFF_MAX / sizeof(double)) / q) {
    datamunge_free(levels);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "mmrm: fixed design exceeds storage capacity");
  }
  double* design = (double*)datamunge_calloc(response_size * q, sizeof(double));
  if (!design) {
    datamunge_free(levels);
    return no_memory();
  }
  for (size_t i = 0; i < response_size; ++i) design[i * q + lower_bound(levels, q, visit[i])] = 1;
  datamunge_free(levels);
  const datamunge_status st = datamunge_stats_fit_mmrm(datamunge_cmat_f64_of(design, response_size, q), response,
                                                       response_size, subject, subject_size, visit, visit_size, options,
                                                       out);
  datamunge_free(design);
  return st;
}
