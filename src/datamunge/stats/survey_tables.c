/** @file survey_tables.c
 *  @brief Rao-Scott and Wald tests of independence for design-weighted two-way tables. */
#include <datamunge/stats/survey_tables.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Row-major dense matrix owned by this file. */
typedef struct {
  double* d;
  size_t r, c;
} Mat;

#define M(m, i, j) ((m).d[(i) * (m).c + (j)])

static int mat_new(Mat* m, size_t r, size_t c) {
  m->r = r;
  m->c = c;
  m->d = (double*)datamunge_calloc(r * c != 0 ? r * c : 1, sizeof(double));
  return m->d != NULL;
}

static void mat_free(Mat* m) {
  datamunge_free(m->d);
  m->d = NULL;
}

#define NOMEM() datamunge_error(DATAMUNGE_NO_MEMORY, "survey_table_test: out of memory")

static datamunge_status multiply(Mat a, Mat b, Mat* c) {
  if (!mat_new(c, a.r, b.c)) return NOMEM();
  for (size_t i = 0; i < a.r; ++i)
    for (size_t k = 0; k < a.c; ++k)
      for (size_t j = 0; j < b.c; ++j) M(*c, i, j) += M(a, i, k) * M(b, k, j);
  return DATAMUNGE_OK;
}

static datamunge_status transpose(Mat a, Mat* t) {
  if (!mat_new(t, a.c, a.r)) return NOMEM();
  for (size_t i = 0; i < a.r; ++i)
    for (size_t j = 0; j < a.c; ++j) M(*t, j, i) = M(a, i, j);
  return DATAMUNGE_OK;
}

/* Cholesky factor of a (into L, a.r x a.r); ok flag. */
static datamunge_status factor(Mat a, Mat* L, int* ok) {
  if (!mat_new(L, a.r, a.r)) return NOMEM();
  return datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a.d, a.r, a.c), datamunge_mat_f64_of(L->d, a.r, a.r), ok);
}

static datamunge_status solve(Mat a, Mat b, const char* what, Mat* x) {
  Mat L = {NULL, 0, 0};
  double *column = NULL, *s = NULL;
  int ok = 0;
  datamunge_status st = factor(a, &L, &ok);
  if (st != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", what);
    goto done;
  }
  column = (double*)datamunge_calloc(b.r ? b.r : 1, sizeof(double));
  s = (double*)datamunge_calloc(b.r ? b.r : 1, sizeof(double));
  if (!column || !s || !mat_new(x, b.r, b.c)) {
    st = NOMEM();
    goto done;
  }
  for (size_t j = 0; j < b.c; ++j) {
    for (size_t i = 0; i < b.r; ++i) column[i] = M(b, i, j);
    if ((st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L.d, a.r, a.r), 1,
                                                               datamunge_cvec_f64_of(column, b.r),
                                                               datamunge_vec_f64_of(s, b.r))) != DATAMUNGE_OK)
      goto done;
    for (size_t i = 0; i < b.r; ++i) M(*x, i, j) = s[i];
  }
done:
  mat_free(&L);
  datamunge_free(column);
  datamunge_free(s);
  return st;
}

static int descending(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return y < x ? -1 : x < y ? 1 : 0;
}

/* Cyclic Jacobi eigenvalues of a symmetric matrix (a is overwritten), sorted decreasing into e. */
static void symmetric_eigenvalues(Mat a, double* e) {
  const size_t n = a.r;
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0;
    for (size_t p = 0; p < n; ++p)
      for (size_t q = p + 1; q < n; ++q) off += M(a, p, q) * M(a, p, q);
    if (off < 1e-30) break;
    for (size_t p = 0; p < n; ++p)
      for (size_t q = p + 1; q < n; ++q) {
        if (M(a, p, q) == 0) continue;
        const double theta = (M(a, q, q) - M(a, p, p)) / (2 * M(a, p, q));
        const double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1));
        const double c = 1 / sqrt(t * t + 1), s = t * c;
        for (size_t k = 0; k < n; ++k) {
          const double akp = M(a, k, p), akq = M(a, k, q);
          M(a, k, p) = c * akp - s * akq;
          M(a, k, q) = s * akp + c * akq;
        }
        for (size_t k = 0; k < n; ++k) {
          const double apk = M(a, p, k), aqk = M(a, q, k);
          M(a, p, k) = c * apk - s * aqk;
          M(a, q, k) = s * apk + c * aqk;
        }
      }
  }
  for (size_t i = 0; i < n; ++i) e[i] = M(a, i, i);
  qsort(e, n, sizeof(double), descending);
}

static int ascending_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return x < y ? -1 : y < x ? 1 : 0;
}

/* Codes labels by their rank among the distinct observed labels. */
static datamunge_status dense(const size_t* x, size_t n, size_t* out, size_t* levels) {
  size_t* sorted = (size_t*)datamunge_calloc(n ? n : 1, sizeof(size_t));
  if (!sorted) return NOMEM();
  memcpy(sorted, x, n * sizeof(size_t));
  qsort(sorted, n, sizeof(size_t), ascending_size);
  size_t m = 0;
  for (size_t i = 0; i < n; ++i)
    if (m == 0 || sorted[m - 1] != sorted[i]) sorted[m++] = sorted[i];
  for (size_t i = 0; i < n; ++i) {
    size_t lo = 0, hi = m;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (sorted[mid] < x[i])
        lo = mid + 1;
      else
        hi = mid;
    }
    out[i] = lo;
  }
  *levels = m;
  datamunge_free(sorted);
  return DATAMUNGE_OK;
}

static datamunge_status upper(double x, double df1, double df2, double* out) {
  if (!(x > 0)) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  double cdf = 0;
  if (isinf(df2))
    DATAMUNGE_TRY(datamunge_random_chi_squared_cdf(x * df1, df1, &cdf));
  else
    DATAMUNGE_TRY(datamunge_random_f_cdf(x, df1, df2, &cdf));
  *out = 1 - cdf;
  return DATAMUNGE_OK;
}

void datamunge_stats_SurveyTableTests_clear(datamunge_stats_SurveyTableTests* t) {
  if (!t) return;
  datamunge_free(t->proportions);
  datamunge_free(t->design_effects);
  memset(t, 0, sizeof *t);
}

#define TRY_GO(expr)                              \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)
#define NEW(m, r, c)              \
  do {                            \
    if (!mat_new(&(m), (r), (c))) { \
      st = NOMEM();               \
      goto done;                  \
    }                             \
  } while (0)

datamunge_status datamunge_stats_survey_table_test(const datamunge_stats_SurveyDesign* design, const size_t* rows,
                                                   size_t rows_size, const size_t* cols, size_t cols_size,
                                                   datamunge_stats_SurveyTableTests* out) {
  memset(out, 0, sizeof *out);
  const size_t n = design->weight_count;
  if (rows_size != n || cols_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey_table_test: need a row and column category per unit");
  datamunge_status st = DATAMUNGE_OK;
  const double* w = design->weights;
  size_t* r = (size_t*)datamunge_calloc(n ? n : 1, sizeof(size_t));
  size_t* c = (size_t*)datamunge_calloc(n ? n : 1, sizeof(size_t));
  double *row_p = NULL, *col_p = NULL, *V = NULL, *VWd = NULL, *Y = NULL;
  Mat scores = {0}, X1 = {0}, X12 = {0}, X1t = {0}, X1tX1 = {0}, X1tX12 = {0}, coef = {0}, Cm = {0}, fitted = {0},
      iDC = {0}, CmT = {0}, denominator = {0}, iDCt = {0}, VM = {0}, ViDC = {0}, numerator = {0}, L = {0},
      delta = {0}, A = {0}, B = {0}, wscores = {0}, VW = {0}, Ym = {0}, sol = {0};
  if (!r || !c) {
    st = NOMEM();
    goto done;
  }
  size_t R = 0, C = 0;
  TRY_GO(dense(rows, n, r, &R));
  TRY_GO(dense(cols, n, c, &C));
  if (R < 2 || C < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "survey_table_test: need at least two observed categories in each variable");
    goto done;
  }
  out->rows = R;
  out->cols = C;
  TRY_GO(datamunge_stats_survey_degrees_of_freedom(design, NULL, 0, &out->design_df));
  if (!(out->design_df > 0)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey_table_test: the design has no degrees of freedom");
    goto done;
  }
  const size_t K = R * C, df = (R - 1) * (C - 1);
  double total = 0;
  out->proportions = (double*)datamunge_calloc(K, sizeof(double));
  row_p = (double*)datamunge_calloc(R, sizeof(double));
  col_p = (double*)datamunge_calloc(C, sizeof(double));
  Y = (double*)datamunge_calloc(df, sizeof(double));
  out->design_effects = (double*)datamunge_calloc(df, sizeof(double));
  if (!out->proportions || !row_p || !col_p || !Y || !out->design_effects) {
    st = NOMEM();
    goto done;
  }
  out->design_effect_count = df;
  double* prop = out->proportions;
  for (size_t i = 0; i < n; ++i) {
    prop[r[i] + R * c[i]] += w[i];
    total += w[i];
  }
  for (size_t k = 0; k < K; ++k) prop[k] /= total;
  for (size_t a = 0; a < R; ++a)
    for (size_t b = 0; b < C; ++b) {
      row_p[a] += prop[a + R * b];
      col_p[b] += prop[a + R * b];
    }
  const double nn = (double)n;
  for (size_t a = 0; a < R; ++a)
    for (size_t b = 0; b < C; ++b) {
      const double expected = nn * row_p[a] * col_p[b], observed = nn * prop[a + R * b];
      out->pearson += (observed - expected) * (observed - expected) / expected;
    }
  TRY_GO(upper(out->pearson / (double)df, (double)df, INFINITY, &out->naive_p_value));

  NEW(scores, n, K);
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < K; ++k) M(scores, i, k) = w[i] * ((r[i] + R * c[i] == k ? 1.0 : 0.0) - prop[k]) / total;
  TRY_GO(datamunge_stats_survey_score_covariance(design, datamunge_cmat_f64_of(scores.d, n, K), &V));
  VM.d = V;
  VM.r = VM.c = K;
  V = NULL;

  NEW(X1, K, R + C - 1);
  NEW(X12, K, df);
  for (size_t a = 0; a < R; ++a)
    for (size_t b = 0; b < C; ++b) {
      const size_t k = a + R * b;
      M(X1, k, 0) = 1;
      if (a > 0) M(X1, k, a) = 1;
      if (b > 0) M(X1, k, R - 1 + b) = 1;
      if (a > 0 && b > 0) M(X12, k, (a - 1) + (R - 1) * (b - 1)) = 1;
    }
  TRY_GO(transpose(X1, &X1t));
  TRY_GO(multiply(X1t, X1, &X1tX1));
  TRY_GO(multiply(X1t, X12, &X1tX12));
  TRY_GO(solve(X1tX1, X1tX12, "survey_table_test: singular main-effects design", &coef));
  NEW(Cm, K, df);
  memcpy(Cm.d, X12.d, K * df * sizeof(double));
  TRY_GO(multiply(X1, coef, &fitted));
  for (size_t k = 0; k < K; ++k)
    for (size_t j = 0; j < df; ++j) M(Cm, k, j) -= M(fitted, k, j);
  NEW(iDC, K, df);
  for (size_t k = 0; k < K; ++k)
    for (size_t j = 0; j < df; ++j) M(iDC, k, j) = prop[k] > 0 ? M(Cm, k, j) / prop[k] : 0.0;
  TRY_GO(transpose(Cm, &CmT));
  TRY_GO(multiply(CmT, iDC, &denominator));
  for (size_t a = 0; a < df; ++a)
    for (size_t b = 0; b < df; ++b) M(denominator, a, b) /= nn;
  TRY_GO(transpose(iDC, &iDCt));
  TRY_GO(multiply(VM, iDC, &ViDC));
  TRY_GO(multiply(iDCt, ViDC, &numerator));
  {
    int ok = 0;
    TRY_GO(factor(denominator, &L, &ok));
    if (!ok) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "survey_table_test: singular contrast matrix (empty cells)");
      goto done;
    }
  }
  TRY_GO(solve(denominator, numerator, "survey_table_test: singular contrast matrix (empty cells)", &delta));
  double trace = 0, trace2 = 0;
  for (size_t a = 0; a < df; ++a) {
    trace += M(delta, a, a);
    for (size_t b = 0; b < df; ++b) trace2 += M(delta, a, b) * M(delta, b, a);
  }
  NEW(A, df, df);
  NEW(B, df, df);
  for (size_t j = 0; j < df; ++j)
    for (size_t i = 0; i < df; ++i) {
      double s = M(numerator, i, j);
      for (size_t k = 0; k < i; ++k) s -= M(L, i, k) * M(A, k, j);
      M(A, i, j) = s / M(L, i, i);
    }
  for (size_t j = 0; j < df; ++j)
    for (size_t i = 0; i < df; ++i) {
      double s = M(A, j, i);
      for (size_t k = 0; k < i; ++k) s -= M(L, i, k) * M(B, k, j);
      M(B, i, j) = s / M(L, i, i);
    }
  symmetric_eigenvalues(B, out->design_effects);
  {
    const double dfd = (double)df;
    out->first_order.statistic = out->pearson / (trace / dfd);
    out->first_order.df1 = dfd;
    out->first_order.df2 = INFINITY;
    TRY_GO(upper(out->first_order.statistic / dfd, dfd, INFINITY, &out->first_order.p_value));
    const double d0 = trace * trace / trace2;
    out->second_order.statistic = out->pearson / trace;
    out->second_order.df1 = d0;
    out->second_order.df2 = d0 * out->design_df;
    TRY_GO(upper(out->second_order.statistic, d0, d0 * out->design_df, &out->second_order.p_value));

    NEW(wscores, n, df);
    for (size_t a = 1; a < R; ++a)
      for (size_t b = 1; b < C; ++b) {
        const size_t j = (a - 1) + (R - 1) * (b - 1);
        Y[j] = total * (prop[a + R * b] - row_p[a] * col_p[b]);
        for (size_t i = 0; i < n; ++i)
          M(wscores, i, j) = w[i] * ((r[i] == a && c[i] == b ? 1.0 : 0.0) - (r[i] == a ? col_p[b] : 0.0) -
                                     (c[i] == b ? row_p[a] : 0.0) + row_p[a] * col_p[b]);
      }
    TRY_GO(datamunge_stats_survey_score_covariance(design, datamunge_cmat_f64_of(wscores.d, n, df), &VWd));
    VW.d = VWd;
    VW.r = VW.c = df;
    VWd = NULL;
    NEW(Ym, df, 1);
    for (size_t j = 0; j < df; ++j) M(Ym, j, 0) = Y[j];
    TRY_GO(solve(VW, Ym, "survey_table_test: singular Wald covariance (too few PSUs for the table)", &sol));
    double W = 0;
    for (size_t j = 0; j < df; ++j) W += Y[j] * M(sol, j, 0);
    out->wald.statistic = W / dfd;
    out->wald.df1 = dfd;
    out->wald.df2 = out->design_df;
    TRY_GO(upper(out->wald.statistic, dfd, out->design_df, &out->wald.p_value));
    const double adjusted_df = out->design_df - dfd + 1;
    out->adjusted_wald.df1 = dfd;
    out->adjusted_wald.df2 = adjusted_df;
    if (adjusted_df > 0) {
      out->adjusted_wald.statistic = W * adjusted_df / (dfd * out->design_df);
      TRY_GO(upper(out->adjusted_wald.statistic, dfd, adjusted_df, &out->adjusted_wald.p_value));
    } else {
      out->adjusted_wald.statistic = NAN;
      out->adjusted_wald.p_value = NAN;
    }
  }
done:
  datamunge_free(r);
  datamunge_free(c);
  datamunge_free(row_p);
  datamunge_free(col_p);
  datamunge_free(V);
  datamunge_free(VWd);
  datamunge_free(Y);
  mat_free(&scores);
  mat_free(&X1);
  mat_free(&X12);
  mat_free(&X1t);
  mat_free(&X1tX1);
  mat_free(&X1tX12);
  mat_free(&coef);
  mat_free(&Cm);
  mat_free(&fitted);
  mat_free(&iDC);
  mat_free(&CmT);
  mat_free(&denominator);
  mat_free(&iDCt);
  mat_free(&VM);
  mat_free(&ViDC);
  mat_free(&numerator);
  mat_free(&L);
  mat_free(&delta);
  mat_free(&A);
  mat_free(&B);
  mat_free(&wscores);
  mat_free(&VW);
  mat_free(&Ym);
  mat_free(&sol);
  if (st != DATAMUNGE_OK) datamunge_stats_SurveyTableTests_clear(out);
  return st;
}
