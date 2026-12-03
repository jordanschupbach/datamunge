/** @file hotelling_test.c
 *  @brief Stable covariance-weighted multivariate mean comparisons. */
#include <datamunge/stats/hotelling_test.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/test_common.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Hotelling T-squared: out of memory");
}

static datamunge_status check_sample(datamunge_cmat_f64 input, const double* target, size_t target_size) {
  int ok = input.rows >= 2 && input.cols != 0 && (target_size == 0 || target_size == input.cols);
  for (size_t i = 0; ok && i < input.rows; ++i)
    for (size_t j = 0; ok && j < input.cols; ++j)
      if (!isfinite(AT(input, i, j))) ok = 0;
  for (size_t j = 0; ok && j < target_size; ++j)
    if (!isfinite(target[j])) ok = 0;
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hotelling T-squared: invalid sample or null vector");
  return DATAMUNGE_OK;
}

/* Centered sample (rows x cols, row-major long double), reference and offset vectors. */
typedef struct {
  long double* centered;
  long double* reference;
  long double* offset;
  long double* other;
  size_t rows, cols;
} Work;

static void work_free(Work* w) {
  datamunge_free(w->centered);
  datamunge_free(w->reference);
  datamunge_free(w->offset);
  datamunge_free(w->other);
}

static datamunge_status workspace(Work* w, size_t rows, size_t cols, size_t covariance_df) {
  memset(w, 0, sizeof *w);
  if (covariance_df < cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hotelling T-squared: insufficient covariance degrees of freedom");
  if (rows > ((size_t)PTRDIFF_MAX / sizeof(long double)) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hotelling T-squared: centered matrix exceeds storage capacity");
  w->rows = rows;
  w->cols = cols;
  w->centered = (long double*)datamunge_calloc(rows * cols, sizeof(long double));
  w->reference = (long double*)datamunge_calloc(cols, sizeof(long double));
  w->offset = (long double*)datamunge_calloc(cols, sizeof(long double));
  w->other = (long double*)datamunge_calloc(cols, sizeof(long double));
  if (!w->centered || !w->reference || !w->offset || !w->other) {
    work_free(w);
    return no_memory();
  }
  return DATAMUNGE_OK;
}

/* Deviations of one block from its first observation (b absent: a single sample; paired: a - b). */
typedef enum { DEV_ONE, DEV_PAIRED, DEV_SINGLE } DevKind;

static long double deviation(DevKind kind, datamunge_cmat_f64 a, datamunge_cmat_f64 b, const long double* reference,
                             size_t i, size_t j) {
  switch (kind) {
    case DEV_ONE: return AT(a, i, j) - reference[j];
    case DEV_PAIRED:
      return ((long double)AT(a, i, j) - AT(a, 0, j)) - ((long double)AT(b, i, j) - AT(b, 0, j));
    default: return (long double)AT(a, i, j) - AT(a, 0, j);
  }
}

/* Centers rows first..first+count-1 and writes the mean offset. */
static void center(Work* w, size_t first, size_t count, DevKind kind, datamunge_cmat_f64 a, datamunge_cmat_f64 b,
                   long double* offset) {
  const size_t p = w->cols;
  for (size_t j = 0; j < p; ++j) {
    offset[j] = 0;
    for (size_t i = 0; i < count; ++i) {
      w->centered[(first + i) * p + j] = deviation(kind, a, b, w->reference, i, j);
      offset[j] += w->centered[(first + i) * p + j];
    }
    offset[j] /= count;
    for (size_t i = 0; i < count; ++i) w->centered[(first + i) * p + j] -= offset[j];
  }
}

static double statistic(long double value) { return value > DBL_MAX ? (double)INFINITY : (double)value; }

static datamunge_status compare(Work* w, const double* null_difference, size_t null_size, size_t covariance_df,
                                long double effective_n, datamunge_stats_HotellingTestResult* out,
                                double* mean_difference) {
  const size_t p = w->cols, n = w->rows, den_df = covariance_df - p + 1;
  long double* difference = (long double*)datamunge_calloc(p, sizeof(long double));
  long double* U = (long double*)datamunge_calloc(n * p, sizeof(long double));
  long double* s = (long double*)datamunge_calloc(p, sizeof(long double));
  long double* V = (long double*)datamunge_calloc(p * p, sizeof(long double));
  datamunge_status st = DATAMUNGE_OK;
  if (!difference || !U || !s || !V) {
    st = no_memory();
    goto done;
  }
  out->t_squared = 0;
  out->f_statistic = 0;
  out->df_numerator = p;
  out->df_denominator = den_df;
  out->p_value = 0;
  for (size_t j = 0; j < p; ++j) mean_difference[j] = 0;
  for (size_t j = 0; j < p; ++j) {
    const long double estimate = w->reference[j] + w->offset[j];
    if (!isfinite(estimate) || fabsl(estimate) > DBL_MAX) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "Hotelling T-squared: mean difference exceeds the finite reporting range");
      goto done;
    }
    mean_difference[j] = (double)estimate;
    long double scale = 0;
    for (size_t i = 0; i < n; ++i) {
      const long double a = fabsl(w->centered[i * p + j]);
      scale = scale < a ? a : scale;
    }
    if (scale == 0) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Hotelling T-squared: covariance has a constant coordinate");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) w->centered[i * p + j] /= scale;
    const double target = null_size == 0 ? 0.0 : null_difference[j];
    difference[j] = ((w->reference[j] - target) + w->offset[j]) / scale;
  }
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(w->centered, n, p), 0.0L, 60, datamunge_mat_ld_of(U, n, p), s,
                               datamunge_mat_ld_of(V, p, p), &info);
  if (st != DATAMUNGE_OK) goto done;
  const double tolerance = (double)(n < p ? p : n) * DBL_EPSILON;
  if (!info.converged) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Hotelling T-squared: centered sample factorization failed");
    goto done;
  }
  if (datamunge_linalg_SVDDecomposition_rank_ld(s, p, n, p, (long double)tolerance) != p) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Hotelling T-squared: singular sample covariance");
    goto done;
  }
  long double quadratic = 0;
  for (size_t k = 0; k < p; ++k) {
    long double projection = 0;
    for (size_t j = 0; j < p; ++j) projection += V[j * p + k] * difference[j];
    const long double standardized = projection / s[k];
    quadratic += standardized * standardized;
  }
  const long double t_squared = (effective_n * covariance_df) * quadratic;
  const long double f = (effective_n * den_df / p) * quadratic;
  out->t_squared = statistic(t_squared);
  out->f_statistic = statistic(f);
  st = datamunge_stats_detail_f_test_survival(out->f_statistic, (double)p, (double)den_df, &out->p_value);
done:
  datamunge_free(difference);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  return st;
}

datamunge_status datamunge_stats_hotelling_t2_one_sample(datamunge_cmat_f64 observations, const double* null_mean,
                                                         size_t null_size, datamunge_stats_HotellingTestResult* out,
                                                         double* mean_difference) {
  DATAMUNGE_TRY(check_sample(observations, null_mean, null_size));
  const size_t n = observations.rows, p = observations.cols;
  Work w;
  DATAMUNGE_TRY(workspace(&w, n, p, n - 1));
  for (size_t j = 0; j < p; ++j) w.reference[j] = AT(observations, 0, j);
  center(&w, 0, n, DEV_ONE, observations, observations, w.offset);
  const datamunge_status st = compare(&w, null_mean, null_size, n - 1, (long double)n, out, mean_difference);
  work_free(&w);
  return st;
}

datamunge_status datamunge_stats_hotelling_t2_paired(datamunge_cmat_f64 first, datamunge_cmat_f64 second,
                                                     const double* null_difference, size_t null_size,
                                                     datamunge_stats_HotellingTestResult* out, double* mean_difference) {
  DATAMUNGE_TRY(check_sample(first, null_difference, null_size));
  DATAMUNGE_TRY(check_sample(second, null_difference, null_size));
  const size_t n = first.rows, p = first.cols;
  if (second.rows != n || second.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hotelling T-squared: incompatible paired samples");
  Work w;
  DATAMUNGE_TRY(workspace(&w, n, p, n - 1));
  for (size_t j = 0; j < p; ++j) w.reference[j] = (long double)AT(first, 0, j) - AT(second, 0, j);
  center(&w, 0, n, DEV_PAIRED, first, second, w.offset);
  const datamunge_status st = compare(&w, null_difference, null_size, n - 1, (long double)n, out, mean_difference);
  work_free(&w);
  return st;
}

datamunge_status datamunge_stats_hotelling_t2_two_sample(datamunge_cmat_f64 first, datamunge_cmat_f64 second,
                                                         const double* null_difference, size_t null_size,
                                                         datamunge_stats_HotellingTestResult* out,
                                                         double* mean_difference) {
  DATAMUNGE_TRY(check_sample(first, null_difference, null_size));
  DATAMUNGE_TRY(check_sample(second, null_difference, null_size));
  const size_t n1 = first.rows, n2 = second.rows, p = first.cols;
  if (second.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hotelling T-squared: incompatible independent samples");
  if (n1 > SIZE_MAX - n2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hotelling T-squared: total sample size exceeds the index range");
  const size_t n = n1 + n2;
  Work w;
  DATAMUNGE_TRY(workspace(&w, n, p, n - 2));
  for (size_t j = 0; j < p; ++j) w.reference[j] = (long double)AT(first, 0, j) - AT(second, 0, j);
  center(&w, 0, n1, DEV_SINGLE, first, first, w.offset);
  center(&w, n1, n2, DEV_SINGLE, second, second, w.other);
  for (size_t j = 0; j < p; ++j) w.offset[j] -= w.other[j];
  const long double effective_n = (long double)n1 * n2 / n;
  const datamunge_status st = compare(&w, null_difference, null_size, n - 2, effective_n, out, mean_difference);
  work_free(&w);
  return st;
}
