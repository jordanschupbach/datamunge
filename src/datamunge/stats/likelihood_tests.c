/** @file likelihood_tests.c
 *  @brief Pseudo-inverse quadratic forms and chi-square tails for the three classical
 *         likelihood tests (see likelihood_tests.h).
 */
#include <datamunge/stats/likelihood_tests.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

static double cm(datamunge_cmat_f64 a, size_t i, size_t j) {
  return a.data[(ptrdiff_t)i * a.row_stride + (ptrdiff_t)j * a.col_stride];
}

static int all_finite(datamunge_cmat_f64 a) {
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j)
      if (!isfinite(cm(a, i, j))) return 0;
  return 1;
}

/** @brief Upper chi-square tail, clamped to [0, 1] (as std::clamp). */
static datamunge_status upper_tail(double statistic, size_t df, double* out) {
  double cdf = 0;
  datamunge_status st = datamunge_random_chi_squared_cdf(statistic, (double)df, &cdf);
  if (st != DATAMUNGE_OK) return st;
  const double v = 1 - cdf;
  const double t = v < 0.0 ? 0.0 : v;
  *out = 1.0 < t ? 1.0 : t;
  return DATAMUNGE_OK;
}

/** @brief x^T A^+ x and the numerical rank of the symmetric q x q matrix @p a. */
static datamunge_status pseudo_quadratic(const double* a, size_t q, const double* x, double* out, size_t* rank) {
  double* values = (double*)datamunge_alloc(q * sizeof(double));
  double* vectors = (double*)datamunge_alloc(q * q * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!values || !vectors) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  if ((st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(a, q, q), values,
                                                 datamunge_mat_f64_of(vectors, q, q))) != DATAMUNGE_OK)
    goto done;
  {
    const double top = 0.0 < values[0] ? values[0] : 0.0; /* std::max(0.0, front) */
    double s = 0;
    *rank = 0;
    for (size_t k = 0; k < q; ++k) {
      if (!(top > 0) || values[k] <= 1e-10 * top) continue;
      ++*rank;
      double projection = 0;
      for (size_t i = 0; i < q; ++i) projection += vectors[i * q + k] * x[i];
      s += projection * projection / values[k];
    }
    *out = s;
  }
done:
  datamunge_free(values);
  datamunge_free(vectors);
  return st;
}

datamunge_status datamunge_stats_wald_test(datamunge_cvec_f64 estimate, datamunge_cmat_f64 covariance,
                                           datamunge_cmat_f64 restrictions, const double* values, size_t nvalues,
                                           bool robust, datamunge_stats_RestrictionTestResult* out) {
  const size_t p = estimate.size, q = restrictions.rows;
  if (p == 0 || q == 0 || restrictions.cols != p || nvalues != q || covariance.rows != p || covariance.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "wald_test: need a fitted model, a q x p restriction matrix and q values");
  int finite = all_finite(restrictions) && all_finite(covariance);
  for (size_t k = 0; k < q && finite; ++k) finite = isfinite(values[k]);
  if (!finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "wald_test: restrictions, values and covariance must be finite");
  datamunge_status st = DATAMUNGE_OK;
  double* discrepancy = (double*)datamunge_alloc(q * sizeof(double));
  double* rv = (double*)datamunge_alloc(q * p * sizeof(double));
  double* middle = (double*)datamunge_alloc(q * q * sizeof(double));
  if (!discrepancy || !rv || !middle) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  memset(discrepancy, 0, q * sizeof(double));
  memset(rv, 0, q * p * sizeof(double));
  memset(middle, 0, q * q * sizeof(double));
  if ((st = datamunge_linalg_dense_matvec_f64(restrictions, estimate, datamunge_vec_f64_of(discrepancy, q))) !=
      DATAMUNGE_OK)
    goto done;
  for (size_t k = 0; k < q; ++k) discrepancy[k] -= values[k];
  {
    datamunge_cmat_f64 rt = restrictions; /* R^T as a strided view */
    rt.rows = restrictions.cols;
    rt.cols = restrictions.rows;
    rt.row_stride = restrictions.col_stride;
    rt.col_stride = restrictions.row_stride;
    if ((st = datamunge_linalg_dense_matmul_f64(restrictions, covariance, datamunge_mat_f64_of(rv, q, p))) !=
        DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_linalg_dense_matmul_f64(datamunge_cmat_f64_of(rv, q, p), rt,
                                                datamunge_mat_f64_of(middle, q, q))) != DATAMUNGE_OK)
      goto done;
  }
  for (size_t r = 0; r < q; ++r)
    for (size_t c = 0; c < r; ++c) middle[r * q + c] = middle[c * q + r] = .5 * (middle[r * q + c] + middle[c * q + r]);
  {
    datamunge_stats_RestrictionTestResult result = {0, 0, 0, NULL};
    if ((st = pseudo_quadratic(middle, q, discrepancy, &result.statistic, &result.rank)) != DATAMUNGE_OK) goto done;
    if (result.rank == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "wald_test: restrictions have rank zero");
      goto done;
    }
    if ((st = upper_tail(result.statistic, result.rank, &result.p_value)) != DATAMUNGE_OK) goto done;
    result.method = robust ? "Wald test (sandwich covariance)" : "Wald test (observed information)";
    *out = result;
  }
done:
  datamunge_free(discrepancy);
  datamunge_free(rv);
  datamunge_free(middle);
  return st;
}

datamunge_status datamunge_stats_score_test(size_t parameters, datamunge_cmat_f64 scores, size_t information_rows,
                                            datamunge_cmat_f64 covariance, size_t rank,
                                            datamunge_stats_RestrictionTestResult* out) {
  const size_t p = parameters;
  if (rank == 0 || rank > p || scores.cols != p || information_rows != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "score_test: rank must be in 1..p for an evaluated likelihood");
  if (!all_finite(covariance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "score_test: observed information is singular");
  if (covariance.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DenseMatrix::operator*(vector): x.size() != cols");
  /* Fewer covariance rows than parameters read past V u in the C++ original; reject them. */
  if (covariance.rows < p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "score_test: rank must be in 1..p for an evaluated likelihood");
  const size_t m = covariance.rows;
  double* u = (double*)datamunge_alloc((p + m) * sizeof(double));
  if (!u) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  double* ju = u + p;
  for (size_t j = 0; j < p + m; ++j) u[j] = 0.0;
  for (size_t i = 0; i < scores.rows; ++i)
    for (size_t j = 0; j < p; ++j) u[j] += cm(scores, i, j);
  datamunge_status st =
      datamunge_linalg_dense_matvec_f64(covariance, datamunge_cvec_f64_of(u, p), datamunge_vec_f64_of(ju, m));
  if (st == DATAMUNGE_OK) {
    datamunge_stats_RestrictionTestResult result = {0, 0, 0, NULL};
    for (size_t j = 0; j < p; ++j) result.statistic += u[j] * ju[j];
    result.statistic = 0.0 < result.statistic ? result.statistic : 0.0; /* std::max(0.0, .) */
    result.rank = rank;
    st = upper_tail(result.statistic, rank, &result.p_value);
    result.method = "Rao score test (observed information)";
    if (st == DATAMUNGE_OK) *out = result;
  }
  datamunge_free(u);
  return st;
}

datamunge_status datamunge_stats_likelihood_ratio_test(double full_log_likelihood, double restricted_log_likelihood,
                                                       size_t rank, datamunge_stats_RestrictionTestResult* out) {
  if (!isfinite(full_log_likelihood) || !isfinite(restricted_log_likelihood) || rank == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "likelihood_ratio_test: need finite log likelihoods and a positive rank");
  const double difference = full_log_likelihood - restricted_log_likelihood;
  if (difference < -1e-6 * (1 + fabs(full_log_likelihood)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "likelihood_ratio_test: restricted log likelihood exceeds the full one");
  datamunge_stats_RestrictionTestResult result = {0, 0, 0, NULL};
  const double two = 2 * difference;
  result.statistic = 0.0 < two ? two : 0.0;
  result.rank = rank;
  datamunge_status st = upper_tail(result.statistic, rank, &result.p_value);
  if (st != DATAMUNGE_OK) return st;
  result.method = "Likelihood-ratio test";
  *out = result;
  return DATAMUNGE_OK;
}
