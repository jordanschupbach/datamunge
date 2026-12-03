/** @file knockoffs.c
 *  @brief Gaussian knockoff construction, SDP diagonal and knockoff(+) selection (see
 *         knockoffs.h).
 */
#include <datamunge/stats/knockoffs.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Smallest eigenvalue below which a matrix is treated as not positive definite (R knockoff's 10 * 1e-9). */
static const double positive_definite_floor = 1e-8;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static double cm(datamunge_cmat_f64 a, size_t i, size_t j) {
  return a.data[(ptrdiff_t)i * a.row_stride + (ptrdiff_t)j * a.col_stride];
}

/** @brief Zeroed array of @p count doubles (at least one slot), or NULL. */
static double* zeros(size_t count) {
  double* p = (double*)datamunge_alloc((count ? count : 1) * sizeof(double));
  if (p)
    for (size_t i = 0; i < count; ++i) p[i] = 0.0;
  return p;
}

/** @brief Cholesky factor of the p x p row-major @p a into the zeroed @p L. */
static datamunge_status cholesky(const double* a, size_t p, double* L, int* ok) {
  for (size_t i = 0; i < p * p; ++i) L[i] = 0.0;
  return datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, p, p), datamunge_mat_f64_of(L, p, p), ok);
}

/** @brief Smallest eigenvalue of the symmetric p x p row-major @p a. */
static datamunge_status minimum_eigenvalue(const double* a, size_t p, double* out) {
  double* values = zeros(p);
  double* vectors = zeros(p * p);
  datamunge_status st = DATAMUNGE_OK;
  if (!values || !vectors)
    st = no_memory();
  else if ((st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(a, p, p), values,
                                                      datamunge_mat_f64_of(vectors, p, p))) == DATAMUNGE_OK)
    *out = values[p - 1];
  datamunge_free(values);
  datamunge_free(vectors);
  return st;
}

/** @brief 2G - diag(s) into @p gap. */
static void gap_matrix(const double* correlation, size_t p, const double* s, double* gap) {
  for (size_t i = 0; i < p * p; ++i) gap[i] = correlation[i] * 2.0;
  for (size_t j = 0; j < p; ++j) gap[j * p + j] -= s[j];
}

/** @brief Checks a finite, symmetric, positive definite square covariance. */
static datamunge_status check_covariance(datamunge_cmat_f64 covariance) {
  const size_t p = covariance.rows;
  int finite = 1;
  for (size_t i = 0; i < covariance.rows && finite; ++i)
    for (size_t j = 0; j < covariance.cols && finite; ++j) finite = isfinite(cm(covariance, i, j));
  if (p == 0 || covariance.cols != p || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: covariance must be a nonempty finite square matrix");
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < i; ++j) {
      const double a = fabs(cm(covariance, i, j)), b = fabs(cm(covariance, j, i));
      double m = 1.0; /* std::max({1, a, b}) */
      if (m < a) m = a;
      if (m < b) m = b;
      if (fabs(cm(covariance, i, j) - cm(covariance, j, i)) > 1e-10 * m)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: covariance must be symmetric");
    }
  double* L = zeros(p * p);
  if (!L) return no_memory();
  for (size_t i = 0; i < p * p; ++i) L[i] = 0.0;
  int ok = 0;
  datamunge_status st = datamunge_linalg_cholesky_f64(covariance, datamunge_mat_f64_of(L, p, p), &ok);
  datamunge_free(L);
  if (st != DATAMUNGE_OK) return st;
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: covariance must be positive definite");
  return DATAMUNGE_OK;
}

/** @brief Shrinks s by the first factor 1 - 10^(-8 + k) that leaves 2G - diag(s) positive
 *         definite (zero otherwise). */
static datamunge_status shrink_to_positive_definite(const double* correlation, size_t p, double* s) {
  double* trial = zeros(p);
  double* gap = zeros(p * p);
  datamunge_status st = DATAMUNGE_OK;
  if (!trial || !gap) {
    st = no_memory();
    goto done;
  }
  for (double eps = 1e-8; eps <= 1; eps *= 10) {
    for (size_t j = 0; j < p; ++j) {
      const double v = s[j] * (1 - eps);
      trial[j] = 0.0 < v ? v : 0.0; /* std::max(0.0, v) */
    }
    gap_matrix(correlation, p, trial, gap);
    double lambda = 0;
    if ((st = minimum_eigenvalue(gap, p, &lambda)) != DATAMUNGE_OK) goto done;
    if (lambda > positive_definite_floor) {
      memcpy(s, trial, p * sizeof(double));
      goto done;
    }
  }
  for (size_t j = 0; j < p; ++j) s[j] = 0.0;
done:
  datamunge_free(trial);
  datamunge_free(gap);
  return st;
}

/** @brief Workspace of the SDP solver. */
typedef struct Sdp {
  const double* correlation;
  size_t p;
  double* gap;
  double* L;
} Sdp;

/** @brief Log-barrier objective at @p v (feasible = 0 outside the domain). */
static datamunge_status barrier(Sdp* w, const double* v, double t, int* feasible, double* out) {
  const size_t p = w->p;
  *out = 0.0;
  *feasible = 1;
  for (size_t j = 0; j < p && *feasible; ++j) *feasible = v[j] > 0 && v[j] < 1;
  if (!*feasible) return DATAMUNGE_OK;
  gap_matrix(w->correlation, p, v, w->gap);
  int ok = 0;
  datamunge_status st = cholesky(w->gap, p, w->L, &ok);
  if (st != DATAMUNGE_OK) return st;
  if (!ok) {
    *feasible = 0;
    return DATAMUNGE_OK;
  }
  double value = 0;
  for (size_t j = 0; j < p; ++j) value += t * v[j] + 2 * log(w->L[j * p + j]) + log(v[j]) + log1p(-v[j]);
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Maximizes sum(s) over 0 <= s <= 1 with 2G - diag(s) PSD by a primal log-barrier
 *         Newton path; the path stops when the duality bound 3p/t is below 1e-10. */
static datamunge_status solve_sdp(const double* correlation, size_t p, double* s) {
  datamunge_status st = DATAMUNGE_OK;
  Sdp w = {correlation, p, zeros(p * p), zeros(p * p)};
  double* inverse = zeros(p * p);
  double* identity = zeros(p * p);
  double* gradient = zeros(p);
  double* hessian = zeros(p * p);
  double* hl = zeros(p * p);
  double* step = zeros(p);
  double* trial = zeros(p);
  if (!w.gap || !w.L || !inverse || !identity || !gradient || !hessian || !hl || !step || !trial) {
    st = no_memory();
    goto done;
  }
  {
    double lambda = 0;
    if ((st = minimum_eigenvalue(correlation, p, &lambda)) != DATAMUNGE_OK) goto done;
    const double twice = 2 * lambda;
    const double start = .5 * (twice < 1.0 ? twice : 1.0); /* .5 * std::min(1.0, 2 lambda) */
    for (size_t j = 0; j < p; ++j) s[j] = start;
  }
  for (size_t j = 0; j < p; ++j) identity[j * p + j] = 1.0;
  for (double t = 1; 3.0 * (double)p / t > 1e-10; t *= 8) {
    for (int iteration = 0; iteration < 200; ++iteration) {
      int ok = 0;
      gap_matrix(correlation, p, s, w.gap);
      if ((st = cholesky(w.gap, p, w.L, &ok)) != DATAMUNGE_OK) goto done;
      if (!ok) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "knockoffs: SDP iterate left the feasible region");
        goto done;
      }
      for (size_t i = 0; i < p * p; ++i) inverse[i] = 0.0;
      if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(
               datamunge_cmat_f64_of(w.L, p, p), ok, datamunge_cmat_f64_of(identity, p, p),
               datamunge_mat_f64_of(inverse, p, p))) != DATAMUNGE_OK)
        goto done;
      for (size_t i = 0; i < p; ++i) {
        gradient[i] = t - inverse[i * p + i] + 1 / s[i] - 1 / (1 - s[i]);
        for (size_t j = 0; j < p; ++j) hessian[i * p + j] = inverse[i * p + j] * inverse[i * p + j];
        hessian[i * p + i] += 1 / (s[i] * s[i]) + 1 / ((1 - s[i]) * (1 - s[i]));
      }
      if ((st = cholesky(hessian, p, hl, &ok)) != DATAMUNGE_OK) goto done;
      if (!ok) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "knockoffs: SDP Newton system is singular");
        goto done;
      }
      for (size_t j = 0; j < p; ++j) step[j] = 0.0;
      if ((st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(hl, p, p), ok,
                                                                  datamunge_cvec_f64_of(gradient, p),
                                                                  datamunge_vec_f64_of(step, p))) != DATAMUNGE_OK)
        goto done;
      double decrement = 0;
      for (size_t j = 0; j < p; ++j) decrement += gradient[j] * step[j];
      if (decrement / 2 < 1e-12) break;
      int feasible = 0;
      double current = 0;
      if ((st = barrier(&w, s, t, &feasible, &current)) != DATAMUNGE_OK) goto done;
      double length = 1;
      for (; length > 1e-14; length /= 2) {
        for (size_t j = 0; j < p; ++j) trial[j] = s[j] + length * step[j];
        double value = 0;
        if ((st = barrier(&w, trial, t, &feasible, &value)) != DATAMUNGE_OK) goto done;
        if (feasible && value >= current + .25 * length * decrement) break;
      }
      if (length <= 1e-14) break;
      memcpy(s, trial, p * sizeof(double));
    }
  }
done:
  datamunge_free(w.gap);
  datamunge_free(w.L);
  datamunge_free(inverse);
  datamunge_free(identity);
  datamunge_free(gradient);
  datamunge_free(hessian);
  datamunge_free(hl);
  datamunge_free(step);
  datamunge_free(trial);
  return st;
}

void datamunge_stats_GaussianKnockoffs_clear(datamunge_stats_GaussianKnockoffs* draw) {
  if (!draw) return;
  datamunge_free(draw->knockoffs);
  datamunge_free(draw->diagonal);
  datamunge_free(draw->conditional_covariance);
  memset(draw, 0, sizeof *draw);
}

void datamunge_stats_KnockoffFilterResult_clear(datamunge_stats_KnockoffFilterResult* result) {
  if (!result) return;
  datamunge_stats_GaussianKnockoffs_clear(&result->draw);
  datamunge_free(result->statistics);
  datamunge_free(result->selected);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_stats_knockoff_diagonal(datamunge_cmat_f64 covariance, datamunge_stats_KnockoffScale scale,
                                                   double* out) {
  datamunge_status st = check_covariance(covariance);
  if (st != DATAMUNGE_OK) return st;
  const size_t p = covariance.rows;
  double* correlation = zeros(p * p);
  if (!correlation) return no_memory();
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j)
      correlation[i * p + j] = cm(covariance, i, j) / sqrt(cm(covariance, i, i) * cm(covariance, j, j));
  if (scale == DATAMUNGE_STATS_KNOCKOFF_SCALE_EQUICORRELATED) {
    double lambda = 0;
    if ((st = minimum_eigenvalue(correlation, p, &lambda)) != DATAMUNGE_OK) goto done;
    const double twice = 2 * lambda;
    for (size_t j = 0; j < p; ++j) out[j] = twice < 1.0 ? twice : 1.0; /* std::min(1.0, .) */
  } else {
    if ((st = solve_sdp(correlation, p, out)) != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < p; ++j) { /* std::clamp(v, 0.0, 1.0) */
      const double v = out[j] < 0.0 ? 0.0 : out[j];
      out[j] = 1.0 < v ? 1.0 : v;
    }
  }
  if ((st = shrink_to_positive_definite(correlation, p, out)) != DATAMUNGE_OK) goto done;
  for (size_t j = 0; j < p; ++j) out[j] *= cm(covariance, j, j);
done:
  datamunge_free(correlation);
  return st;
}

datamunge_status datamunge_stats_gaussian_knockoffs(datamunge_cmat_f64 predictors, const double* mean, size_t nmean,
                                                    datamunge_cmat_f64 covariance,
                                                    const datamunge_stats_GaussianKnockoffOptions* options,
                                                    datamunge_stats_GaussianKnockoffs* out) {
  memset(out, 0, sizeof *out);
  const size_t n = predictors.rows, p = predictors.cols;
  int finite = 1;
  for (size_t j = 0; j < nmean && finite; ++j) finite = isfinite(mean[j]);
  if (p == 0 || nmean != p || covariance.rows != p || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: predictors, mean and covariance dimensions disagree");
  for (size_t i = 0; i < n && finite; ++i)
    for (size_t j = 0; j < p && finite; ++j) finite = isfinite(cm(predictors, i, j));
  if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: predictors must be finite");
  datamunge_status st = check_covariance(covariance);
  if (st != DATAMUNGE_OK) return st;

  double* L = zeros(p * p);
  double* d = zeros(p * p);
  double* inverse_d = zeros(p * p);
  double* values = zeros(p);
  double* vectors = zeros(p * p);
  double* root = zeros(p * p);
  double* centered = zeros(p);
  double* z = zeros(p);
  out->rows = n;
  out->cols = p;
  out->diagonal = zeros(p);
  out->conditional_covariance = zeros(p * p);
  out->knockoffs = (n && p > SIZE_MAX / sizeof(double) / n) ? NULL : zeros(n * p);
  if (!L || !d || !inverse_d || !values || !vectors || !root || !centered || !z || !out->diagonal ||
      !out->conditional_covariance || !out->knockoffs) {
    st = no_memory();
    goto done;
  }
  if (options->diagonal_size == 0) {
    if ((st = datamunge_stats_knockoff_diagonal(covariance, options->scale, out->diagonal)) != DATAMUNGE_OK) goto done;
  } else {
    int good = options->diagonal_size == p;
    for (size_t j = 0; j < options->diagonal_size && good; ++j)
      good = options->diagonal[j] >= 0 && isfinite(options->diagonal[j]);
    if (!good) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: diagonal must hold p finite nonnegative values");
      goto done;
    }
    memcpy(out->diagonal, options->diagonal, p * sizeof(double));
  }
  {
    const double* s = out->diagonal;
    /* Sigma^{-1} D, then the conditional covariance 2D - D Sigma^{-1} D. */
    int ok = 0;
    if ((st = datamunge_linalg_cholesky_f64(covariance, datamunge_mat_f64_of(L, p, p), &ok)) != DATAMUNGE_OK)
      goto done;
    for (size_t j = 0; j < p; ++j) d[j * p + j] = s[j];
    if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(datamunge_cmat_f64_of(L, p, p), ok,
                                                                       datamunge_cmat_f64_of(d, p, p),
                                                                       datamunge_mat_f64_of(inverse_d, p, p))) !=
        DATAMUNGE_OK)
      goto done;
    double* cc = out->conditional_covariance;
    for (size_t i = 0; i < p; ++i)
      for (size_t j = 0; j < p; ++j) cc[i * p + j] = (i == j ? 2 * s[i] : 0.0) - s[i] * inverse_d[i * p + j];
    for (size_t i = 0; i < p; ++i)
      for (size_t j = 0; j < i; ++j) {
        const double average = (cc[i * p + j] + cc[j * p + i]) / 2;
        cc[i * p + j] = cc[j * p + i] = average;
      }
    /* Symmetric square root C with C^T C equal to the conditional covariance. */
    if ((st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(cc, p, p), values,
                                                   datamunge_mat_f64_of(vectors, p, p))) != DATAMUNGE_OK)
      goto done;
    double scale = 0;
    for (size_t j = 0; j < p; ++j) {
      const double a = fabs(s[j]);
      scale = scale < a ? a : scale; /* std::max(scale, |s_j|) */
    }
    const double tolerance = 1e-9 * (1.0 < scale ? scale : 1.0);
    if (values[p - 1] < -tolerance) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: diagonal makes the conditional covariance indefinite");
      goto done;
    }
    for (size_t k = 0; k < p; ++k) {
      const double value = sqrt(0.0 < values[k] ? values[k] : 0.0); /* std::max(0.0, lambda) */
      for (size_t j = 0; j < p; ++j) root[k * p + j] = value * vectors[j * p + k];
    }
    datamunge_random_MersenneTwister64 engine;
    datamunge_random_MersenneTwister64_seed(&engine, options->seed);
    datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < p; ++j) {
        centered[j] = cm(predictors, i, j) - mean[j];
        if ((st = datamunge_random_normal(&rng, &z[j])) != DATAMUNGE_OK) goto done;
      }
      for (size_t j = 0; j < p; ++j) {
        double value = cm(predictors, i, j);
        for (size_t k = 0; k < p; ++k) value += -centered[k] * inverse_d[k * p + j] + z[k] * root[k * p + j];
        out->knockoffs[i * p + j] = value;
      }
    }
  }
done:
  datamunge_free(L);
  datamunge_free(d);
  datamunge_free(inverse_d);
  datamunge_free(values);
  datamunge_free(vectors);
  datamunge_free(root);
  datamunge_free(centered);
  datamunge_free(z);
  if (st != DATAMUNGE_OK) datamunge_stats_GaussianKnockoffs_clear(out);
  return st;
}

/** @brief Ascending order of finite doubles. */
static int compare_doubles(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

datamunge_status datamunge_stats_knockoff_threshold(const double* statistics, size_t n, double fdr, bool plus,
                                                    double* out) {
  int finite = fdr > 0 && fdr < 1;
  for (size_t j = 0; j < n && finite; ++j) finite = isfinite(statistics[j]);
  if (!finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: statistics must be finite and fdr in (0, 1)");
  double* candidates = (double*)datamunge_alloc((n + 1) * sizeof(double));
  if (!candidates) return no_memory();
  candidates[0] = 0;
  for (size_t j = 0; j < n; ++j) candidates[j + 1] = fabs(statistics[j]);
  qsort(candidates, n + 1, sizeof(double), compare_doubles); /* sorted values are unique */
  const double offset = plus ? 1 : 0;
  *out = INFINITY;
  for (size_t c = 0; c <= n; ++c) {
    const double t = candidates[c];
    size_t negative = 0, positive = 0;
    for (size_t j = 0; j < n; ++j) {
      negative += statistics[j] <= -t;
      positive += statistics[j] >= t;
    }
    const double pos = (double)positive;
    if ((offset + (double)negative) / (1 < pos ? pos : 1) <= fdr) {
      *out = t;
      break;
    }
  }
  datamunge_free(candidates);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_knockoff_filter(datamunge_cmat_f64 predictors, const double* response,
                                                 size_t nresponse, const double* mean, size_t nmean,
                                                 datamunge_cmat_f64 covariance,
                                                 datamunge_stats_KnockoffStatistic statistic, void* userdata,
                                                 const datamunge_stats_KnockoffFilterOptions* options,
                                                 datamunge_stats_KnockoffFilterResult* out) {
  memset(out, 0, sizeof *out);
  int finite = 1;
  for (size_t i = 0; i < nresponse && finite; ++i) finite = isfinite(response[i]);
  if (!statistic || nresponse != predictors.rows || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: statistic is empty or response is invalid");
  if (!(options->fdr > 0 && options->fdr < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knockoffs: fdr must lie in (0, 1)");
  datamunge_status st =
      datamunge_stats_gaussian_knockoffs(predictors, mean, nmean, covariance, &options->knockoffs, &out->draw);
  if (st != DATAMUNGE_OK) return st;
  const size_t p = predictors.cols, n = predictors.rows;
  out->statistics = zeros(p);
  out->selected = (size_t*)datamunge_alloc(p * sizeof(size_t));
  if (!out->statistics || !out->selected) {
    st = no_memory();
    goto done;
  }
  if ((st = statistic(predictors, datamunge_cmat_f64_of(out->draw.knockoffs, n, p), response, n, out->statistics,
                      userdata)) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_stats_knockoff_threshold(out->statistics, p, options->fdr, options->plus, &out->threshold)) !=
      DATAMUNGE_OK)
    goto done;
  for (size_t j = 0; j < p; ++j)
    if (out->statistics[j] >= out->threshold) out->selected[out->selected_count++] = j;
done:
  if (st != DATAMUNGE_OK) datamunge_stats_KnockoffFilterResult_clear(out);
  return st;
}
