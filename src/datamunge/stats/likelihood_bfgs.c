/** @file likelihood_bfgs.c
 *  @brief Safeguarded BFGS maximization and shared inverse information updates. */
#include "likelihood_bfgs.h"

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <string.h>

static long double dot(const long double* a, const long double* b, size_t n) {
  long double s = 0.0L;
  for (size_t i = 0; i < n; ++i) s = s + a[i] * b[i];
  return s;
}

/* y = M x for a rows x cols row-major M (generic DenseMatrix<long double> loop). */
static void matvec(const long double* m, size_t rows, size_t cols, const long double* x, long double* y) {
  for (size_t i = 0; i < rows; ++i) {
    y[i] = 0;
    for (size_t j = 0; j < cols; ++j) y[i] += m[i * cols + j] * x[j];
  }
}

static void set_identity(long double* m, size_t d) {
  for (size_t i = 0; i < d * d; ++i) m[i] = 0;
  for (size_t i = 0; i < d; ++i) m[i * d + i] = 1;
}

long double datamunge_stats_likelihood_score_norm(const long double* x, size_t n) {
  long double result = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double a = fabsl(x[i]);
    result = result < a ? a : result;
  }
  return result;
}

/* Workspace: change, step (d each), projected (rows). */
static datamunge_status update_metric(long double* metric, size_t rows, size_t cols, const long double* old_beta,
                                      const long double* beta, const long double* old_score, const long double* score,
                                      size_t d, long double* change, long double* step, long double* projected) {
  for (size_t i = 0; i < d; ++i) {
    change[i] = old_score[i] - score[i];
    step[i] = beta[i] - old_beta[i];
  }
  const long double curvature = dot(change, step, d);
  if (!(curvature > 64 * LDBL_EPSILON * sqrtl(dot(change, change, d)) * sqrtl(dot(step, step, d))))
    return DATAMUNGE_OK;
  /* A metric with fewer than d rows was undefined behaviour in the C++ original; refuse it. */
  if (cols != d || rows < d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DenseMatrix::operator*(vector): x.size() != cols");
  matvec(metric, rows, cols, change, projected);
  const long double scale = 1 + dot(change, projected, d) / curvature;
  for (size_t j = 0; j < d; ++j)
    for (size_t k = 0; k <= j; ++k) {
      const long double increment =
          (step[j] / curvature) * (scale * step[k] - projected[k]) - projected[j] * (step[k] / curvature);
      metric[k * d + j] = metric[j * d + k] = metric[j * d + k] + increment;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_update_likelihood_metric(long double* metric, size_t rows, size_t cols,
                                                          const long double* old_beta, const long double* beta,
                                                          const long double* old_score, const long double* score,
                                                          size_t d) {
  long double* work = (long double*)datamunge_alloc((2 * d + rows) * sizeof(long double));
  if (!work) return datamunge_error(DATAMUNGE_NO_MEMORY, "likelihood metric update: out of memory");
  const datamunge_status s =
      update_metric(metric, rows, cols, old_beta, beta, old_score, score, d, work, work + d, work + 2 * d);
  datamunge_free(work);
  return s;
}

datamunge_status datamunge_stats_maximize_likelihood(long double* parameters, size_t d, size_t max_iterations,
                                                     long double tolerance,
                                                     const datamunge_stats_LikelihoodObjective* objective,
                                                     datamunge_stats_LikelihoodStatus* status_out) {
  long double* work = (long double*)datamunge_alloc((d * d + 7 * d) * sizeof(long double));
  if (!work) return datamunge_error(DATAMUNGE_NO_MEMORY, "likelihood maximization: out of memory");
  long double* metric = work;
  long double* score = metric + d * d;  /* current score */
  long double* next_score = score + d;  /* trial score */
  long double* direction = next_score + d;
  long double* trial = direction + d;
  long double* change = trial + d;
  long double* step_buf = change + d;
  long double* projected_buf = step_buf + d;
  long double value = 0, next_value = 0;
  int has_score = 1, next_has_score = 1;
  datamunge_status s = objective->evaluate(objective->user, parameters, d, 0, &value, score, &has_score);
  datamunge_stats_LikelihoodStatus status = DATAMUNGE_STATS_LIKELIHOOD_NUMERICAL_FAILURE;
  if (s != DATAMUNGE_OK) goto done;
  set_identity(metric, d);
  for (size_t iter = 0; has_score; ++iter) {
    const long double score_size = datamunge_stats_likelihood_score_norm(score, d);
    if (score_size <= tolerance) {
      status = DATAMUNGE_STATS_LIKELIHOOD_CONVERGED;
      break;
    }
    if (iter == max_iterations) {
      status = DATAMUNGE_STATS_LIKELIHOOD_ITERATION_LIMIT;
      break;
    }
    const long double av = fabsl(value);
    const long double rounding = 64 * LDBL_EPSILON * (1.0L < av ? av : 1.0L);
    int accepted = 0;
    for (int restart = 0; restart < 2 && !accepted; ++restart) {
      if (restart) set_identity(metric, d);
      matvec(metric, d, d, score, direction);
      const long double projected = dot(direction, score, d);
      if (!(projected > 0) || !isfinite(projected)) continue;
      const long double q = 3 / datamunge_stats_likelihood_score_norm(direction, d);
      long double step = q < 1.0L ? q : 1.0L;
      for (int attempt = 0; attempt < 72; ++attempt, step *= .5L) {
        int same = 1;
        for (size_t j = 0; j < d; ++j) {
          trial[j] = parameters[j];
          trial[j] += step * direction[j];
          same = same && trial[j] == parameters[j];
        }
        if (same) break;
        s = objective->evaluate(objective->user, trial, d, 1, &next_value, next_score, &next_has_score);
        if (s != DATAMUNGE_OK) goto done;
        if (!next_has_score || next_value - value < 1e-4L * step * projected - rounding ||
            (step * projected <= rounding && datamunge_stats_likelihood_score_norm(next_score, d) >= score_size))
          continue;
        s = update_metric(metric, d, d, parameters, trial, score, next_score, d, change, step_buf, projected_buf);
        if (s != DATAMUNGE_OK) goto done;
        s = objective->accept(objective->user);
        if (s != DATAMUNGE_OK) goto done;
        memcpy(parameters, trial, d * sizeof(long double));
        memcpy(score, next_score, d * sizeof(long double));
        value = next_value;
        has_score = next_has_score;
        accepted = 1;
        break;
      }
    }
    if (!accepted) break;
  }
  *status_out = status;
done:
  datamunge_free(work);
  return s;
}
