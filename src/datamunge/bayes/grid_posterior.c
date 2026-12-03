/** @file grid_posterior.c
 *  @brief Midpoint-rule tensor-grid posterior quadrature (grid_posterior.h). */
#include <datamunge/bayes/grid_posterior.h>

#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

void datamunge_bayes_GridPosterior_free(datamunge_bayes_GridPosterior* posterior) {
  if (!posterior) return;
  datamunge_free(posterior->mean);
  datamunge_free(posterior->sd);
  datamunge_free(posterior->covariance);
  datamunge_free(posterior->marginal_grid);
  datamunge_free(posterior->marginal_density);
  datamunge_free(posterior->joint_density);
  memset(posterior, 0, sizeof *posterior);
}

datamunge_status datamunge_bayes_grid_posterior(const datamunge_optim_ArbitraryFunction* log_density,
                                                const double* lower, size_t lower_size, const double* upper,
                                                size_t upper_size, size_t points, datamunge_bayes_GridPosterior* out) {
  const size_t d = lower_size;
  datamunge_bayes_GridPosterior r;
  datamunge_status status = DATAMUNGE_OK;
  double cells = 1.0, volume = 1.0, top = -INFINITY, z = 0.0, edge = 0.0;
  double *h = NULL, *values = NULL, *theta = NULL, *m1 = NULL, *m2 = NULL;
  size_t *idx = NULL, total, i, j, c;

  memset(&r, 0, sizeof r);
  if (d == 0 || upper_size != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid_posterior: lower and upper must match and be non-empty");
  if (points < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid_posterior: need at least 3 points per coordinate");
  for (j = 0; j < d; ++j) {
    if (!(upper[j] > lower[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid_posterior: upper must exceed lower");
    cells *= (double)points;
  }
  if (cells > 5e7) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid_posterior: grid has more than 5e7 cells");
  total = (size_t)cells;
  /* d <= 25 and points <= 5e7 here (3^d <= 5e7), so the products below cannot overflow. */

  r.dim = d;
  r.points = points;
  h = (double*)datamunge_calloc(d, sizeof(double));
  values = (double*)datamunge_calloc(total, sizeof(double));
  theta = (double*)datamunge_calloc(d, sizeof(double));
  m1 = (double*)datamunge_calloc(d, sizeof(double));
  m2 = (double*)datamunge_calloc(d * d, sizeof(double));
  idx = (size_t*)datamunge_calloc(d, sizeof(size_t));
  r.mean = (double*)datamunge_calloc(d, sizeof(double));
  r.sd = (double*)datamunge_calloc(d, sizeof(double));
  r.covariance = (double*)datamunge_calloc(d * d, sizeof(double));
  r.marginal_grid = (double*)datamunge_calloc(d * points, sizeof(double));
  r.marginal_density = (double*)datamunge_calloc(d * points, sizeof(double));
  if (d >= 2) r.joint_density = (double*)datamunge_calloc(points * points, sizeof(double));
  if (!h || !values || !theta || !m1 || !m2 || !idx || !r.mean || !r.sd || !r.covariance || !r.marginal_grid ||
      !r.marginal_density || (d >= 2 && !r.joint_density)) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "grid_posterior: out of memory");
    goto done;
  }

  for (j = 0; j < d; ++j) {
    h[j] = (upper[j] - lower[j]) / (double)points;
    volume *= h[j];
    for (i = 0; i < points; ++i) r.marginal_grid[j * points + i] = lower[j] + ((double)i + 0.5) * h[j];
  }

  /* Pass 1: log density at every cell centre (index digits = per-coordinate cell numbers). */
  for (c = 0; c < total; ++c) {
    for (j = 0; j < d; ++j) theta[j] = r.marginal_grid[j * points + idx[j]];
    if ((status = log_density->evaluate(log_density->self, theta, d, &values[c])) != DATAMUNGE_OK) goto done;
    if (values[c] > top) top = values[c];
    for (j = 0; j < d && ++idx[j] == points; ++j) idx[j] = 0;
  }
  if (!isfinite(top)) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid_posterior: log density is not finite anywhere on the grid");
    goto done;
  }

  /* Pass 2: weighted moments and marginals. */
  memset(idx, 0, d * sizeof(size_t));
  for (c = 0; c < total; ++c) {
    const double w = exp(values[c] - top);
    int on_edge = 0;
    z += w;
    for (j = 0; j < d; ++j) {
      theta[j] = r.marginal_grid[j * points + idx[j]];
      on_edge = on_edge || idx[j] == 0 || idx[j] + 1 == points;
      r.marginal_density[j * points + idx[j]] += w;
    }
    if (d >= 2) r.joint_density[idx[0] * points + idx[1]] += w;
    if (on_edge) edge += w;
    for (i = 0; i < d; ++i) {
      m1[i] += w * theta[i];
      for (j = 0; j < d; ++j) m2[i * d + j] += w * theta[i] * theta[j];
    }
    for (j = 0; j < d && ++idx[j] == points; ++j) idx[j] = 0;
  }
  r.log_evidence = top + log(z * volume);
  r.edge_mass = edge / z;
  for (i = 0; i < d; ++i) r.mean[i] = m1[i] / z;
  for (i = 0; i < d; ++i)
    for (j = 0; j < d; ++j) r.covariance[i * d + j] = m2[i * d + j] / z - r.mean[i] * r.mean[j];
  for (i = 0; i < d; ++i) {
    const double v = r.covariance[i * d + i];
    r.sd[i] = sqrt(0.0 < v ? v : 0.0); /* std::max(0.0, v) */
  }
  for (j = 0; j < d; ++j)
    for (i = 0; i < points; ++i) r.marginal_density[j * points + i] /= z * h[j];
  if (d >= 2)
    for (i = 0; i < points * points; ++i) r.joint_density[i] /= z * h[0] * h[1];

done:
  datamunge_free(h);
  datamunge_free(values);
  datamunge_free(theta);
  datamunge_free(m1);
  datamunge_free(m2);
  datamunge_free(idx);
  if (status == DATAMUNGE_OK) *out = r;
  else datamunge_bayes_GridPosterior_free(&r);
  return status;
}
