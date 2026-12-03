/** @file alopex.c
 *  @brief ALOPEX correlation-driven stochastic minimizer and its correlation trace (see alopex.h).
 */
#include <datamunge/algorithms/alopex.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_AlopexResult_free(datamunge_algorithms_AlopexResult* r) {
  if (!r) return;
  datamunge_free(r->best_parameters);
  datamunge_free(r->cost_history);
  datamunge_free(r->temperature_history);
  datamunge_free(r->parameter_history);
  memset(r, 0, sizeof *r);
}

static void* alloc_doubles(size_t count) { return datamunge_alloc((count ? count : 1) * sizeof(double)); }

datamunge_status datamunge_algorithms_alopex_minimize(datamunge_algorithms_AlopexCost cost, void* user, size_t dim,
                                                      const double* init, size_t init_size,
                                                      const datamunge_algorithms_AlopexParameters* params,
                                                      datamunge_algorithms_AlopexResult* r) {
  memset(r, 0, sizeof *r);
  if (init_size != dim) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alopex_minimize: init must have length dim");
  const size_t iters = params->iterations;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64* engine = datamunge_alloc(sizeof *engine);
  double* w = alloc_doubles(dim);
  double* prev_dw = alloc_doubles(dim);
  double* C = alloc_doubles(dim);
  double* dw = alloc_doubles(dim);
  r->best_parameters = alloc_doubles(dim);
  if (!engine || !w || !prev_dw || !C || !dw || !r->best_parameters) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "alopex_minimize: out of memory");
    goto done;
  }
  r->dim = dim;
  if (dim) {
    memcpy(w, init, dim * sizeof(double));
    memset(prev_dw, 0, dim * sizeof(double));
  }
  datamunge_random_MersenneTwister64_seed(engine, params->seed);
  datamunge_random_Source source = datamunge_random_source(mt_next, engine);

  double prev_cost = 0.0;
  st = cost(w, dim, user, &prev_cost);
  if (st != DATAMUNGE_OK) goto done;
  double prev_dE = 0.0;
  double T = params->temperature;
  if (dim) memcpy(r->best_parameters, w, dim * sizeof(double));
  r->best_cost = prev_cost;
  r->initial_cost = prev_cost;
  if (iters > (size_t)PTRDIFF_MAX / sizeof(double)) {
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
    goto done;
  }
  r->cost_history = alloc_doubles(iters);
  r->temperature_history = alloc_doubles(iters);
  if (!r->cost_history || !r->temperature_history) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "alopex_minimize: out of memory");
    goto done;
  }
  if (params->record_path) {
    if (iters > (size_t)PTRDIFF_MAX / (3 * sizeof(void*))) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
      goto done;
    }
    if (dim != 0 && iters > SIZE_MAX / sizeof(double) / dim) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "alopex_minimize: out of memory");
      goto done;
    }
    r->parameter_history = alloc_doubles(iters * dim);
    if (!r->parameter_history) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "alopex_minimize: out of memory");
      goto done;
    }
  }

  for (size_t n = 0; n < iters; ++n) {
    double auto_T = 0.0;
    for (size_t i = 0; i < dim; ++i) {
      C[i] = prev_dw[i] * prev_dE;
      auto_T += fabs(C[i]);
    }
    auto_T /= (double)(dim > 0 ? dim : 1);
    const double Teff = (params->temperature <= 0.0) ? (auto_T > 0 ? auto_T : 1.0) : T;

    for (size_t i = 0; i < dim; ++i) {
      const double p = 1.0 / (1.0 + exp(C[i] / (Teff + 1e-12)));
      double u = 0.0;
      datamunge_random_uniform01(&source, &u);
      dw[i] = (u < p) ? params->step : -params->step;
      w[i] += dw[i];
    }

    double c = 0.0;
    st = cost(w, dim, user, &c);
    if (st != DATAMUNGE_OK) goto done;
    prev_dE = c - prev_cost;
    prev_cost = c;
    if (dim) memcpy(prev_dw, dw, dim * sizeof(double));
    T *= params->cooling;

    if (c < r->best_cost) {
      r->best_cost = c;
      if (dim) memcpy(r->best_parameters, w, dim * sizeof(double));
    }
    r->cost_history[n] = c;
    r->temperature_history[n] = Teff;
    r->iterations = n + 1;
    if (params->record_path) {
      if (dim) memcpy(r->parameter_history + n * dim, w, dim * sizeof(double));
      r->path_rows = n + 1;
    }
  }

done:
  datamunge_free(engine);
  datamunge_free(w);
  datamunge_free(prev_dw);
  datamunge_free(C);
  datamunge_free(dw);
  if (st != DATAMUNGE_OK) datamunge_algorithms_AlopexResult_free(r);
  return st;
}

datamunge_status datamunge_algorithms_alopex_correlations(const double* const* path, size_t path_rows,
                                                          const double* cost_history, size_t cost_count,
                                                          double initial_cost, const double* init, size_t dim,
                                                          double* out) {
  if (path_rows == 0 && cost_count != 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alopex_correlations: run was made without record_path");
  if (path_rows > 1 && cost_count < path_rows - 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alopex_correlations: cost history shorter than the path");
  if (path_rows && dim) memset(out, 0, path_rows * dim * sizeof(double));
  for (size_t n = 1; n < path_rows; ++n) {
    const double* before = (n == 1) ? init : path[n - 2];
    const double cost_before = (n == 1) ? initial_cost : cost_history[n - 2];
    const double dE = cost_history[n - 1] - cost_before;
    for (size_t i = 0; i < dim; ++i) out[n * dim + i] = (path[n - 1][i] - before[i]) * dE;
  }
  return DATAMUNGE_OK;
}
