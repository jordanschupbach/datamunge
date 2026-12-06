/** @file sem.c
 *  @brief Fitting and inference for linear Gaussian structural equations. */
#include <datamunge/causal/sem.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/least_squares.h>
#include <datamunge/random/random.h>
#include <math.h>

/** @brief Optional fixed value indexed by node. */
typedef struct FixedNode {
  bool active;   /**< Whether the node is intervened on. */
  double value;  /**< The replacement value. */
} FixedNode;

/** @brief Reports an SEM allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "SEM: out of memory");
}

/** @brief Checks that model views match the number of graph nodes. */
static bool model_valid(const datamunge_causal_LinearSEM* model) {
  if (!model) return false;
  const size_t n = datamunge_causal_DAG_size(model->graph);
  return model->coefficients.rows == n && model->coefficients.cols == n && model->intercepts.size == n &&
         model->residual_variances.size == n &&
         (!n || (model->coefficients.data && model->intercepts.data && model->residual_variances.data));
}

/** @brief Validates and indexes a sparse intervention list. */
static datamunge_status fixed_nodes(size_t n, const datamunge_causal_SEMIntervention* fixed, size_t count,
                                    FixedNode** out) {
  if (count > n || (count && !fixed))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM interventions must specify distinct nodes and finite values");
  FixedNode* nodes = datamunge_calloc(n, sizeof(*nodes));
  if (!nodes) return no_memory();
  for (size_t i = 0; i < count; ++i) {
    const size_t v = fixed[i].node;
    if (v >= n || nodes[v].active || !isfinite(fixed[i].value)) {
      datamunge_free(nodes);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM interventions must specify distinct nodes and finite values");
    }
    nodes[v] = (FixedNode){true, fixed[i].value};
  }
  *out = nodes;
  return DATAMUNGE_OK;
}

/** @brief Computes a node's linear equation without its disturbance. */
static double equation(const datamunge_causal_LinearSEM* model, size_t node, datamunge_cvec_f64 values) {
  double result = datamunge_cvec_f64_get(model->intercepts, node);
  const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(model->graph, node);
  for (size_t j = 0; j < parents.size; ++j) {
    const size_t p = parents.data[j];
    result += datamunge_cmat_f64_get(model->coefficients, node, p) * datamunge_cvec_f64_get(values, p);
  }
  return result;
}

/** @brief Fits the intercept, slopes and residual variance of a single node. */
static datamunge_status fit_equation(datamunge_cmat_f64 data, size_t node, datamunge_cvec_sz parents,
    datamunge_mat_f64 coefficients, datamunge_vec_f64 intercepts, datamunge_vec_f64 variances) {
  const size_t width = parents.size + 1, rows = data.rows;
  if (rows <= width) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM equations require residual degrees of freedom");
  if (width > SIZE_MAX / sizeof(double)) return no_memory();
  double* design = datamunge_calloc(rows, width * sizeof(double));
  double* work = datamunge_calloc(rows, 3 * sizeof(double));
  if (!design || !work) {
    datamunge_free(work);
    datamunge_free(design);
    return no_memory();
  }
  double* fitted = work + rows, *residuals = fitted + rows;
  for (size_t i = 0; i < rows; ++i) {
    work[i] = datamunge_cmat_f64_get(data, i, node);
    design[i * width] = 1.0;
    for (size_t j = 0; j < parents.size; ++j)
      design[i * width + j + 1] = datamunge_cmat_f64_get(data, i, parents.data[j]);
  }
  double norm;
  size_t rank;
  datamunge_status status = datamunge_linalg_least_squares_f64(datamunge_cmat_f64_of(design, rows, width),
      datamunge_cvec_f64_of(work, rows), DATAMUNGE_LINALG_LEAST_SQUARES_SVD, fitted, residuals, &norm, &rank);
  if (status == DATAMUNGE_OK && rank != width)
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Rank-deficient SEM equation");
  if (status == DATAMUNGE_OK) {
    *datamunge_vec_f64_at(intercepts, node) = fitted[0];
    for (size_t j = 0; j < parents.size; ++j) *datamunge_mat_f64_at(coefficients, node, parents.data[j]) = fitted[j + 1];
    *datamunge_vec_f64_at(variances, node) = norm * norm / (double)rows;
  }
  datamunge_free(work);
  datamunge_free(design);
  return status;
}

datamunge_status datamunge_causal_fit_linear_sem(const datamunge_causal_DAG* graph,
    datamunge_cmat_f64 data, datamunge_mat_f64 coefficients, datamunge_vec_f64 intercepts, datamunge_vec_f64 variances) {
  const size_t n = datamunge_causal_DAG_size(graph);
  if (data.cols != n || data.rows == 0 || (n && !data.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM data must have one column per node and at least one row");
  for (size_t i = 0; i < data.rows; ++i)
    for (size_t j = 0; j < n; ++j)
      if (!isfinite(datamunge_cmat_f64_get(data, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal model: nonfinite matrix entry");
  if (coefficients.rows != n || coefficients.cols != n || intercepts.size != n || variances.size != n ||
      (n && (!coefficients.data || !intercepts.data || !variances.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM: parameter output dimensions do not match the graph");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      *datamunge_mat_f64_at(coefficients, i, j) = 0.0;
  const datamunge_cvec_sz order = datamunge_causal_DAG_order(graph);
  for (size_t i = 0; i < n; ++i) {
    const size_t node = order.data[i];
    DATAMUNGE_TRY(fit_equation(data, node, datamunge_causal_DAG_parents(graph, node),
                              coefficients, intercepts, variances));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_LinearSEM_moments(const datamunge_causal_LinearSEM* model,
    const datamunge_causal_SEMIntervention* fixed, size_t n_fixed, datamunge_vec_f64 mean, datamunge_mat_f64 covariance) {
  if (!model_valid(model)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM: invalid model");
  const size_t n = datamunge_causal_DAG_size(model->graph);
  if (mean.size != n || covariance.rows != n || covariance.cols != n || (n && (!mean.data || !covariance.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM: moment output dimensions do not match the graph");
  FixedNode* nodes = NULL;
  DATAMUNGE_TRY(fixed_nodes(n, fixed, n_fixed, &nodes));

  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      *datamunge_mat_f64_at(covariance, i, j) = 0.0;
  const datamunge_cvec_sz order = datamunge_causal_DAG_order(model->graph);
  const datamunge_cvec_f64 means = {mean.data, n, mean.stride};
  for (size_t i = 0; i < n; ++i) {
    const size_t u = order.data[i];
    if (nodes[u].active) {
      *datamunge_vec_f64_at(mean, u) = nodes[u].value;
      continue;
    }
    *datamunge_vec_f64_at(mean, u) = equation(model, u, means);
    const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(model->graph, u);
    for (size_t j = 0; j < i; ++j) {
      const size_t v = order.data[j];
      double cross = 0.0;
      for (size_t k = 0; k < parents.size; ++k) {
        const size_t p = parents.data[k];
        cross += datamunge_cmat_f64_get(model->coefficients, u, p) * *datamunge_mat_f64_at(covariance, p, v);
      }
      *datamunge_mat_f64_at(covariance, u, v) = *datamunge_mat_f64_at(covariance, v, u) = cross;
    }
    double variance = datamunge_cvec_f64_get(model->residual_variances, u);
    for (size_t k = 0; k < parents.size; ++k) {
      const size_t p = parents.data[k];
      variance += datamunge_cmat_f64_get(model->coefficients, u, p) * *datamunge_mat_f64_at(covariance, u, p);
    }
    *datamunge_mat_f64_at(covariance, u, u) = variance;
  }
  datamunge_free(nodes);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_LinearSEM_sample_from(const datamunge_causal_LinearSEM* model,
    datamunge_causal_SEMNormal normal, void* userdata, const datamunge_causal_SEMIntervention* fixed,
    size_t n_fixed, datamunge_mat_f64 draws) {
  if (!model_valid(model) || !normal) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM: invalid model or draw source");
  const size_t n = datamunge_causal_DAG_size(model->graph);
  if (draws.cols != n || (draws.rows && n && !draws.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM: draw output dimensions do not match the graph");
  FixedNode* nodes = NULL;
  DATAMUNGE_TRY(fixed_nodes(n, fixed, n_fixed, &nodes));
  if (!n || !draws.rows) {
    datamunge_free(nodes);
    return DATAMUNGE_OK;
  }
  double* sd = datamunge_calloc(n, sizeof(*sd));
  if (!sd) {
    datamunge_free(nodes);
    return no_memory();
  }
  const datamunge_cvec_sz order = datamunge_causal_DAG_order(model->graph);
  for (size_t i = 0; i < n; ++i) {
    const size_t v = order.data[i];
    sd[v] = sqrt(datamunge_cvec_f64_get(model->residual_variances, v));
  }
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < draws.rows && status == DATAMUNGE_OK; ++i) {
    const datamunge_cvec_f64 row = {datamunge_mat_f64_at(draws, i, 0), n, draws.col_stride};
    for (size_t j = 0; j < n; ++j) {
      const size_t v = order.data[j];
      double value = nodes[v].value;
      if (!nodes[v].active) {
        const double location = equation(model, v, row);
        double z;
        status = normal(userdata, &z);
        if (status != DATAMUNGE_OK) break;
        value = location + sd[v] * z;
      }
      *datamunge_mat_f64_at(draws, i, v) = value;
    }
  }
  datamunge_free(sd);
  datamunge_free(nodes);
  return status;
}

/** @brief MT19937-64 stream and the saved second sample from the polar transform. */
typedef struct PolarNormal {
  datamunge_random_MersenneTwister64 engine; /**< Local raw generator. */
  double spare; /**< Second draw computed in a pair. */
  bool saved;    /**< Whether the spare is available. */
} PolarNormal;

/** @brief Maps one engine word to a double in [0,1), as in the legacy GNU C++ stream. */
static double uniform_word(PolarNormal* state) {
  const double value = (double)datamunge_random_MersenneTwister64_next(&state->engine) * 0x1p-64;
  return value >= 1.0 ? 0x1.fffffffffffffp-1 : value;
}

/** @brief Draws a normal pair in the legacy order, returning y and retaining x. */
static datamunge_status polar_next(void* data, double* out) {
  PolarNormal* state = data;
  if (state->saved) {
    state->saved = false;
    *out = state->spare + 0.0;
    return DATAMUNGE_OK;
  }
  double x, y, r2;
  do {
    x = 2.0 * uniform_word(state) - 1.0;
    y = 2.0 * uniform_word(state) - 1.0;
    r2 = x * x + y * y;
  } while (r2 > 1.0 || r2 == 0.0);
  const double scale = sqrt(-2 * log(r2) / r2);
  state->spare = x * scale;
  state->saved = true;
  *out = y * scale + 0.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_LinearSEM_sample(const datamunge_causal_LinearSEM* model,
    uint64_t seed, const datamunge_causal_SEMIntervention* fixed, size_t n_fixed, datamunge_mat_f64 draws) {
  PolarNormal state;
  datamunge_random_MersenneTwister64_seed(&state.engine, seed);
  state.saved = false;
  return datamunge_causal_LinearSEM_sample_from(model, polar_next, &state, fixed, n_fixed, draws);
}

datamunge_status datamunge_causal_LinearSEM_total_effect(const datamunge_causal_LinearSEM* model,
    size_t exposure, size_t outcome, double* out) {
  if (!model_valid(model)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM: invalid model");
  const size_t n = datamunge_causal_DAG_size(model->graph);
  if (exposure >= n || outcome >= n || exposure == outcome || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM effect requires two distinct valid nodes");
  double* derivative = datamunge_calloc(n, sizeof(*derivative));
  if (!derivative) return no_memory();
  const datamunge_cvec_sz order = datamunge_causal_DAG_order(model->graph);
  for (size_t j = 0; j < n; ++j) {
    const size_t v = order.data[j];
    if (v == exposure) derivative[v] = 1.0;
    else {
      const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(model->graph, v);
      for (size_t i = 0; i < parents.size; ++i) {
        const size_t p = parents.data[i];
        derivative[v] += datamunge_cmat_f64_get(model->coefficients, v, p) * derivative[p];
      }
    }
  }
  *out = derivative[outcome];
  datamunge_free(derivative);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_LinearSEM_counterfactual(const datamunge_causal_LinearSEM* model,
    datamunge_cvec_f64 observed, const datamunge_causal_SEMIntervention* fixed, size_t n_fixed,
    datamunge_vec_f64 out) {
  if (!model_valid(model)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM: invalid model");
  const size_t n = datamunge_causal_DAG_size(model->graph);
  if (observed.size != n || (n && !observed.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM observation size mismatch");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(datamunge_cvec_f64_get(observed, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM observation must be finite");
  if (out.size != n || (n && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SEM: counterfactual output dimensions do not match the graph");
  FixedNode* nodes = NULL;
  DATAMUNGE_TRY(fixed_nodes(n, fixed, n_fixed, &nodes));
  const datamunge_cvec_sz order = datamunge_causal_DAG_order(model->graph);
  const datamunge_cvec_f64 changed = {out.data, n, out.stride};
  for (size_t i = 0; i < n; ++i) {
    const size_t v = order.data[i];
    double value = nodes[v].value;
    if (!nodes[v].active) {
      const double factual_mean = equation(model, v, observed);
      const double changed_mean = equation(model, v, changed);
      value = datamunge_cvec_f64_get(observed, v) + (changed_mean - factual_mean);
    }
    *datamunge_vec_f64_at(out, v) = value;
  }
  datamunge_free(nodes);
  return DATAMUNGE_OK;
}
