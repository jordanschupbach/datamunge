/** @file graph_pooling.c
 *  @brief Native shape validation and graph pooling formulas. */

#include <datamunge/nn/graph_pooling.h>

#include "ops_impl.h"

/** @brief Shared operand slots in both graph formulas. */
enum {
  FEATURES = DATAMUNGE_NN_FORMULA_INPUT,  /**< Original node features. */
  ADJACENCY,                              /**< Original adjacency. */
  THIRD_INPUT,                            /**< Supplied assignment or node scores. */
  POOLED = DATAMUNGE_NN_FORMULA_RESULT,   /**< Pooled features, initially reused for top indices. */
  COARSENED  = DATAMUNGE_NN_FORMULA_TEMP, /**< Coarsened adjacency, initially reused for gating. */
  ASSIGNMENT = DATAMUNGE_NN_FORMULA_AUX   /**< Discrete assignment from top-k. */
};

/** @brief Read a defined Tensor for a subsequent rank check. */
static datamunge_status defined_layout(
    const datamunge_nn_FormulaBackend* backend,
    size_t                             source,
    datamunge_nn_FormulaLayout*        out) {
  DATAMUNGE_TRY(backend->layout(backend->user, source, out));
  if (out->dtype < 0)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor: use of an undefined tensor");
  return DATAMUNGE_OK;
}

/** @brief Check three operands and run the coarsening formula using its selected slots. */
static datamunge_status
coarsen(const datamunge_nn_FormulaBackend* backend, size_t features_slot, size_t assignment_slot) {
  const char* diagnostic = "coarsen_graph: incompatible features, adjacency or assignment";
  datamunge_nn_FormulaLayout x, a, s;
  DATAMUNGE_TRY(defined_layout(backend, features_slot, &x));
  if (x.shape.rank != 3 || !x.shape.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);
  DATAMUNGE_TRY(defined_layout(backend, ADJACENCY, &a));
  if (a.shape.rank != 3 || !a.shape.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);
  DATAMUNGE_TRY(defined_layout(backend, assignment_slot, &s));
  if (s.shape.rank != 3 || !s.shape.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);

  const int64_t* xdim = x.shape.dims;
  const int64_t* adim = a.shape.dims;
  const int64_t* sdim = s.shape.dims;
  if (xdim[0] <= 0 || xdim[1] <= 0 || xdim[2] <= 0 || xdim[0] != adim[0] || xdim[0] != sdim[0] ||
      xdim[1] != adim[1] || xdim[1] != adim[2] || xdim[1] != sdim[2] || sdim[1] <= 0 ||
      !datamunge_nn_dtype_is_floating(x.dtype) || x.dtype != a.dtype || x.dtype != s.dtype)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);

  const datamunge_nn_FormulaStep steps[] = {
      {DATAMUNGE_NN_FORMULA_MATMUL, POOLED, assignment_slot, features_slot, 0},
      {DATAMUNGE_NN_FORMULA_MATMUL, COARSENED, assignment_slot, ADJACENCY, 0},
      {DATAMUNGE_NN_FORMULA_MATMUL_NT, COARSENED, COARSENED, assignment_slot, 0},
  };
  return datamunge_nn_formula_run(backend, steps, DATAMUNGE_NN_FORMULA_COUNT(steps));
}

datamunge_status datamunge_nn_coarsen_graph(const datamunge_nn_FormulaBackend* backend) {
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(backend));
  return coarsen(backend, FEATURES, THIRD_INPUT);
}

datamunge_status datamunge_nn_graph_topk_pool(
    const datamunge_nn_GraphPoolBackend* backend,
    int64_t                              keep) {
  if (!backend || !backend->top_indices || !backend->one_hot)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "graph_topk_pool: incomplete backend");
  const datamunge_nn_FormulaBackend* tensor = &backend->tensor;
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(tensor));

  const char*                diagnostic = "graph_topk_pool: incompatible features, scores or count";
  datamunge_nn_FormulaLayout x, scores;
  DATAMUNGE_TRY(defined_layout(tensor, FEATURES, &x));
  if (x.shape.rank != 3 || !x.shape.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);
  DATAMUNGE_TRY(defined_layout(tensor, THIRD_INPUT, &scores));
  const int64_t nodes = x.shape.dims[1];
  if (scores.shape.rank != 2 || !scores.shape.dims || scores.shape.dims[0] != x.shape.dims[0] ||
      scores.shape.dims[1] != nodes || scores.dtype != x.dtype || keep <= 0 || keep > nodes)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);

  DATAMUNGE_TRY(backend->top_indices(tensor->user, POOLED, THIRD_INPUT, keep));
  DATAMUNGE_TRY(backend->one_hot(tensor->user, ASSIGNMENT, POOLED, nodes, x.dtype));
  const datamunge_nn_FormulaStep gate[] = {
      {DATAMUNGE_NN_FORMULA_TANH, COARSENED, THIRD_INPUT, THIRD_INPUT, 0},
      {DATAMUNGE_NN_FORMULA_EXPAND_LAST, COARSENED, COARSENED, COARSENED, 0},
      {DATAMUNGE_NN_FORMULA_MULTIPLY, COARSENED, FEATURES, COARSENED, 0},
  };
  DATAMUNGE_TRY(datamunge_nn_formula_run(tensor, gate, DATAMUNGE_NN_FORMULA_COUNT(gate)));
  return coarsen(tensor, COARSENED, ASSIGNMENT);
}
