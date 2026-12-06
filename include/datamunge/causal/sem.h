/** @file sem.h
 *  @brief Linear Gaussian structural equations on an observed DAG.
 *
 *  C++: datamunge/causal/sem.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_SEM_H
#define DATAMUNGE_CAUSAL_SEM_H

#include <datamunge/causal/dag.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed parameters of a linear structural model in the graph's node order. */
typedef struct datamunge_causal_LinearSEM {
  const datamunge_causal_DAG* graph;  /**< Structural graph. */
  datamunge_cmat_f64 coefficients;    /**< Child-by-parent slopes. */
  datamunge_cvec_f64 intercepts;      /**< One location parameter per node. */
  datamunge_cvec_f64 residual_variances; /**< One independent disturbance variance per node. */
} datamunge_causal_LinearSEM;

/** @brief A node whose equation is replaced by a fixed value. */
typedef struct datamunge_causal_SEMIntervention {
  size_t node; /**< Node index. */
  double value; /**< Finite fixed value. */
} datamunge_causal_SEMIntervention;

/** @brief A source of independent standard normal draws.
 *  @param userdata Callback state.
 *  @param out Receives one draw.
 *  @return DATAMUNGE_OK or an error to stop sampling. */
typedef datamunge_status (*datamunge_causal_SEMNormal)(void* userdata, double* out);

/** @brief Fits an intercept and the parent slopes of each node by SVD least squares.
 *
 *  Output views must not overlap the input or each other. If an equation fails,
 *  the estimates of preceding equations can remain in the outputs.
 *  @param graph Structural graph.
 *  @param data Finite complete observations by node.
 *  @param coefficients Receives the square child-by-parent slope matrix.
 *  @param intercepts Receives one intercept per node.
 *  @param residual_variances Receives RSS divided by the observation count for each node.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid dimensions, nonfinite
 *          data or insufficient degrees of freedom, DATAMUNGE_RUNTIME_ERROR for
 *          rank-deficient equations, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const datamunge_causal_DagEdge edge = {0, 1};
 *  datamunge_causal_DAG* graph = NULL;
 *  if (datamunge_causal_DAG_create(2, &edge, 1, &graph) == DATAMUNGE_OK) {
 *    const double data[] = {0, 1, 1, 4, 2, 4, 3, 7};
 *    double slopes[4], intercepts[2], variances[2];
 *    datamunge_causal_fit_linear_sem(graph, datamunge_cmat_f64_of(data, 4, 2),
 *        datamunge_mat_f64_of(slopes, 2, 2), datamunge_vec_f64_of(intercepts, 2),
 *        datamunge_vec_f64_of(variances, 2));
 *    datamunge_causal_DAG_free(graph);
 *  }
 *  @endcode
 *  @see datamunge_causal_LinearSEM_moments()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_fit_linear_sem(const datamunge_causal_DAG* graph,
    datamunge_cmat_f64 data, datamunge_mat_f64 coefficients, datamunge_vec_f64 intercepts,
    datamunge_vec_f64 residual_variances);

/** @brief Calculates model-implied means and covariances under an optional joint intervention.
 *
 *  The output views must not overlap each other or the model parameters.
 *  @param model Model with parameters in graph order.
 *  @param fixed Optional distinct node interventions.
 *  @param n_fixed Length of the intervention list.
 *  @param mean Receives the means in node order.
 *  @param covariance Receives the square covariance matrix in node order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 *  @see datamunge_causal_LinearSEM_sample()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_LinearSEM_moments(const datamunge_causal_LinearSEM* model,
    const datamunge_causal_SEMIntervention* fixed, size_t n_fixed, datamunge_vec_f64 mean,
    datamunge_mat_f64 covariance);

/** @brief Draws complete cases using MT19937-64 and a polar normal transform.
 *  @param model Model with parameters in graph order.
 *  @param seed Local MT19937-64 seed.
 *  @param fixed Optional distinct node interventions.
 *  @param n_fixed Length of the intervention list.
 *  @param draws Output matrix with one row per draw and one column per node. Fixed
 *               nodes do not consume random draws. This view must not overlap model parameters.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 *  @see datamunge_causal_LinearSEM_sample_from()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_LinearSEM_sample(const datamunge_causal_LinearSEM* model,
    uint64_t seed, const datamunge_causal_SEMIntervention* fixed, size_t n_fixed, datamunge_mat_f64 draws);

/** @brief Draws complete cases from a caller-provided standard normal stream.
 *  @param model Model with parameters in graph order.
 *  @param normal State-aware source of one draw at a time.
 *  @param userdata Forwarded to the source.
 *  @param fixed Optional distinct node interventions.
 *  @param n_fixed Length of the intervention list.
 *  @param draws Output matrix, as in datamunge_causal_LinearSEM_sample(). If the
 *               source fails, completed cells are retained.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or the source error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_LinearSEM_sample_from(const datamunge_causal_LinearSEM* model,
    datamunge_causal_SEMNormal normal, void* userdata, const datamunge_causal_SEMIntervention* fixed,
    size_t n_fixed, datamunge_mat_f64 draws);

/** @brief Sums coefficient products along the directed exposure-to-outcome paths.
 *  @param model Model with parameters in graph order.
 *  @param exposure Exposure node.
 *  @param outcome Distinct response node.
 *  @param out Receives the response slope with respect to the exposure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_causal_LinearSEM_total_effect(const datamunge_causal_LinearSEM* model,
    size_t exposure, size_t outcome, double* out);

/** @brief Propagates an intervention while retaining a factual unit's disturbances.
 *  @param model Model with parameters in graph order.
 *  @param observed Finite factual node values.
 *  @param fixed Optional distinct node interventions.
 *  @param n_fixed Length of the intervention list.
 *  @param out Receives the new node values. It must not overlap the input views.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_causal_LinearSEM_counterfactual(const datamunge_causal_LinearSEM* model,
    datamunge_cvec_f64 observed, const datamunge_causal_SEMIntervention* fixed, size_t n_fixed,
    datamunge_vec_f64 out);

DATAMUNGE_C_END
#endif
