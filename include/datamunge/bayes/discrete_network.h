/** @file discrete_network.h
 *  @brief Categorical Bayesian networks, exact marginals and Chow–Liu tree fitting.
 *
 *  C++: datamunge/bayes/discrete_network.hpp.
 */
#ifndef DATAMUNGE_BAYES_DISCRETE_NETWORK_H
#define DATAMUNGE_BAYES_DISCRETE_NETWORK_H

#include <datamunge/causal/dag.h>

DATAMUNGE_C_BEGIN

/** @brief Immutable network owning its graph and normalized conditional probabilities.
 *  Independent calls can use the same network concurrently. Release with
 *  datamunge_bayes_DiscreteBayesianNetwork_free(). */
typedef struct datamunge_bayes_DiscreteBayesianNetwork datamunge_bayes_DiscreteBayesianNetwork;

/** @brief Fixes a node to a zero-based categorical state. */
typedef struct datamunge_bayes_DiscreteAssignment {
  size_t node;  /**< Vertex index. */
  size_t state; /**< State index of that vertex. */
} datamunge_bayes_DiscreteAssignment;

/** @brief Creates a network by copying a graph and normalizing its conditional tables.
 *  @param graph Structure, or NULL for a network with zero nodes.
 *  @param cardinalities Positive state counts in node order.
 *  @param tables Array of flat probability views in node order. Ascending parent indices
 *         define the axes, the last parent varies fastest, and child state varies within a row.
 *         Each row must sum to one within 1e-10 before normalization.
 *  @param table_count Number of views, equal to the number of nodes.
 *  @param out Receives the owned network on success and is unchanged on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs,
 *          DATAMUNGE_LENGTH_ERROR for oversized tables, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_causal_DAG* graph = NULL;
 *  datamunge_bayes_DiscreteBayesianNetwork* model = NULL;
 *  const size_t counts[] = {2};
 *  const double p[] = {.3, .7};
 *  const datamunge_cvec_f64 tables[] = {{p, 2, 1}};
 *  if (datamunge_causal_DAG_create(1, NULL, 0, &graph) == DATAMUNGE_OK)
 *    datamunge_bayes_DiscreteBayesianNetwork_create(
 *        graph, datamunge_cvec_sz_of(counts, 1), tables, 1, &model);
 *  datamunge_causal_DAG_free(graph);
 *  datamunge_bayes_DiscreteBayesianNetwork_free(model);
 *  @endcode
 *  @see datamunge_bayes_fit_discrete_network()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_DiscreteBayesianNetwork_create(
    const datamunge_causal_DAG* graph, datamunge_cvec_sz cardinalities, const datamunge_cvec_f64* tables,
    size_t table_count, datamunge_bayes_DiscreteBayesianNetwork** out);

/** @brief Releases a network and its graph and tables.
 *  @param model Owned network, or NULL. */
DATAMUNGE_C_API void datamunge_bayes_DiscreteBayesianNetwork_free(datamunge_bayes_DiscreteBayesianNetwork* model);

/** @brief Borrows the structure from a network.
 *  @param model Network from datamunge_bayes_DiscreteBayesianNetwork_create() or a fit.
 *  @return Graph valid until the model is freed, or NULL for a missing or empty model. */
DATAMUNGE_C_API const datamunge_causal_DAG* datamunge_bayes_DiscreteBayesianNetwork_graph(
    const datamunge_bayes_DiscreteBayesianNetwork* model);

/** @brief Borrows a normalized conditional table.
 *  @param model Network from datamunge_bayes_DiscreteBayesianNetwork_create() or a fit.
 *  @param node Vertex index.
 *  @param cardinality Optionally receives the width of a row, or zero for an invalid node.
 *  @return Contiguous probability view valid until the model is freed, or an empty view for an invalid node. */
DATAMUNGE_C_API datamunge_cvec_f64 datamunge_bayes_DiscreteBayesianNetwork_table(
    const datamunge_bayes_DiscreteBayesianNetwork* model, size_t node, size_t* cardinality);

/** @brief Enumerates an exact marginal after pruning unneeded ancestors.
 *  @param model Network.
 *  @param query Vertex to summarize.
 *  @param evidence Observed states, with each node listed at most once.
 *  @param evidence_count Number of observations. Zero permits NULL evidence.
 *  @param intervention Fixed states that replace mechanisms, with each node listed at most once.
 *  @param intervention_count Number of interventions. Zero permits NULL intervention.
 *  @param max_assignments Positive bound on the number of enumerated assignments.
 *  @param out Receives the owned probabilities in query state order, freed with datamunge_free().
 *             The pointer is unchanged on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, DATAMUNGE_LENGTH_ERROR
 *          for an exceeded budget, DATAMUNGE_DOMAIN_ERROR for impossible or contradictory
 *          evidence, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  With the network from datamunge_bayes_DiscreteBayesianNetwork_create(), query node 0,
 *  pass NULL and zero for both lists, and set the budget to 2. The result is {.3, .7}.
 *  @see datamunge_bayes_DiscreteBayesianNetwork_sample()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_DiscreteBayesianNetwork_marginal(
    const datamunge_bayes_DiscreteBayesianNetwork* model, size_t query,
    const datamunge_bayes_DiscreteAssignment* evidence, size_t evidence_count,
    const datamunge_bayes_DiscreteAssignment* intervention, size_t intervention_count,
    size_t max_assignments, double** out);

/** @brief Draws complete cases in topological order using a local MT19937-64 engine.
 *  @param model Network.
 *  @param rows Number of cases.
 *  @param seed Local engine seed.
 *  @param intervention Fixed states that replace mechanisms, with each node listed at most once.
 *  @param intervention_count Number of interventions. Zero permits NULL intervention.
 *  @param out Receives the owned flat row-major draws, freed with datamunge_free().
 *             Zero elements produce NULL. The pointer is unchanged on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs,
 *          DATAMUNGE_LENGTH_ERROR for an oversized result, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  With the network from datamunge_bayes_DiscreteBayesianNetwork_create(), draw 100 cases
 *  with seed 42 and pass NULL and zero for intervention. The output has 100 elements.
 *  @see datamunge_bayes_DiscreteBayesianNetwork_marginal()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_DiscreteBayesianNetwork_sample(
    const datamunge_bayes_DiscreteBayesianNetwork* model, size_t rows, uint64_t seed,
    const datamunge_bayes_DiscreteAssignment* intervention, size_t intervention_count, size_t** out);

/** @brief Estimates conditional probabilities by symmetric Dirichlet smoothing.
 *  @param graph Known structure, or NULL for a network with zero nodes.
 *  @param cardinalities Positive state counts in node order.
 *  @param data Complete cases in rows and zero-based node states in columns.
 *  @param alpha Finite positive prior concentration per child state.
 *  @param out Receives the owned network on success and is unchanged on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid data or prior,
 *          DATAMUNGE_LENGTH_ERROR for oversized tables, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  For an edgeless graph with two states, the cases {0, 0, 1} and alpha 1 give {.6, .4}.
 *  @see datamunge_bayes_fit_chow_liu()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_fit_discrete_network(const datamunge_causal_DAG* graph,
    datamunge_cvec_sz cardinalities, datamunge_cmat_sz data, double alpha,
    datamunge_bayes_DiscreteBayesianNetwork** out);

/** @brief Learns a maximum mutual-information spanning tree and fits its conditional tables.
 *  @param data At least one complete observation in rows and zero-based states in columns.
 *  @param cardinalities Positive state counts in column order.
 *  @param root Node from which to orient the tree.
 *  @param alpha Finite positive prior concentration per child state.
 *  @param out Receives the owned network on success and is unchanged on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid data, root or prior,
 *          DATAMUNGE_LENGTH_ERROR for oversized tables, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  The three rows {0, 0}, {1, 1}, {1, 1} with counts {2, 2}, root 0 and alpha 1 give the arrow 0 to 1.
 *  @par References
 *  - C. K. Chow and C. N. Liu (1968), Approximating discrete probability distributions with
 *    dependence trees. doi:10.1109/TIT.1968.1054142.
 *  @see datamunge_bayes_fit_discrete_network()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_fit_chow_liu(datamunge_cmat_sz data,
    datamunge_cvec_sz cardinalities, size_t root, double alpha, datamunge_bayes_DiscreteBayesianNetwork** out);

DATAMUNGE_C_END
#endif
