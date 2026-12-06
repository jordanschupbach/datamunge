/** @file discovery.h
 *  @brief Gaussian conditional independence testing and PC-stable graph discovery.
 *
 *  C++: datamunge/causal/discovery.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_DISCOVERY_H
#define DATAMUNGE_CAUSAL_DISCOVERY_H

#include <datamunge/causal/dag.h>

DATAMUNGE_C_BEGIN

/** @brief Fisher-Z test for conditional independence in Gaussian observations. */
typedef struct datamunge_causal_GaussianCITest {
  double correlation; /**< Sample partial correlation. */
  double p_value;     /**< Two-sided asymptotic p-value. */
} datamunge_causal_GaussianCITest;

/** @brief PC-stable search limits. */
typedef struct datamunge_causal_PCOptions {
  double alpha;            /**< Significance threshold in (0, 1), default 0.01. */
  size_t max_conditioning;  /**< Maximum conditioning set size, default 3. */
  size_t max_tests;        /**< Positive independence test budget, default 100,000. */
} datamunge_causal_PCOptions;

/** @brief Partially directed graph and its search diagnostics. */
typedef struct datamunge_causal_PCResult {
  size_t nodes;                           /**< Number of observed variables. */
  datamunge_causal_DagEdge* directed;    /**< Owned arrows in parent-then-child order. */
  size_t n_directed;                      /**< Number of arrows. */
  datamunge_causal_DagEdge* undirected;  /**< Owned edges in endpoint order, lower endpoint first. */
  size_t n_undirected;                    /**< Number of undirected edges. */
  size_t tests;                          /**< Number of independence tests evaluated. */
  size_t orientation_conflicts;          /**< Number of edges left unoriented due to competing or cyclic arrows. */
} datamunge_causal_PCResult;

/** @brief Returns the standard search limits.
 *  @return Default options. */
DATAMUNGE_C_API datamunge_causal_PCOptions datamunge_causal_PCOptions_default(void);

/** @brief Releases a discovery result's edge arrays and resets the result.
 *  @param result Result from datamunge_causal_pc_stable(), or NULL. */
DATAMUNGE_C_API void datamunge_causal_PCResult_free(datamunge_causal_PCResult* result);

/** @brief Tests for zero partial correlation using Fisher's transform.
 *  @param data Independent finite observations in rows and variables in columns.
 *  @param x First variable column.
 *  @param y Second variable column, distinct from the first.
 *  @param given Distinct conditioning columns, excluding x and y.
 *  @param n_given Number of conditioning columns, strictly less than rows minus three.
 *  @param out Receives the test on success and is unchanged on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid dimensions, columns
 *          or data, DATAMUNGE_RUNTIME_ERROR for singular conditioning, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double rows[] = {0, 0, 1, 0, 0, 1, 1, 1};
 *  datamunge_causal_GaussianCITest test;
 *  datamunge_causal_gaussian_ci_test(datamunge_cmat_f64_of(rows, 4, 2), 0, 1, NULL, 0, &test);
 *  // test.p_value == 1
 *  @endcode
 *  @see datamunge_causal_pc_stable()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_gaussian_ci_test(datamunge_cmat_f64 data, size_t x, size_t y,
    const size_t* given, size_t n_given, datamunge_causal_GaussianCITest* out);

/** @brief Learns the Gaussian PC-stable skeleton and orients its identified arrows.
 *
 *  Uses frozen neighbor sets per conditioning depth, then proposes collider and Meek
 *  orientations. Interpret under acyclicity, causal sufficiency, faithfulness, and Gaussian
 *  conditional independence.
 *  @param data Independent finite observations in rows and variables in columns.
 *  @param options Search limits, or NULL for the defaults.
 *  @param out Receives the result on success. Release with datamunge_causal_PCResult_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid input or data,
 *          DATAMUNGE_LENGTH_ERROR if the test budget is exhausted, DATAMUNGE_RUNTIME_ERROR
 *          for singular conditioning, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double rows[] = {0, 0, 1, 0, 0, 1, 1, 1};
 *  datamunge_causal_PCResult result = {0};
 *  if (datamunge_causal_pc_stable(datamunge_cmat_f64_of(rows, 4, 2), NULL, &result) == DATAMUNGE_OK)
 *    datamunge_causal_PCResult_free(&result);
 *  @endcode
 *  @par References
 *  - M. Kalisch and P. Bühlmann (2007). Estimating high-dimensional directed acyclic
 *    graphs with the PC-algorithm. Journal of Machine Learning Research 8, 613–636.
 *  - D. Colombo and M. H. Maathuis (2014). Order-independent constraint-based causal
 *    structure learning. Journal of Machine Learning Research 15, 3741–3782.
 *  @see datamunge_causal_gaussian_ci_test()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_pc_stable(datamunge_cmat_f64 data,
    const datamunge_causal_PCOptions* options, datamunge_causal_PCResult* out);

/** @brief Draws determined arrows and remaining undirected links from a PC-stable result.
 *  @param nodes Number of vertices.
 *  @param directed Oriented edges.
 *  @param n_directed Number of oriented edges.
 *  @param undirected Unoriented edges.
 *  @param n_undirected Number of unoriented edges.
 *  @param positions One diagram coordinate per vertex.
 *  @param n_positions Number of coordinates.
 *  @param labels Optional text labels indexed by vertex.
 *  @param n_labels Number of labels, zero or the vertex count.
 *  @param out Receives the diagram on success, freed with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid edges, counts or
 *          positions, or DATAMUNGE_NO_MEMORY.
 *  @see datamunge_causal_pc_stable(), datamunge_causal_DAG_diagram()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_pc_diagram(size_t nodes,
    const datamunge_causal_DagEdge* directed, size_t n_directed, const datamunge_causal_DagEdge* undirected,
    size_t n_undirected, const datamunge_plot_DiagramPoint* positions, size_t n_positions,
    const datamunge_text* labels, size_t n_labels, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
