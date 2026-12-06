/** @file dag.h
 *  @brief Owned directed acyclic graphs, conditional separation and adjustment.
 *
 *  C++: datamunge/causal/dag.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_DAG_H
#define DATAMUNGE_CAUSAL_DAG_H

#include <datamunge/base/view.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief An immutable graph with numbered vertices, released with datamunge_causal_DAG_free(). */
typedef struct datamunge_causal_DAG datamunge_causal_DAG;

/** @brief One arrow from a parent to a child. */
typedef struct datamunge_causal_DagEdge {
  size_t from; /**< Parent vertex index. */
  size_t to;   /**< Child vertex index. */
} datamunge_causal_DagEdge;

/** @brief One simple path and its classification under a conditioning set. */
typedef struct datamunge_causal_DagPath {
  size_t* nodes; /**< Vertices from the requested start through the end. */
  size_t size;  /**< Length of `nodes`. */
  bool causal;   /**< Every arrow points in path traversal order. */
  bool backdoor; /**< First arrow points into the start vertex. */
  bool open;     /**< The given conditioning set does not block the path. */
} datamunge_causal_DagPath;

/** @brief Owned paths in depth-first order, released with datamunge_causal_DagPaths_free(). */
typedef struct datamunge_causal_DagPaths {
  datamunge_causal_DagPath* paths; /**< Path records and their owned vertex sequences. */
  size_t size;                    /**< Number of paths. */
} datamunge_causal_DagPaths;

/** @brief Builds and validates a graph, copying its edges.
 *  @param nodes Positive vertex count.
 *  @param edges Directed edges, which may arrive in any order.
 *  @param n_edges Edge count. Zero permits a null edge pointer.
 *  @param out Receives the graph on success and is unchanged on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid edges or cycles,
 *          DATAMUNGE_LENGTH_ERROR if the dimensions overflow, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const datamunge_causal_DagEdge edges[] = {{0, 2}, {1, 2}};
 *  datamunge_causal_DAG* graph = NULL;
 *  if (datamunge_causal_DAG_create(3, edges, 2, &graph) == DATAMUNGE_OK) {
 *    bool separated = false;
 *    datamunge_causal_DAG_d_separated(graph, 0, 1, NULL, 0, &separated); // true
 *    datamunge_causal_DAG_free(graph);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_DAG_create(size_t nodes, const datamunge_causal_DagEdge* edges,
                                                           size_t n_edges, datamunge_causal_DAG** out);

/** @brief Releases a graph and invalidates any borrowed views.
 *  @param graph Owned graph, or NULL. */
DATAMUNGE_C_API void datamunge_causal_DAG_free(datamunge_causal_DAG* graph);

/** @brief Number of graph vertices.
 *  @param graph Graph, or NULL.
 *  @return The count, or zero for NULL. */
DATAMUNGE_C_API size_t datamunge_causal_DAG_size(const datamunge_causal_DAG* graph);

/** @brief Sorted parents of a vertex.
 *  @param graph Graph.
 *  @param node Vertex index.
 *  @return Borrowed view valid until the graph is freed. Empty for a missing graph or invalid index. */
DATAMUNGE_C_API datamunge_cvec_sz datamunge_causal_DAG_parents(const datamunge_causal_DAG* graph, size_t node);

/** @brief Topological order, choosing the lowest available index at each step.
 *  @param graph Graph.
 *  @return Borrowed view valid until the graph is freed. Empty for NULL. */
DATAMUNGE_C_API datamunge_cvec_sz datamunge_causal_DAG_order(const datamunge_causal_DAG* graph);

/** @brief Tests conditional separation in the ancestral moral graph.
 *  @param graph Graph.
 *  @param x First endpoint.
 *  @param y Second endpoint.
 *  @param given Unique conditioning indices, excluding endpoints.
 *  @param n_given Number of conditioning indices.
 *  @param out Receives whether every path is blocked.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid input, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  See datamunge_causal_DAG_create().
 *  @see datamunge_causal_DAG_is_backdoor_adjustment()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_DAG_d_separated(const datamunge_causal_DAG* graph, size_t x,
    size_t y, const size_t* given, size_t n_given, bool* out);

/** @brief Checks whether a set contains no exposure descendants and blocks the back-door paths.
 *  @param graph Graph.
 *  @param exposure Exposure vertex.
 *  @param outcome Outcome vertex.
 *  @param given Unique non-endpoint candidate indices.
 *  @param n_given Number of candidate indices.
 *  @param out Receives whether the set satisfies the criterion.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid input, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  For the two endpoints in the datamunge_causal_DAG_create() example, the empty set qualifies.
 *  @par References
 *  - J. Pearl (1995). Causal diagrams for empirical research. doi:10.1093/biomet/82.4.669
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_DAG_is_backdoor_adjustment(const datamunge_causal_DAG* graph,
    size_t exposure, size_t outcome, const size_t* given, size_t n_given, bool* out);

/** @brief Searches for the first smallest adjustment set, testing ties in index order.
 *  @param graph Graph.
 *  @param exposure Exposure vertex.
 *  @param outcome Outcome vertex.
 *  @param max_size Largest subset to test.
 *  @param max_sets Positive evaluation budget, including the empty set.
 *  @param out Receives the indices, freed with datamunge_free(). NULL for an empty or absent set.
 *  @param n_out Receives the result count, zero for an empty or absent set.
 *  @param found Receives whether a set was found, including a valid empty set.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs,
 *          DATAMUNGE_LENGTH_ERROR if the budget is exhausted, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  For the example in datamunge_causal_DAG_create(), a budget of one finds the empty set.
 *  @see datamunge_causal_DAG_is_backdoor_adjustment()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_DAG_backdoor_adjustment(const datamunge_causal_DAG* graph,
    size_t exposure, size_t outcome, size_t max_size, size_t max_sets, size_t** out, size_t* n_out, bool* found);

/** @brief Draws all vertices and parent-to-child arrows.
 *  @param graph Graph.
 *  @param positions Coordinates indexed by vertex.
 *  @param n_positions Number of coordinates, equal to the graph size.
 *  @param labels Optional per-vertex labels. An empty list uses vertex numbers.
 *  @param n_labels Number of labels.
 *  @param out Receives the owned diagram, freed with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched counts or invalid
 *          coordinates or connected boxes, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  For a graph with three vertices, use positions {{0, 0}, {0, 3}, {6, 0}} and zero labels.
 *  @see datamunge_plot_Diagram_node()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_DAG_diagram(const datamunge_causal_DAG* graph,
    const datamunge_plot_DiagramPoint* positions, size_t n_positions, const datamunge_text* labels, size_t n_labels,
    datamunge_plot_Diagram** out);

/** @brief Enumerates simple paths in ascending parent order followed by ascending child order.
 *  @param graph Graph.
 *  @param from Start vertex.
 *  @param to End vertex, distinct from the start.
 *  @param given Conditioned indices. Duplicates and endpoint conditioning are accepted.
 *  @param n_given Number of conditioned indices.
 *  @param max_paths Maximum returned path count, including zero.
 *  @param out Receives the result, freed with datamunge_causal_DagPaths_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE for invalid indices,
 *          DATAMUNGE_INVALID_ARGUMENT for equal endpoints, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  For the graph in datamunge_causal_DAG_create(), the path from 0 to 1 is blocked with
 *  an empty conditioning set and open when conditioned on vertex 2.
 *  @see datamunge_causal_DAG_d_separated()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_dag_paths(const datamunge_causal_DAG* graph, size_t from,
    size_t to, const size_t* given, size_t n_given, size_t max_paths, datamunge_causal_DagPaths* out);

/** @brief Releases all paths and resets their result container.
 *  @param paths Result container, or NULL. */
DATAMUNGE_C_API void datamunge_causal_DagPaths_free(datamunge_causal_DagPaths* paths);

DATAMUNGE_C_END
#endif
