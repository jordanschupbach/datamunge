/** @file knn_graph.h
 *  @brief Native symmetric k-nearest-neighbour graphs and random-walk operators.
 *  C++: datamunge/stats/knn_graph.hpp.
 */
#ifndef DATAMUNGE_STATS_KNN_GRAPH_H
#define DATAMUNGE_STATS_KNN_GRAPH_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Symmetric unweighted graph in compressed sparse rows.
 *  Create it with datamunge_stats_KnnGraph_build() and release it with
 *  datamunge_stats_KnnGraph_clear(). Query functions borrow the graph for the call.
 *  @par Example
 *  @code
 *  datamunge_stats_KnnGraph graph = {0};
 *  (void)graph;
 *  @endcode
 */
typedef struct datamunge_stats_KnnGraph {
  size_t size;       /**< Number of vertices. */
  size_t* row_start; /**< One offset per vertex plus the final adjacency length. */
  size_t* neighbors; /**< Sorted unique indices for each vertex. */
  double* degree;    /**< Number of neighbours per vertex as a double. */
} datamunge_stats_KnnGraph;

/** @brief Connects points when either lies among the other's k nearest neighbours.
 *  Uses squared Euclidean distance and breaks ties by input index. A vertex's
 *  own distance is set to infinity; infinite distances take part in tie-breaking,
 *  followed by NaN distances. Zero-dimensional points are allowed.
 *  @param points One borrowed coordinate view per point, all of the same dimension.
 *  @param count Number of points, at least two.
 *  @param k Number of candidates per point, from one to count minus one.
 *  @param out Receives the owned graph on success, or an empty graph on failure.
 *             Release any previously owned graph before reusing this output.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 5};
 *  const datamunge_cvec_f64 points[] = {{x, 1, 1}, {x + 1, 1, 1}, {x + 2, 1, 1}};
 *  datamunge_stats_KnnGraph graph = {0};
 *  datamunge_stats_KnnGraph_build(points, 3, 1, &graph);
 *  datamunge_stats_KnnGraph_clear(&graph);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KnnGraph_build(const datamunge_cvec_f64* points,
    size_t count, size_t k, datamunge_stats_KnnGraph* out);

/** @brief Releases the graph's owned arrays and resets it to empty.
 *  @param graph A graph built by the library, a zero-initialized graph, or NULL.
 */
DATAMUNGE_C_API void datamunge_stats_KnnGraph_clear(datamunge_stats_KnnGraph* graph);

/** @brief Borrows the ascending neighbour indices of one vertex.
 *  @param graph Graph returned by the builder.
 *  @param vertex Zero-based index.
 *  @param out Receives a view valid until the graph is released.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE for an invalid vertex, or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1};
 *  const datamunge_cvec_f64 points[] = {{x, 1, 1}, {x + 1, 1, 1}};
 *  datamunge_stats_KnnGraph graph = {0};
 *  if (datamunge_stats_KnnGraph_build(points, 2, 1, &graph) == DATAMUNGE_OK) {
 *    datamunge_cvec_sz adjacent;
 *    datamunge_stats_KnnGraph_neighbors(&graph, 0, &adjacent); // adjacent contains 1
 *    datamunge_stats_KnnGraph_clear(&graph);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KnnGraph_neighbors(const datamunge_stats_KnnGraph* graph,
    size_t vertex, datamunge_cvec_sz* out);

/** @brief Counts connected components using graph traversal.
 *  @param graph Graph returned by the builder, or a zero-initialized empty graph.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const datamunge_stats_KnnGraph empty = {0};
 *  size_t count;
 *  datamunge_stats_KnnGraph_components(&empty, &count); // count is zero
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KnnGraph_components(const datamunge_stats_KnnGraph* graph, size_t* out);

/** @brief Applies the adjacency matrix, summing each neighbourhood in ascending index order.
 *  @param graph Graph returned by the builder.
 *  @param input One value per vertex.
 *  @param output One result slot per vertex, disjoint from input.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for mismatched lengths.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, values[] = {2, 5};
 *  const datamunge_cvec_f64 points[] = {{x, 1, 1}, {x + 1, 1, 1}};
 *  datamunge_stats_KnnGraph graph = {0};
 *  if (datamunge_stats_KnnGraph_build(points, 2, 1, &graph) == DATAMUNGE_OK) {
 *    double result[2];
 *    datamunge_stats_KnnGraph_adjacency_apply(&graph, datamunge_cvec_f64_of(values, 2),
 *        datamunge_vec_f64_of(result, 2)); // {5, 2}
 *    datamunge_stats_KnnGraph_clear(&graph);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KnnGraph_adjacency_apply(const datamunge_stats_KnnGraph* graph,
    datamunge_cvec_f64 input, datamunge_vec_f64 output);

/** @brief Applies the random-walk operator, averaging over each vertex's neighbours.
 *  @param graph Graph returned by the builder.
 *  @param input One value per vertex.
 *  @param output One result slot per vertex, disjoint from input.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for mismatched lengths.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, values[] = {3, 3};
 *  const datamunge_cvec_f64 points[] = {{x, 1, 1}, {x + 1, 1, 1}};
 *  datamunge_stats_KnnGraph graph = {0};
 *  if (datamunge_stats_KnnGraph_build(points, 2, 1, &graph) == DATAMUNGE_OK) {
 *    double result[2];
 *    datamunge_stats_KnnGraph_random_walk_apply(&graph, datamunge_cvec_f64_of(values, 2),
 *        datamunge_vec_f64_of(result, 2)); // {3, 3}
 *    datamunge_stats_KnnGraph_clear(&graph);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KnnGraph_random_walk_apply(const datamunge_stats_KnnGraph* graph,
    datamunge_cvec_f64 input, datamunge_vec_f64 output);

/** @brief Computes descending random-walk eigenvalues via the symmetric normalized adjacency.
 *  Uses quadratic workspace and cubic time.
 *  @param graph Graph returned by the builder.
 *  @param output Caller buffer of one value per vertex.
 *  @return DATAMUNGE_OK or an invalid argument, allocation or eigensolver status.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1};
 *  const datamunge_cvec_f64 points[] = {{x, 1, 1}, {x + 1, 1, 1}};
 *  datamunge_stats_KnnGraph graph = {0};
 *  if (datamunge_stats_KnnGraph_build(points, 2, 1, &graph) == DATAMUNGE_OK) {
 *    double eigenvalues[2];
 *    datamunge_stats_KnnGraph_random_walk_spectrum(&graph, datamunge_vec_f64_of(eigenvalues, 2));
 *    datamunge_stats_KnnGraph_clear(&graph);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KnnGraph_random_walk_spectrum(const datamunge_stats_KnnGraph* graph,
    datamunge_vec_f64 output);

DATAMUNGE_C_END

#endif
