/** @file graph.h
 *  @brief Graphs over integer vertex ids: directed, undirected and weighted (directed or
 *         undirected) adjacency lists with traversals, topological order, components, cycle
 *         tests and shortest paths.
 *
 *  Vertices are 0 .. vertex_count-1 in insertion order. Removing vertex v renumbers every vertex
 *  above v down by one (like erasing from an array). Adjacency lists keep insertion order, and
 *  every algorithm visits vertices and neighbors in that order, so results are deterministic.
 *  Out-of-range vertex ids give DATAMUNGE_OUT_OF_RANGE with "<Type> vertex not found".
 *
 *  Traversal outputs are caller arrays of vertex_count entries; component outputs concatenate
 *  the components into `order` with component c at order[offsets[c] .. offsets[c+1]) (offsets
 *  has vertex_count + 1 entries). Shortest-path outputs are per vertex: distance, predecessor
 *  (SIZE_MAX for none) and a reached flag.
 *
 *  C++: datamunge/dstruct/directed_graph.hpp, undirected_graph.hpp, weighted_graph.hpp and
 *  dag.hpp map arbitrary vertex values onto these ids.
 */
#ifndef DATAMUNGE_DSTRUCT_GRAPH_H
#define DATAMUNGE_DSTRUCT_GRAPH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Strict order on vertex ids, used to break shortest-path ties (NULL: by id). */
typedef datamunge_status (*datamunge_dstruct_VertexLess)(size_t a, size_t b, int* result, void* context);

/* ------------------------------------------------------------------------------------------ */
/* DirectedGraph                                                                              */

/** @brief Directed graph without parallel edges (opaque); self-loops allowed. */
typedef struct datamunge_dstruct_DirectedGraph datamunge_dstruct_DirectedGraph;

/** @brief Creates an empty graph.  @param out Receives the graph.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_create(datamunge_dstruct_DirectedGraph** out);
/** @brief Copies a graph.  @param g The source.  @param out Receives the copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_copy(const datamunge_dstruct_DirectedGraph* g,
                                                                      datamunge_dstruct_DirectedGraph** out);
/** @brief Frees the graph (NULL is ignored).  @param g The graph. */
DATAMUNGE_C_API void datamunge_dstruct_DirectedGraph_free(datamunge_dstruct_DirectedGraph* g);
/** @brief Vertex count.  @param g The graph.  @return The count. */
DATAMUNGE_C_API size_t datamunge_dstruct_DirectedGraph_vertex_count(const datamunge_dstruct_DirectedGraph* g);
/** @brief Edge count.  @param g The graph.  @return The count. */
DATAMUNGE_C_API size_t datamunge_dstruct_DirectedGraph_edge_count(const datamunge_dstruct_DirectedGraph* g);
/** @brief Removes every vertex and edge.  @param g The graph. */
DATAMUNGE_C_API void datamunge_dstruct_DirectedGraph_clear(datamunge_dstruct_DirectedGraph* g);
/** @brief Appends a vertex.  @param g The graph.  @param id Receives its id (the old vertex count).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_add_vertex(datamunge_dstruct_DirectedGraph* g,
                                                                            size_t* id);
/** @brief Removes vertex @p v and its edges; higher ids shift down.  @param g The graph.  @param v The vertex.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_remove_vertex(datamunge_dstruct_DirectedGraph* g,
                                                                               size_t v);
/** @brief Adds edge src -> dst unless present.  @param g The graph.  @param src Tail.  @param dst Head.
 *  @param added Receives 1 or 0.  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_add_edge(datamunge_dstruct_DirectedGraph* g, size_t src,
                                                                          size_t dst, int* added);
/** @brief Removes edge src -> dst.  @param g The graph.  @param src Tail.  @param dst Head.
 *  @param removed Receives 1 or 0.  @return DATAMUNGE_OK (absent vertices simply have no edge). */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_remove_edge(datamunge_dstruct_DirectedGraph* g,
                                                                             size_t src, size_t dst, int* removed);
/** @brief Whether edge src -> dst exists.  @param g The graph.  @param src Tail.  @param dst Head.
 *  @return Nonzero if so (0 for out-of-range ids). */
DATAMUNGE_C_API int datamunge_dstruct_DirectedGraph_has_edge(const datamunge_dstruct_DirectedGraph* g, size_t src,
                                                             size_t dst);
/** @brief Heads of v's outgoing edges, in insertion order.  @param g The graph.  @param v The vertex.
 *  @param ids Receives a borrowed array (valid until the next change).  @param count Receives its length.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_outgoing(const datamunge_dstruct_DirectedGraph* g,
                                                                          size_t v, const size_t** ids, size_t* count);
/** @brief Tails of v's incoming edges, in insertion order.  @param g The graph.  @param v The vertex.
 *  @param ids Receives a borrowed array.  @param count Receives its length.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_incoming(const datamunge_dstruct_DirectedGraph* g,
                                                                          size_t v, const size_t** ids, size_t* count);
/** @brief Breadth-first order from @p start.  @param g The graph.  @param start The root.
 *  @param order Receives the visited vertices.  @param count Receives their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_bfs(const datamunge_dstruct_DirectedGraph* g,
                                                                     size_t start, size_t* order, size_t* count);
/** @brief Depth-first preorder from @p start (neighbors in insertion order).  @param g The graph.
 *  @param start The root.  @param order Receives the vertices.  @param count Receives their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_dfs(const datamunge_dstruct_DirectedGraph* g,
                                                                     size_t start, size_t* order, size_t* count);
/** @brief Whether dst is reachable from src (always for src == dst).  @param g The graph.
 *  @param src Start.  @param dst Target.  @param result Receives 1 or 0.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_contains_path(const datamunge_dstruct_DirectedGraph* g,
                                                                               size_t src, size_t dst, int* result);
/** @brief The graph with every edge reversed (same vertex ids).  @param g The graph.
 *  @param out Receives the transpose.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_transpose(const datamunge_dstruct_DirectedGraph* g,
                                                                           datamunge_dstruct_DirectedGraph** out);
/** @brief Kahn topological order (ties in vertex order).  @param g The graph.
 *  @param order Receives all vertices.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a cycle ("DirectedGraph::topological_sort requires
 *          an acyclic graph") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DirectedGraph_topological_sort(
    const datamunge_dstruct_DirectedGraph* g, size_t* order);

/* ------------------------------------------------------------------------------------------ */
/* UndirectedGraph                                                                            */

/** @brief Undirected graph without parallel edges (opaque); a self-loop is one edge. */
typedef struct datamunge_dstruct_UndirectedGraph datamunge_dstruct_UndirectedGraph;

/** @brief Creates an empty graph.  @param out Receives the graph.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_create(datamunge_dstruct_UndirectedGraph** out);
/** @brief Copies a graph.  @param g The source.  @param out Receives the copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_copy(const datamunge_dstruct_UndirectedGraph* g,
                                                                        datamunge_dstruct_UndirectedGraph** out);
/** @brief Frees the graph (NULL is ignored).  @param g The graph. */
DATAMUNGE_C_API void datamunge_dstruct_UndirectedGraph_free(datamunge_dstruct_UndirectedGraph* g);
/** @brief Vertex count.  @param g The graph.  @return The count. */
DATAMUNGE_C_API size_t datamunge_dstruct_UndirectedGraph_vertex_count(const datamunge_dstruct_UndirectedGraph* g);
/** @brief Edge count.  @param g The graph.  @return The count. */
DATAMUNGE_C_API size_t datamunge_dstruct_UndirectedGraph_edge_count(const datamunge_dstruct_UndirectedGraph* g);
/** @brief Removes every vertex and edge.  @param g The graph. */
DATAMUNGE_C_API void datamunge_dstruct_UndirectedGraph_clear(datamunge_dstruct_UndirectedGraph* g);
/** @brief Appends a vertex.  @param g The graph.  @param id Receives its id.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_add_vertex(datamunge_dstruct_UndirectedGraph* g,
                                                                              size_t* id);
/** @brief Removes vertex @p v and its edges; higher ids shift down.  @param g The graph.  @param v The vertex.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_remove_vertex(datamunge_dstruct_UndirectedGraph* g,
                                                                                 size_t v);
/** @brief Adds edge {a, b} unless present.  @param g The graph.  @param a An end.  @param b An end.
 *  @param added Receives 1 or 0.  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_add_edge(datamunge_dstruct_UndirectedGraph* g,
                                                                            size_t a, size_t b, int* added);
/** @brief Removes edge {a, b}.  @param g The graph.  @param a An end.  @param b An end.
 *  @param removed Receives 1 or 0.  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_remove_edge(datamunge_dstruct_UndirectedGraph* g,
                                                                               size_t a, size_t b, int* removed);
/** @brief Whether edge {a, b} exists.  @param g The graph.  @param a An end.  @param b An end.
 *  @return Nonzero if so. */
DATAMUNGE_C_API int datamunge_dstruct_UndirectedGraph_has_edge(const datamunge_dstruct_UndirectedGraph* g, size_t a,
                                                               size_t b);
/** @brief Neighbors of v in insertion order.  @param g The graph.  @param v The vertex.
 *  @param ids Receives a borrowed array.  @param count Receives its length.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_neighbors(const datamunge_dstruct_UndirectedGraph* g,
                                                                             size_t v, const size_t** ids,
                                                                             size_t* count);
/** @brief Breadth-first order from @p start.  @param g The graph.  @param start The root.
 *  @param order Receives the vertices.  @param count Receives their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_bfs(const datamunge_dstruct_UndirectedGraph* g,
                                                                       size_t start, size_t* order, size_t* count);
/** @brief Depth-first preorder from @p start.  @param g The graph.  @param start The root.
 *  @param order Receives the vertices.  @param count Receives their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_dfs(const datamunge_dstruct_UndirectedGraph* g,
                                                                       size_t start, size_t* order, size_t* count);
/** @brief Whether a and b are connected.  @param g The graph.  @param src An end.  @param dst An end.
 *  @param result Receives 1 or 0.  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_contains_path(
    const datamunge_dstruct_UndirectedGraph* g, size_t src, size_t dst, int* result);
/** @brief Connected components, each in BFS order from its smallest vertex.  @param g The graph.
 *  @param order Receives the vertices.  @param offsets Receives count + 1 component bounds.
 *  @param count Receives the component count.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_connected_components(
    const datamunge_dstruct_UndirectedGraph* g, size_t* order, size_t* offsets, size_t* count);
/** @brief Whether the graph has a cycle (a self-loop counts).  @param g The graph.
 *  @param result Receives 1 or 0.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_UndirectedGraph_has_cycle(const datamunge_dstruct_UndirectedGraph* g,
                                                                             int* result);

/* ------------------------------------------------------------------------------------------ */
/* WeightedGraph_S                                                                            */

/* clang-format off */
/** @brief Declares the weighted graph for weight type T with suffix S (f64, f32, i64, i32).
 *
 *  A directed or undirected graph whose edges carry a T weight; adding an existing edge replaces
 *  its weight. Besides the structural functions (as for DirectedGraph, with "WeightedGraph vertex
 *  not found"):
 *  - `edge_weight(g, src, dst, &w)`: OUT_OF_RANGE "WeightedGraph::edge_weight: no such edge".
 *  - `neighbors(g, v, &ids, &weights, &count)`: borrowed adjacency arrays.
 *  - `dijkstra(g, source, vertex_less, context, distance, predecessor, reached)`: INVALID_ARGUMENT
 *    for a negative weight; equal tentative distances are settled in vertex_less order.
 *  - `bellman_ford(g, source, distance, predecessor, reached, &negative_cycle)`.
 *  - `floyd_warshall(g, distance, reachable)`: n x n row-major outputs.
 *  - `minimum_spanning_tree(g, &out)`: Kruskal over a stable weight sort (undirected only,
 *    LOGIC_ERROR otherwise); the forest keeps all vertex ids.
 *  - `connected_components(...)` (undirected) and `strongly_connected_components(...)` (directed,
 *    Tarjan), LOGIC_ERROR for the other kind; `has_cycle(g, &result)`. */
#define DATAMUNGE_DSTRUCT_DECLARE_WEIGHTED_GRAPH(T, S)                                                             \
  typedef struct datamunge_dstruct_WeightedGraph_##S datamunge_dstruct_WeightedGraph_##S;                          \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_create(                                   \
      int directed, datamunge_dstruct_WeightedGraph_##S** out);                                                    \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_copy(                                     \
      const datamunge_dstruct_WeightedGraph_##S* g, datamunge_dstruct_WeightedGraph_##S** out);                    \
  DATAMUNGE_C_API void datamunge_dstruct_WeightedGraph_##S##_free(datamunge_dstruct_WeightedGraph_##S* g);         \
  DATAMUNGE_C_API int datamunge_dstruct_WeightedGraph_##S##_directed(const datamunge_dstruct_WeightedGraph_##S* g); \
  DATAMUNGE_C_API size_t datamunge_dstruct_WeightedGraph_##S##_vertex_count(                                       \
      const datamunge_dstruct_WeightedGraph_##S* g);                                                               \
  DATAMUNGE_C_API size_t datamunge_dstruct_WeightedGraph_##S##_edge_count(                                         \
      const datamunge_dstruct_WeightedGraph_##S* g);                                                               \
  DATAMUNGE_C_API void datamunge_dstruct_WeightedGraph_##S##_clear(datamunge_dstruct_WeightedGraph_##S* g);        \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_add_vertex(                               \
      datamunge_dstruct_WeightedGraph_##S* g, size_t* id);                                                         \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_remove_vertex(                            \
      datamunge_dstruct_WeightedGraph_##S* g, size_t v);                                                           \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_add_edge(                                 \
      datamunge_dstruct_WeightedGraph_##S* g, size_t src, size_t dst, T weight, int* is_new);                      \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_remove_edge(                              \
      datamunge_dstruct_WeightedGraph_##S* g, size_t src, size_t dst, int* removed);                               \
  DATAMUNGE_C_API int datamunge_dstruct_WeightedGraph_##S##_has_edge(const datamunge_dstruct_WeightedGraph_##S* g, \
                                                                      size_t src, size_t dst);                     \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_edge_weight(                              \
      const datamunge_dstruct_WeightedGraph_##S* g, size_t src, size_t dst, T* weight);                            \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_neighbors(                                \
      const datamunge_dstruct_WeightedGraph_##S* g, size_t v, const size_t** ids, const T** weights,               \
      size_t* count);                                                                                              \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_dijkstra(                                 \
      const datamunge_dstruct_WeightedGraph_##S* g, size_t source, datamunge_dstruct_VertexLess vertex_less,       \
      void* context, T* distance, size_t* predecessor, unsigned char* reached);                                    \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_bellman_ford(                             \
      const datamunge_dstruct_WeightedGraph_##S* g, size_t source, T* distance, size_t* predecessor,               \
      unsigned char* reached, int* negative_cycle);                                                                \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_floyd_warshall(                           \
      const datamunge_dstruct_WeightedGraph_##S* g, T* distance, unsigned char* reachable);                        \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_minimum_spanning_tree(                    \
      const datamunge_dstruct_WeightedGraph_##S* g, datamunge_dstruct_WeightedGraph_##S** out);                    \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_connected_components(                     \
      const datamunge_dstruct_WeightedGraph_##S* g, size_t* order, size_t* offsets, size_t* count);                \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_strongly_connected_components(            \
      const datamunge_dstruct_WeightedGraph_##S* g, size_t* order, size_t* offsets, size_t* count);                \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_WeightedGraph_##S##_has_cycle(                                \
      const datamunge_dstruct_WeightedGraph_##S* g, int* result);
/* clang-format on */

DATAMUNGE_DSTRUCT_DECLARE_WEIGHTED_GRAPH(double, f64)
DATAMUNGE_DSTRUCT_DECLARE_WEIGHTED_GRAPH(float, f32)
DATAMUNGE_DSTRUCT_DECLARE_WEIGHTED_GRAPH(int64_t, i64)
DATAMUNGE_DSTRUCT_DECLARE_WEIGHTED_GRAPH(int32_t, i32)

DATAMUNGE_C_END

#endif /* DATAMUNGE_DSTRUCT_GRAPH_H */
