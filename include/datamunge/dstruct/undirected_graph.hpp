#pragma once
/// @file undirected_graph.hpp
/// @brief Undirected graph over arbitrary hashable vertex values, backed by the C
///        datamunge_dstruct_UndirectedGraph (vertex values map to C ids in insertion order).

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

#include <datamunge/dstruct/graph_detail.hpp>

namespace datamunge::dstruct {

/// @brief Undirected graph without parallel edges; a self-loop counts as one edge.
/// @tparam Vertex Vertex value type (needs std::hash and operator==).
template <typename Vertex>
class UndirectedGraph {
 public:
  using vertex_type = Vertex;      ///< Vertex value type.
  using size_type   = std::size_t; ///< Count type.

  /// @brief An empty graph.
  UndirectedGraph() : handle_(create()) {}
  /// @brief A graph with the listed vertices and no edges.
  UndirectedGraph(std::initializer_list<Vertex> vertices) : UndirectedGraph() {
    for (const auto& vertex : vertices) add_vertex(vertex);
  }
  /// @brief A graph with the given vertices and no edges.
  explicit UndirectedGraph(const std::vector<Vertex>& vertices) : UndirectedGraph() {
    for (const auto& vertex : vertices) add_vertex(vertex);
  }

  /// @brief Whether the graph has no vertices.
  [[nodiscard]] bool empty() const { return ids_.size() == 0; }
  /// @brief Number of vertices.
  [[nodiscard]] size_type vertex_count() const { return ids_.size(); }
  /// @brief Number of edges.
  [[nodiscard]] size_type edge_count() const { return datamunge_dstruct_UndirectedGraph_edge_count(handle_.get()); }
  /// @brief Removes every vertex and edge.
  void clear() {
    datamunge_dstruct_UndirectedGraph_clear(handle_.get());
    ids_.clear();
  }
  /// @brief Adds a vertex.
  /// @return False if it was already present.
  bool add_vertex(const Vertex& vertex) { return insert(vertex); }
  /// @brief Adds a vertex (moved in).
  /// @return False if it was already present.
  bool add_vertex(Vertex&& vertex) { return insert(std::move(vertex)); }
  /// @brief Removes a vertex and its incident edges.
  /// @return False if it was absent.
  bool remove_vertex(const Vertex& vertex) {
    const auto id = ids_.id(vertex);
    if (id == SIZE_MAX) return false;
    base::check(datamunge_dstruct_UndirectedGraph_remove_vertex(handle_.get(), id));
    ids_.erase(id);
    return true;
  }
  /// @brief Whether @p vertex is present.
  [[nodiscard]] bool has_vertex(const Vertex& vertex) const { return ids_.contains(vertex); }
  /// @brief Adds edge {a, b}, adding missing vertices first.
  /// @return False if the edge was already present.
  bool add_edge(const Vertex& a, const Vertex& b) {
    add_vertex(a);
    add_vertex(b);
    int added = 0;
    base::check(datamunge_dstruct_UndirectedGraph_add_edge(handle_.get(), ids_.id(a), ids_.id(b), &added));
    return added != 0;
  }
  /// @brief Removes edge {a, b}.
  /// @return False if it was absent.
  bool remove_edge(const Vertex& a, const Vertex& b) {
    int removed = 0;
    base::check(datamunge_dstruct_UndirectedGraph_remove_edge(handle_.get(), ids_.id(a), ids_.id(b), &removed));
    return removed != 0;
  }
  /// @brief Whether edge {a, b} exists.
  [[nodiscard]] bool has_edge(const Vertex& a, const Vertex& b) const {
    return datamunge_dstruct_UndirectedGraph_has_edge(handle_.get(), ids_.id(a), ids_.id(b)) != 0;
  }
  /// @brief The vertices in insertion order.
  [[nodiscard]] std::vector<Vertex> vertices() const { return ids_.values(); }
  /// @brief The vertex's neighbors, in insertion order.
  /// @throws std::out_of_range "UndirectedGraph vertex not found".
  [[nodiscard]] std::vector<Vertex> neighbors(const Vertex& vertex) const {
    const std::size_t* ids = nullptr;
    std::size_t count = 0;
    base::check(datamunge_dstruct_UndirectedGraph_neighbors(handle_.get(), ids_.id(vertex), &ids, &count));
    return ids_.map(ids, count);
  }
  /// @brief Number of incident edge ends (a self-loop counts once).
  /// @throws std::out_of_range "UndirectedGraph vertex not found".
  [[nodiscard]] size_type degree(const Vertex& vertex) const { return neighbors(vertex).size(); }
  /// @brief Breadth-first order from @p start.
  /// @throws std::out_of_range "UndirectedGraph vertex not found".
  [[nodiscard]] std::vector<Vertex> bfs(const Vertex& start) const {
    const auto id = ids_.id(start);
    return detail::traverse(ids_, [&](std::size_t* order, std::size_t* count) {
      return datamunge_dstruct_UndirectedGraph_bfs(handle_.get(), id, order, count);
    });
  }
  /// @brief Depth-first preorder from @p start.
  /// @throws std::out_of_range "UndirectedGraph vertex not found".
  [[nodiscard]] std::vector<Vertex> dfs(const Vertex& start) const {
    const auto id = ids_.id(start);
    return detail::traverse(ids_, [&](std::size_t* order, std::size_t* count) {
      return datamunge_dstruct_UndirectedGraph_dfs(handle_.get(), id, order, count);
    });
  }
  /// @brief Whether src and dst are connected (always for src == dst).
  /// @throws std::out_of_range "UndirectedGraph vertex not found".
  [[nodiscard]] bool contains_path(const Vertex& src, const Vertex& dst) const {
    int result = 0;
    base::check(datamunge_dstruct_UndirectedGraph_contains_path(handle_.get(), ids_.id(src), ids_.id(dst), &result));
    return result != 0;
  }
  /// @brief The graph's connected components, each as a vector of vertices in BFS-visit
  ///        order; components themselves appear in vertices() order.
  [[nodiscard]] std::vector<std::vector<Vertex>> connected_components() const {
    return detail::components(ids_, [&](std::size_t* order, std::size_t* offsets, std::size_t* count) {
      return datamunge_dstruct_UndirectedGraph_connected_components(handle_.get(), order, offsets, count);
    });
  }
  /// @brief True if the graph contains a cycle (a self-loop, or two distinct paths between
  ///        some pair of vertices) in any component.
  [[nodiscard]] bool has_cycle() const {
    int result = 0;
    base::check(datamunge_dstruct_UndirectedGraph_has_cycle(handle_.get(), &result));
    return result != 0;
  }

 private:
  using Handle = detail::CopyHandle<datamunge_dstruct_UndirectedGraph, &datamunge_dstruct_UndirectedGraph_free,
                                    &datamunge_dstruct_UndirectedGraph_copy>;
  static Handle create() {
    datamunge_dstruct_UndirectedGraph* g = nullptr;
    base::check(datamunge_dstruct_UndirectedGraph_create(&g));
    return Handle(g);
  }
  template <class V>
  bool insert(V&& vertex) {
    if (ids_.contains(vertex)) return false;
    auto* g = handle_.get();
    ids_.append(
        std::forward<V>(vertex), [g] { std::size_t id = 0; return datamunge_dstruct_UndirectedGraph_add_vertex(g, &id); },
        [g](std::size_t id) { (void)datamunge_dstruct_UndirectedGraph_remove_vertex(g, id); });
    return true;
  }
  Handle handle_;
  detail::VertexIds<Vertex> ids_;
};

} // namespace datamunge::dstruct
