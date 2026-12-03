#pragma once
/// @file directed_graph.hpp
/// @brief Directed graph over arbitrary hashable vertex values, backed by the C
///        datamunge_dstruct_DirectedGraph (vertex values map to C ids in insertion order).

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

#include <datamunge/dstruct/graph_detail.hpp>

namespace datamunge::dstruct {

/// @brief Directed graph without parallel edges; self-loops allowed.
/// @tparam Vertex Vertex value type (needs std::hash and operator==).
template <typename Vertex>
class DirectedGraph {
 public:
  using vertex_type = Vertex;      ///< Vertex value type.
  using size_type   = std::size_t; ///< Count type.

  /// @brief An empty graph.
  DirectedGraph() : handle_(create()) {}
  /// @brief A graph with the listed vertices and no edges.
  DirectedGraph(std::initializer_list<Vertex> vertices) : DirectedGraph() {
    for (const auto& vertex : vertices) add_vertex(vertex);
  }
  /// @brief A graph with the given vertices and no edges.
  explicit DirectedGraph(const std::vector<Vertex>& vertices) : DirectedGraph() {
    for (const auto& vertex : vertices) add_vertex(vertex);
  }

  /// @brief Whether the graph has no vertices.
  [[nodiscard]] bool empty() const { return ids_.size() == 0; }
  /// @brief Number of vertices.
  [[nodiscard]] size_type vertex_count() const { return ids_.size(); }
  /// @brief Number of edges.
  [[nodiscard]] size_type edge_count() const { return datamunge_dstruct_DirectedGraph_edge_count(handle_.get()); }
  /// @brief Removes every vertex and edge.
  void clear() {
    datamunge_dstruct_DirectedGraph_clear(handle_.get());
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
    base::check(datamunge_dstruct_DirectedGraph_remove_vertex(handle_.get(), id));
    ids_.erase(id);
    return true;
  }
  /// @brief Whether @p vertex is present.
  [[nodiscard]] bool has_vertex(const Vertex& vertex) const { return ids_.contains(vertex); }
  /// @brief Adds edge src -> dst, adding missing vertices first.
  /// @return False if the edge was already present.
  bool add_edge(const Vertex& src, const Vertex& dst) {
    add_vertex(src);
    add_vertex(dst);
    int added = 0;
    base::check(datamunge_dstruct_DirectedGraph_add_edge(handle_.get(), ids_.id(src), ids_.id(dst), &added));
    return added != 0;
  }
  /// @brief Removes edge src -> dst.
  /// @return False if it was absent.
  bool remove_edge(const Vertex& src, const Vertex& dst) {
    int removed = 0;
    base::check(datamunge_dstruct_DirectedGraph_remove_edge(handle_.get(), ids_.id(src), ids_.id(dst), &removed));
    return removed != 0;
  }
  /// @brief Whether edge src -> dst exists.
  [[nodiscard]] bool has_edge(const Vertex& src, const Vertex& dst) const {
    return datamunge_dstruct_DirectedGraph_has_edge(handle_.get(), ids_.id(src), ids_.id(dst)) != 0;
  }
  /// @brief The vertices in insertion order.
  [[nodiscard]] std::vector<Vertex> vertices() const { return ids_.values(); }
  /// @brief Heads of the vertex's outgoing edges, in insertion order.
  /// @throws std::out_of_range "DirectedGraph vertex not found".
  [[nodiscard]] std::vector<Vertex> outgoing_neighbors(const Vertex& vertex) const {
    return adjacency(vertex, &datamunge_dstruct_DirectedGraph_outgoing);
  }
  /// @brief Tails of the vertex's incoming edges, in insertion order.
  /// @throws std::out_of_range "DirectedGraph vertex not found".
  [[nodiscard]] std::vector<Vertex> incoming_neighbors(const Vertex& vertex) const {
    return adjacency(vertex, &datamunge_dstruct_DirectedGraph_incoming);
  }
  /// @brief Number of outgoing edges.
  /// @throws std::out_of_range "DirectedGraph vertex not found".
  [[nodiscard]] size_type out_degree(const Vertex& vertex) const { return outgoing_neighbors(vertex).size(); }
  /// @brief Number of incoming edges.
  /// @throws std::out_of_range "DirectedGraph vertex not found".
  [[nodiscard]] size_type in_degree(const Vertex& vertex) const { return incoming_neighbors(vertex).size(); }
  /// @brief Breadth-first order from @p start.
  /// @throws std::out_of_range "DirectedGraph vertex not found".
  [[nodiscard]] std::vector<Vertex> bfs(const Vertex& start) const {
    const auto id = ids_.id(start);
    return detail::traverse(ids_, [&](std::size_t* order, std::size_t* count) {
      return datamunge_dstruct_DirectedGraph_bfs(handle_.get(), id, order, count);
    });
  }
  /// @brief Depth-first preorder from @p start.
  /// @throws std::out_of_range "DirectedGraph vertex not found".
  [[nodiscard]] std::vector<Vertex> dfs(const Vertex& start) const {
    const auto id = ids_.id(start);
    return detail::traverse(ids_, [&](std::size_t* order, std::size_t* count) {
      return datamunge_dstruct_DirectedGraph_dfs(handle_.get(), id, order, count);
    });
  }
  /// @brief Whether dst is reachable from src (always for src == dst).
  /// @throws std::out_of_range "DirectedGraph vertex not found".
  [[nodiscard]] bool contains_path(const Vertex& src, const Vertex& dst) const {
    int result = 0;
    base::check(datamunge_dstruct_DirectedGraph_contains_path(handle_.get(), ids_.id(src), ids_.id(dst), &result));
    return result != 0;
  }
  /// @brief The graph with every edge reversed.
  [[nodiscard]] DirectedGraph transpose() const {
    datamunge_dstruct_DirectedGraph* t = nullptr;
    base::check(datamunge_dstruct_DirectedGraph_transpose(handle_.get(), &t));
    DirectedGraph result(Handle(t), ids_);
    return result;
  }
  /// @brief Kahn topological order (ready vertices in insertion order).
  /// @throws std::invalid_argument "DirectedGraph::topological_sort requires an acyclic graph".
  [[nodiscard]] std::vector<Vertex> topological_sort() const {
    std::vector<std::size_t> order(ids_.size() + 1);
    base::check(datamunge_dstruct_DirectedGraph_topological_sort(handle_.get(), order.data()));
    return ids_.map(order.data(), ids_.size());
  }

 private:
  using Handle = detail::CopyHandle<datamunge_dstruct_DirectedGraph, &datamunge_dstruct_DirectedGraph_free,
                                    &datamunge_dstruct_DirectedGraph_copy>;
  DirectedGraph(Handle handle, const detail::VertexIds<Vertex>& ids) : handle_(std::move(handle)), ids_(ids) {}
  static Handle create() {
    datamunge_dstruct_DirectedGraph* g = nullptr;
    base::check(datamunge_dstruct_DirectedGraph_create(&g));
    return Handle(g);
  }
  template <class V>
  bool insert(V&& vertex) {
    if (ids_.contains(vertex)) return false;
    auto* g = handle_.get();
    ids_.append(
        std::forward<V>(vertex), [g] { std::size_t id = 0; return datamunge_dstruct_DirectedGraph_add_vertex(g, &id); },
        [g](std::size_t id) { (void)datamunge_dstruct_DirectedGraph_remove_vertex(g, id); });
    return true;
  }
  template <class Fn>
  std::vector<Vertex> adjacency(const Vertex& vertex, Fn fn) const {
    const std::size_t* ids = nullptr;
    std::size_t count = 0;
    base::check(fn(handle_.get(), ids_.id(vertex), &ids, &count));
    return ids_.map(ids, count);
  }
  Handle handle_;
  detail::VertexIds<Vertex> ids_;
};

} // namespace datamunge::dstruct
