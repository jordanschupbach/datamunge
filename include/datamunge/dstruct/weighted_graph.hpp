#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cstdint>
#include <type_traits>
#include <datamunge/dstruct/graph_detail.hpp>

namespace datamunge::dstruct {

/// @brief A graph with weighted edges, usable as either directed or undirected (chosen once
///        at construction). Separate from DirectedGraph/UndirectedGraph (which are simpler,
///        unweighted, and don't carry this class's algorithmic machinery) rather than adding
///        weights to those -- keeps both simpler classes' tested behavior untouched.
namespace detail {
/// @brief Whether Weight has C weighted-graph kernels (double, float, int64_t, int32_t).
template <class Weight>
inline constexpr bool weighted_graph_c = std::is_same_v<Weight, double> || std::is_same_v<Weight, float> ||
                                         std::is_same_v<Weight, std::int64_t> || std::is_same_v<Weight, std::int32_t>;

/// @brief The C weighted-graph functions for weight type W.
template <class W>
struct WeightedGraphC;
/// @brief Specializes WeightedGraphC<TYPE> for suffix S.
#define DATAMUNGE_WEIGHTED_GRAPH_C(TYPE, S)                                                              \
  template <>                                                                                            \
  struct WeightedGraphC<TYPE> {                                                                          \
    using graph = datamunge_dstruct_WeightedGraph_##S;                                                   \
    static constexpr auto create = &datamunge_dstruct_WeightedGraph_##S##_create;                         \
    static constexpr auto copy = &datamunge_dstruct_WeightedGraph_##S##_copy;                             \
    static constexpr auto free = &datamunge_dstruct_WeightedGraph_##S##_free;                             \
    static constexpr auto edge_count = &datamunge_dstruct_WeightedGraph_##S##_edge_count;                 \
    static constexpr auto clear = &datamunge_dstruct_WeightedGraph_##S##_clear;                           \
    static constexpr auto add_vertex = &datamunge_dstruct_WeightedGraph_##S##_add_vertex;                 \
    static constexpr auto remove_vertex = &datamunge_dstruct_WeightedGraph_##S##_remove_vertex;           \
    static constexpr auto add_edge = &datamunge_dstruct_WeightedGraph_##S##_add_edge;                     \
    static constexpr auto remove_edge = &datamunge_dstruct_WeightedGraph_##S##_remove_edge;               \
    static constexpr auto has_edge = &datamunge_dstruct_WeightedGraph_##S##_has_edge;                     \
    static constexpr auto edge_weight = &datamunge_dstruct_WeightedGraph_##S##_edge_weight;               \
    static constexpr auto neighbors = &datamunge_dstruct_WeightedGraph_##S##_neighbors;                   \
    static constexpr auto dijkstra = &datamunge_dstruct_WeightedGraph_##S##_dijkstra;                     \
    static constexpr auto bellman_ford = &datamunge_dstruct_WeightedGraph_##S##_bellman_ford;             \
    static constexpr auto floyd_warshall = &datamunge_dstruct_WeightedGraph_##S##_floyd_warshall;         \
    static constexpr auto minimum_spanning_tree = &datamunge_dstruct_WeightedGraph_##S##_minimum_spanning_tree; \
    static constexpr auto connected_components = &datamunge_dstruct_WeightedGraph_##S##_connected_components; \
    static constexpr auto strongly_connected_components =                                                \
        &datamunge_dstruct_WeightedGraph_##S##_strongly_connected_components;                            \
    static constexpr auto has_cycle = &datamunge_dstruct_WeightedGraph_##S##_has_cycle;                   \
  }
DATAMUNGE_WEIGHTED_GRAPH_C(double, f64);
DATAMUNGE_WEIGHTED_GRAPH_C(float, f32);
DATAMUNGE_WEIGHTED_GRAPH_C(std::int64_t, i64);
DATAMUNGE_WEIGHTED_GRAPH_C(std::int32_t, i32);
#undef DATAMUNGE_WEIGHTED_GRAPH_C
}  // namespace detail

/// @brief Weighted directed or undirected graph over hashable vertex values.
///
/// For Weight in {double, float, int64_t, int32_t} (the default double included) the graph and
/// its algorithms run on the C datamunge_dstruct_WeightedGraph_S; other weight types use this
/// generic C++ implementation (a C++-only capability). Both give the same results.
/// @tparam Vertex Vertex value type (needs std::hash and operator==; dijkstra also operator<).
/// @tparam Weight Edge weight type.
/// @tparam Native Selects the C-backed specialization (leave defaulted).
template <typename Vertex, typename Weight = double, bool Native = detail::weighted_graph_c<Weight>>
class WeightedGraph {
 public:
  using vertex_type = Vertex;
  using weight_type = Weight;
  using size_type = std::size_t;

  explicit WeightedGraph(bool directed = true) : directed_(directed) {}

  WeightedGraph(std::initializer_list<Vertex> vertices, bool directed = true) : directed_(directed) {
    for (const auto& vertex : vertices) {
      add_vertex(vertex);
    }
  }

  WeightedGraph(const std::vector<Vertex>& vertices, bool directed = true) : directed_(directed) {
    for (const auto& vertex : vertices) {
      add_vertex(vertex);
    }
  }

  [[nodiscard]] bool directed() const { return directed_; }
  [[nodiscard]] bool empty() const { return vertices_.empty(); }
  [[nodiscard]] size_type vertex_count() const { return vertices_.size(); }
  [[nodiscard]] size_type edge_count() const { return edge_count_; }

  void clear() {
    vertices_.clear();
    vertex_index_.clear();
    adjacency_.clear();
    edge_count_ = 0;
  }

  bool add_vertex(const Vertex& vertex) {
    if (has_vertex(vertex)) {
      return false;
    }
    vertex_index_.emplace(vertex, vertices_.size());
    vertices_.push_back(vertex);
    adjacency_.emplace(vertex, std::vector<std::pair<Vertex, Weight>>{});
    return true;
  }

  bool remove_vertex(const Vertex& vertex) {
    if (!has_vertex(vertex)) {
      return false;
    }

    if (directed_) {
      edge_count_ -= adjacency_.at(vertex).size(); // outgoing edges from vertex (including a self-loop, if any)
      for (const auto& src : vertices_) {
        if (src == vertex) {
          continue;
        }
        auto& list = adjacency_.at(src);
        const auto before = list.size();
        erase_to(list, vertex);
        edge_count_ -= (before - list.size()); // incoming edges to vertex
      }
    } else {
      for (const auto& [neighbor, weight] : adjacency_.at(vertex)) {
        (void)weight;
        if (neighbor == vertex) {
          continue;
        }
        erase_to(adjacency_.at(neighbor), vertex);
      }
      edge_count_ -= adjacency_.at(vertex).size();
    }

    adjacency_.erase(vertex);
    const auto removed_index = vertex_index_.at(vertex);
    vertex_index_.erase(vertex);
    vertices_.erase(vertices_.begin() + static_cast<std::ptrdiff_t>(removed_index));
    for (size_type i = removed_index; i < vertices_.size(); ++i) vertex_index_.at(vertices_[i]) = i;
    return true;
  }

  [[nodiscard]] bool has_vertex(const Vertex& vertex) const { return vertex_index_.find(vertex) != vertex_index_.end(); }

  /// @brief Replaces the weight if the edge already exists (rather than rejecting the call,
  ///        unlike DirectedGraph/UndirectedGraph's add_edge -- weights are the whole point
  ///        of this class, so re-adding with a new weight is the natural way to update one).
  bool add_edge(const Vertex& src, const Vertex& dst, const Weight& weight) {
    add_vertex(src);
    add_vertex(dst);

    auto& forward = adjacency_.at(src);
    const auto it = std::find_if(forward.begin(), forward.end(), [&](const auto& p) { return p.first == dst; });
    const bool is_new = (it == forward.end());
    if (is_new) {
      forward.emplace_back(dst, weight);
    } else {
      it->second = weight;
    }

    if (!directed_ && src != dst) {
      auto& backward = adjacency_.at(dst);
      const auto bit = std::find_if(backward.begin(), backward.end(), [&](const auto& p) { return p.first == src; });
      if (bit == backward.end()) {
        backward.emplace_back(src, weight);
      } else {
        bit->second = weight;
      }
    }

    if (is_new) ++edge_count_;
    return is_new;
  }

  bool remove_edge(const Vertex& src, const Vertex& dst) {
    if (!has_edge(src, dst)) {
      return false;
    }
    erase_to(adjacency_.at(src), dst);
    if (!directed_ && src != dst) {
      erase_to(adjacency_.at(dst), src);
    }
    --edge_count_;
    return true;
  }

  [[nodiscard]] bool has_edge(const Vertex& src, const Vertex& dst) const {
    const auto it = adjacency_.find(src);
    if (it == adjacency_.end()) {
      return false;
    }
    const auto& list = it->second;
    return std::find_if(list.begin(), list.end(), [&](const auto& p) { return p.first == dst; }) != list.end();
  }

  [[nodiscard]] Weight edge_weight(const Vertex& src, const Vertex& dst) const {
    const auto& list = adjacency_for(src);
    const auto it = std::find_if(list.begin(), list.end(), [&](const auto& p) { return p.first == dst; });
    if (it == list.end()) {
      throw std::out_of_range("WeightedGraph::edge_weight: no such edge");
    }
    return it->second;
  }

  [[nodiscard]] std::vector<Vertex> vertices() const { return vertices_; }

  /// @brief Outgoing neighbors if directed(); all incident neighbors if !directed().
  [[nodiscard]] std::vector<Vertex> neighbors(const Vertex& vertex) const {
    std::vector<Vertex> result;
    for (const auto& [neighbor, weight] : adjacency_for(vertex)) {
      (void)weight;
      result.push_back(neighbor);
    }
    return result;
  }

  struct ShortestPaths {
    /// @brief Only contains entries for vertices reachable from the source (the source
    ///        itself maps to 0).
    std::unordered_map<Vertex, Weight> distance;
    /// @brief The predecessor of every reachable, non-source vertex on its shortest path.
    std::unordered_map<Vertex, Vertex> predecessor;

    /// @brief Reconstructs the shortest path to @p target as a vertex sequence starting at
    ///        the source, or an empty vector if @p target isn't reachable.
    [[nodiscard]] std::vector<Vertex> path_to(const Vertex& target) const {
      if (distance.find(target) == distance.end()) {
        return {};
      }
      std::vector<Vertex> path{target};
      Vertex current = target;
      while (predecessor.find(current) != predecessor.end()) {
        current = predecessor.at(current);
        path.push_back(current);
      }
      std::reverse(path.begin(), path.end());
      return path;
    }
  };

  /// @brief Dijkstra's algorithm. Throws std::invalid_argument if any edge has a negative
  ///        weight (use bellman_ford() instead).
  [[nodiscard]] ShortestPaths dijkstra(const Vertex& source) const {
    require_vertex(source);
    for (const auto& v : vertices_) {
      for (const auto& [neighbor, weight] : adjacency_.at(v)) {
        (void)neighbor;
        if (weight < Weight{}) {
          throw std::invalid_argument("WeightedGraph::dijkstra: negative edge weight (use bellman_ford instead)");
        }
      }
    }

    using QueueEntry = std::pair<Weight, Vertex>;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<>> frontier;

    ShortestPaths result;
    result.distance.emplace(source, Weight{});
    frontier.emplace(Weight{}, source);

    std::unordered_map<Vertex, bool> finalized;
    while (!frontier.empty()) {
      const auto [dist, current] = frontier.top();
      frontier.pop();
      if (finalized.find(current) != finalized.end()) {
        continue;
      }
      finalized.emplace(current, true);

      for (const auto& [neighbor, weight] : adjacency_.at(current)) {
        const Weight candidate = dist + weight;
        const auto it = result.distance.find(neighbor);
        if (it == result.distance.end() || candidate < it->second) {
          result.distance[neighbor] = candidate;
          result.predecessor[neighbor] = current;
          frontier.emplace(candidate, neighbor);
        }
      }
    }

    return result;
  }

  /// @brief Same computation as dijkstra(), but returned as (vertex, distance) pairs in
  ///        vertices() order rather than an unordered_map -- a binding-friendly shape (plain
  ///        vector<pair<>>, using the same std_pair/std_vector machinery already relied on
  ///        elsewhere) for language bindings where std::unordered_map isn't cleanly exposed.
  [[nodiscard]] std::vector<std::pair<Vertex, Weight>> dijkstra_distances(const Vertex& source) const {
    const auto result = dijkstra(source);
    std::vector<std::pair<Vertex, Weight>> out;
    out.reserve(result.distance.size());
    for (const auto& v : vertices_) {
      const auto it = result.distance.find(v);
      if (it != result.distance.end()) out.emplace_back(v, it->second);
    }
    return out;
  }

  struct BellmanFordResult : ShortestPaths {
    /// @brief True if a negative-weight cycle reachable from the source exists, in which
    ///        case distance/predecessor are not meaningful (shortest paths are undefined).
    bool has_negative_cycle{false};
  };

  [[nodiscard]] BellmanFordResult bellman_ford(const Vertex& source) const {
    require_vertex(source);

    BellmanFordResult result;
    result.distance.emplace(source, Weight{});

    const auto relax_once = [&]() {
      bool changed = false;
      for (const auto& src : vertices_) {
        const auto src_it = result.distance.find(src);
        if (src_it == result.distance.end()) {
          continue;
        }
        for (const auto& [dst, weight] : adjacency_.at(src)) {
          const Weight candidate = src_it->second + weight;
          const auto dst_it = result.distance.find(dst);
          if (dst_it == result.distance.end() || candidate < dst_it->second) {
            result.distance[dst] = candidate;
            result.predecessor[dst] = src;
            changed = true;
          }
        }
      }
      return changed;
    };

    for (size_type i = 0; i + 1 < vertices_.size(); ++i) {
      if (!relax_once()) break;
    }
    // One more full pass: if anything still improves, a negative cycle is reachable.
    result.has_negative_cycle = relax_once();

    return result;
  }

  /// @brief Same computation as bellman_ford(), but returned as (vertex, distance) pairs in
  ///        vertices() order rather than an unordered_map -- see dijkstra_distances() for why.
  ///        Empty (with has_negative_cycle() separately reporting the reason) when a negative
  ///        cycle makes the distances themselves meaningless.
  [[nodiscard]] std::vector<std::pair<Vertex, Weight>> bellman_ford_distances(const Vertex& source) const {
    const auto result = bellman_ford(source);
    std::vector<std::pair<Vertex, Weight>> out;
    if (result.has_negative_cycle) return out;
    out.reserve(result.distance.size());
    for (const auto& v : vertices_) {
      const auto it = result.distance.find(v);
      if (it != result.distance.end()) out.emplace_back(v, it->second);
    }
    return out;
  }

  [[nodiscard]] bool bellman_ford_has_negative_cycle(const Vertex& source) const {
    return bellman_ford(source).has_negative_cycle;
  }

  /// @brief All-pairs shortest distances (Floyd-Warshall). Unreachable pairs are simply
  ///        absent from the returned map's inner maps.
  [[nodiscard]] std::unordered_map<Vertex, std::unordered_map<Vertex, Weight>> floyd_warshall() const {
    std::unordered_map<Vertex, std::unordered_map<Vertex, Weight>> dist;
    for (const auto& v : vertices_) dist[v][v] = Weight{};
    for (const auto& src : vertices_) {
      for (const auto& [dst, weight] : adjacency_.at(src)) {
        // Look up via find() (never operator[]) before deciding to insert/update: operator[]
        // would default-construct a 0-valued entry as a side effect of merely checking
        // whether one exists, making the "existing" check below vacuously true forever.
        const auto existing = dist[src].find(dst);
        if (existing == dist[src].end() || weight < existing->second) dist[src][dst] = weight;
      }
    }

    for (const auto& k : vertices_) {
      for (const auto& i : vertices_) {
        const auto ik_it = dist[i].find(k);
        if (ik_it == dist[i].end()) continue;
        // Copy the value out rather than keeping the iterator: the j-loop below mutates
        // dist[i] (possibly rehashing it), which would invalidate an iterator held across
        // those mutations for the rest of this i-iteration.
        const Weight ik = ik_it->second;
        for (const auto& j : vertices_) {
          const auto kj_it = dist[k].find(j);
          if (kj_it == dist[k].end()) continue;
          const Weight candidate = ik + kj_it->second;
          auto& row = dist[i];
          const auto ij_it = row.find(j);
          if (ij_it == row.end() || candidate < ij_it->second) row[j] = candidate;
        }
      }
    }

    return dist;
  }

  /// @brief Kruskal's minimum spanning tree/forest, as a new undirected WeightedGraph
  ///        containing every vertex and the selected edges. Throws std::logic_error if
  ///        directed() (MST is only defined for undirected graphs).
  [[nodiscard]] WeightedGraph minimum_spanning_tree() const {
    if (directed_) {
      throw std::logic_error("WeightedGraph::minimum_spanning_tree: only defined for undirected graphs");
    }

    struct Edge {
      Vertex a, b;
      Weight weight;
    };
    std::vector<Edge> edges;
    // vertex_index_ gives a stable arbitrary total order, used purely to avoid double-adding
    // each undirected edge once from each endpoint (Vertex itself need not be orderable, so
    // this can't just compare a < b directly).
    for (const auto& src : vertices_) {
      for (const auto& [dst, weight] : adjacency_.at(src)) {
        if (vertex_index_.at(src) <= vertex_index_.at(dst)) edges.push_back({src, dst, weight});
      }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge& x, const Edge& y) { return x.weight < y.weight; });

    std::unordered_map<Vertex, Vertex> parent;
    for (const auto& v : vertices_) parent[v] = v;
    const auto find_root = [&](Vertex v) {
      while (parent[v] != v) v = parent[v];
      return v;
    };

    WeightedGraph mst(vertices_, /*directed=*/false);
    for (const auto& e : edges) {
      const Vertex ra = find_root(e.a);
      const Vertex rb = find_root(e.b);
      if (ra == rb) continue;
      parent[ra] = rb;
      mst.add_edge(e.a, e.b, e.weight);
    }
    return mst;
  }

  /// @brief Connected components (ignoring weights). Throws std::logic_error if directed()
  ///        (use strongly_connected_components() instead).
  [[nodiscard]] std::vector<std::vector<Vertex>> connected_components() const {
    if (directed_) {
      throw std::logic_error("WeightedGraph::connected_components: only defined for undirected graphs; "
                              "use strongly_connected_components() for a directed graph");
    }

    std::unordered_map<Vertex, bool> visited;
    std::vector<std::vector<Vertex>> components;
    for (const auto& start : vertices_) {
      if (visited.find(start) != visited.end()) continue;
      std::vector<Vertex> component;
      std::vector<Vertex> stack{start};
      visited.emplace(start, true);
      while (!stack.empty()) {
        Vertex current = std::move(stack.back());
        stack.pop_back();
        component.push_back(current);
        for (const auto& [neighbor, weight] : adjacency_.at(current)) {
          (void)weight;
          if (visited.find(neighbor) == visited.end()) {
            visited.emplace(neighbor, true);
            stack.push_back(neighbor);
          }
        }
      }
      components.push_back(std::move(component));
    }
    return components;
  }

  /// @brief Strongly connected components (Tarjan's algorithm), each as a vector of
  ///        vertices; components are returned in reverse-topological order (a component with
  ///        no edges leaving it to another component comes first). Throws std::logic_error
  ///        if !directed() (use connected_components() instead).
  [[nodiscard]] std::vector<std::vector<Vertex>> strongly_connected_components() const {
    if (!directed_) {
      throw std::logic_error("WeightedGraph::strongly_connected_components: only defined for directed graphs; "
                              "use connected_components() for an undirected graph");
    }

    TarjanState state;
    std::vector<std::vector<Vertex>> result;
    for (const auto& v : vertices_) {
      if (state.index.find(v) == state.index.end()) {
        tarjan_strongconnect(v, state, result);
      }
    }
    return result;
  }

  /// @brief True if the graph contains a cycle: a self-loop (either kind), or -- for a
  ///        directed graph, a directed cycle (found via 3-color DFS); for an undirected
  ///        graph, two distinct paths between some pair of vertices.
  [[nodiscard]] bool has_cycle() const {
    for (const auto& v : vertices_) {
      if (has_edge(v, v)) return true;
    }

    if (directed_) {
      std::unordered_map<Vertex, int> color; // 0 = white (unvisited), 1 = gray (on stack), 2 = black (done)
      for (const auto& start : vertices_) {
        if (color.find(start) == color.end() && has_directed_cycle_from(start, color)) return true;
      }
      return false;
    }

    std::unordered_map<Vertex, bool> visited;
    for (const auto& start : vertices_) {
      if (visited.find(start) != visited.end()) continue;
      if (has_undirected_cycle_from(start, visited)) return true;
    }
    return false;
  }

 private:
  bool directed_;
  std::vector<Vertex> vertices_;
  std::unordered_map<Vertex, size_type> vertex_index_;
  std::unordered_map<Vertex, std::vector<std::pair<Vertex, Weight>>> adjacency_;
  size_type edge_count_ = 0;

  static void erase_to(std::vector<std::pair<Vertex, Weight>>& list, const Vertex& target) {
    const auto it = std::find_if(list.begin(), list.end(), [&](const auto& p) { return p.first == target; });
    if (it != list.end()) list.erase(it);
  }

  void require_vertex(const Vertex& vertex) const {
    if (!has_vertex(vertex)) throw std::out_of_range("WeightedGraph vertex not found");
  }

  [[nodiscard]] const std::vector<std::pair<Vertex, Weight>>& adjacency_for(const Vertex& vertex) const {
    const auto it = adjacency_.find(vertex);
    if (it == adjacency_.end()) throw std::out_of_range("WeightedGraph vertex not found");
    return it->second;
  }

  // Mark-at-push-time iterative DFS, same reasoning as UndirectedGraph::has_cycle_from.
  [[nodiscard]] bool has_undirected_cycle_from(const Vertex& start, std::unordered_map<Vertex, bool>& visited) const {
    std::vector<std::pair<Vertex, Vertex>> stack{{start, start}};
    visited.emplace(start, true);
    while (!stack.empty()) {
      auto [current, parent] = stack.back();
      stack.pop_back();
      bool skipped_parent_edge = false;
      for (const auto& [neighbor, weight] : adjacency_.at(current)) {
        (void)weight;
        if (!skipped_parent_edge && neighbor == parent && current != start) {
          skipped_parent_edge = true;
          continue;
        }
        if (visited.find(neighbor) != visited.end()) return true;
        visited.emplace(neighbor, true);
        stack.emplace_back(neighbor, current);
      }
    }
    return false;
  }

  // Recursive 3-color DFS for directed-cycle detection: a gray (on-stack) neighbor means a
  // back edge, i.e. a cycle. Recursive (not iterative) since the natural iterative
  // formulation needs an explicit "child iterator position" per stack frame to correctly
  // pop back to gray->black -- the recursive version is far less error-prone to get right,
  // and graphs deep enough to matter for stack size aren't this class's target use case.
  [[nodiscard]] bool has_directed_cycle_from(const Vertex& v, std::unordered_map<Vertex, int>& color) const {
    color[v] = 1;
    for (const auto& [neighbor, weight] : adjacency_.at(v)) {
      (void)weight;
      const auto it = color.find(neighbor);
      if (it == color.end()) {
        if (has_directed_cycle_from(neighbor, color)) return true;
      } else if (it->second == 1) {
        return true;
      }
    }
    color[v] = 2;
    return false;
  }

  struct TarjanState {
    std::unordered_map<Vertex, size_type> index;
    std::unordered_map<Vertex, size_type> low_link;
    std::unordered_map<Vertex, bool> on_stack;
    std::vector<Vertex> stack;
    size_type next_index{0};
  };

  void tarjan_strongconnect(const Vertex& v, TarjanState& state, std::vector<std::vector<Vertex>>& result) const {
    state.index[v] = state.next_index;
    state.low_link[v] = state.next_index;
    ++state.next_index;
    state.stack.push_back(v);
    state.on_stack[v] = true;

    for (const auto& [neighbor, weight] : adjacency_.at(v)) {
      (void)weight;
      if (state.index.find(neighbor) == state.index.end()) {
        tarjan_strongconnect(neighbor, state, result);
        state.low_link[v] = std::min(state.low_link[v], state.low_link[neighbor]);
      } else if (state.on_stack[neighbor]) {
        state.low_link[v] = std::min(state.low_link[v], state.index[neighbor]);
      }
    }

    if (state.low_link[v] == state.index[v]) {
      std::vector<Vertex> component;
      Vertex w;
      do {
        w = state.stack.back();
        state.stack.pop_back();
        state.on_stack[w] = false;
        component.push_back(w);
      } while (!(w == v));
      result.push_back(std::move(component));
    }
  }
};

/// @brief Weighted graph on the C datamunge_dstruct_WeightedGraph_S (Weight in {double, float,
///        int64_t, int32_t}); same interface and results as the generic template.
template <typename Vertex, typename Weight>
class WeightedGraph<Vertex, Weight, true> {
  using C = detail::WeightedGraphC<Weight>;
  using Handle = detail::CopyHandle<typename C::graph, C::free, C::copy>;

 public:
  using vertex_type = Vertex;      ///< Vertex value type.
  using weight_type = Weight;      ///< Edge weight type.
  using size_type   = std::size_t; ///< Count type.

  /// @brief An empty graph.
  /// @param directed Whether edges are directed.
  explicit WeightedGraph(bool directed = true) : handle_(create(directed)), directed_(directed) {}
  /// @brief A graph with the listed vertices and no edges.
  WeightedGraph(std::initializer_list<Vertex> vertices, bool directed = true) : WeightedGraph(directed) {
    for (const auto& vertex : vertices) add_vertex(vertex);
  }
  /// @brief A graph with the given vertices and no edges.
  WeightedGraph(const std::vector<Vertex>& vertices, bool directed = true) : WeightedGraph(directed) {
    for (const auto& vertex : vertices) add_vertex(vertex);
  }

  /// @brief Whether edges are directed.
  [[nodiscard]] bool directed() const { return directed_; }
  /// @brief Whether the graph has no vertices.
  [[nodiscard]] bool empty() const { return ids_.size() == 0; }
  /// @brief Number of vertices.
  [[nodiscard]] size_type vertex_count() const { return ids_.size(); }
  /// @brief Number of edges.
  [[nodiscard]] size_type edge_count() const { return C::edge_count(handle_.get()); }
  /// @brief Removes every vertex and edge.
  void clear() {
    C::clear(handle_.get());
    ids_.clear();
  }
  /// @brief Adds a vertex.
  /// @return False if it was already present.
  bool add_vertex(const Vertex& vertex) {
    if (ids_.contains(vertex)) return false;
    auto* g = handle_.get();
    ids_.append(
        vertex, [g] { std::size_t id = 0; return C::add_vertex(g, &id); },
        [g](std::size_t id) { (void)C::remove_vertex(g, id); });
    return true;
  }
  /// @brief Removes a vertex and its incident edges.
  /// @return False if it was absent.
  bool remove_vertex(const Vertex& vertex) {
    const auto id = ids_.id(vertex);
    if (id == SIZE_MAX) return false;
    base::check(C::remove_vertex(handle_.get(), id));
    ids_.erase(id);
    return true;
  }
  /// @brief Whether @p vertex is present.
  [[nodiscard]] bool has_vertex(const Vertex& vertex) const { return ids_.contains(vertex); }
  /// @brief Adds edge src -> dst (both ways when undirected) or replaces its weight; missing
  ///        vertices are added first.
  /// @return True if the edge is new.
  bool add_edge(const Vertex& src, const Vertex& dst, const Weight& weight) {
    add_vertex(src);
    add_vertex(dst);
    int is_new = 0;
    base::check(C::add_edge(handle_.get(), ids_.id(src), ids_.id(dst), weight, &is_new));
    return is_new != 0;
  }
  /// @brief Removes edge src -> dst (both ways when undirected).
  /// @return False if it was absent.
  bool remove_edge(const Vertex& src, const Vertex& dst) {
    int removed = 0;
    base::check(C::remove_edge(handle_.get(), ids_.id(src), ids_.id(dst), &removed));
    return removed != 0;
  }
  /// @brief Whether edge src -> dst exists.
  [[nodiscard]] bool has_edge(const Vertex& src, const Vertex& dst) const {
    return C::has_edge(handle_.get(), ids_.id(src), ids_.id(dst)) != 0;
  }
  /// @brief Weight of edge src -> dst.
  /// @throws std::out_of_range "WeightedGraph vertex not found" or "WeightedGraph::edge_weight: no such edge".
  [[nodiscard]] Weight edge_weight(const Vertex& src, const Vertex& dst) const {
    Weight weight{};
    base::check(C::edge_weight(handle_.get(), ids_.id(src), ids_.id(dst), &weight));
    return weight;
  }
  /// @brief The vertices in insertion order.
  [[nodiscard]] std::vector<Vertex> vertices() const { return ids_.values(); }
  /// @brief Heads of the vertex's edges, in insertion order.
  /// @throws std::out_of_range "WeightedGraph vertex not found".
  [[nodiscard]] std::vector<Vertex> neighbors(const Vertex& vertex) const {
    const std::size_t* ids = nullptr;
    const Weight* weights = nullptr;
    std::size_t count = 0;
    base::check(C::neighbors(handle_.get(), ids_.id(vertex), &ids, &weights, &count));
    return ids_.map(ids, count);
  }

  /// @brief Single-source shortest paths: distances and predecessors of reached vertices.
  struct ShortestPaths {
    std::unordered_map<Vertex, Weight> distance;    ///< Distance of every reached vertex.
    std::unordered_map<Vertex, Vertex> predecessor; ///< Previous vertex on a shortest path.
    /// @brief The path from the source to @p target (empty if unreached).
    [[nodiscard]] std::vector<Vertex> path_to(const Vertex& target) const {
      if (distance.find(target) == distance.end()) return {};
      std::vector<Vertex> path{target};
      Vertex current = target;
      while (predecessor.find(current) != predecessor.end()) {
        current = predecessor.at(current);
        path.push_back(current);
      }
      std::reverse(path.begin(), path.end());
      return path;
    }
  };
  /// @brief Dijkstra from @p source (equal tentative distances settle in operator< order of vertices).
  /// @throws std::out_of_range "WeightedGraph vertex not found".
  /// @throws std::invalid_argument for a negative edge weight.
  [[nodiscard]] ShortestPaths dijkstra(const Vertex& source) const {
    const std::size_t n = ids_.size();
    std::vector<Weight> distance(n + 1);
    std::vector<std::size_t> predecessor(n + 1);
    std::vector<unsigned char> reached(n + 1);
    base::check(C::dijkstra(handle_.get(), ids_.id(source), &vertex_less, const_cast<detail::VertexIds<Vertex>*>(&ids_),
                            distance.data(), predecessor.data(), reached.data()));
    ShortestPaths result;
    fill(result, distance, predecessor, reached);
    return result;
  }
  /// @brief Dijkstra distances as (vertex, distance) pairs in vertices() order (reached only).
  [[nodiscard]] std::vector<std::pair<Vertex, Weight>> dijkstra_distances(const Vertex& source) const {
    return in_vertex_order(dijkstra(source));
  }
  /// @brief Bellman-Ford result: shortest paths plus whether a negative cycle is reachable.
  struct BellmanFordResult : ShortestPaths {
    bool has_negative_cycle{false}; ///< A negative cycle is reachable from the source.
  };
  /// @brief Bellman-Ford from @p source (negative weights allowed).
  /// @throws std::out_of_range "WeightedGraph vertex not found".
  [[nodiscard]] BellmanFordResult bellman_ford(const Vertex& source) const {
    const std::size_t n = ids_.size();
    std::vector<Weight> distance(n + 1);
    std::vector<std::size_t> predecessor(n + 1);
    std::vector<unsigned char> reached(n + 1);
    int negative = 0;
    base::check(C::bellman_ford(handle_.get(), ids_.id(source), distance.data(), predecessor.data(), reached.data(),
                                &negative));
    BellmanFordResult result;
    fill(result, distance, predecessor, reached);
    result.has_negative_cycle = negative != 0;
    return result;
  }
  /// @brief Bellman-Ford distances in vertices() order; empty when a negative cycle is reachable.
  [[nodiscard]] std::vector<std::pair<Vertex, Weight>> bellman_ford_distances(const Vertex& source) const {
    const auto result = bellman_ford(source);
    if (result.has_negative_cycle) return {};
    return in_vertex_order(result);
  }
  /// @brief Whether a negative cycle is reachable from @p source.
  [[nodiscard]] bool bellman_ford_has_negative_cycle(const Vertex& source) const {
    return bellman_ford(source).has_negative_cycle;
  }
  /// @brief All-pairs shortest distances (reachable pairs only).
  [[nodiscard]] std::unordered_map<Vertex, std::unordered_map<Vertex, Weight>> floyd_warshall() const {
    const std::size_t n = ids_.size();
    std::vector<Weight> distance(n * n + 1);
    std::vector<unsigned char> reachable(n * n + 1);
    base::check(C::floyd_warshall(handle_.get(), distance.data(), reachable.data()));
    std::unordered_map<Vertex, std::unordered_map<Vertex, Weight>> dist;
    for (std::size_t i = 0; i < n; ++i) {
      auto& row = dist[ids_.at(i)];
      for (std::size_t j = 0; j < n; ++j)
        if (reachable[i * n + j]) row[ids_.at(j)] = distance[i * n + j];
    }
    return dist;
  }
  /// @brief Kruskal minimum spanning forest (undirected graphs; equal weights keep edge order).
  /// @throws std::logic_error for a directed graph.
  [[nodiscard]] WeightedGraph minimum_spanning_tree() const {
    typename C::graph* tree = nullptr;
    base::check(C::minimum_spanning_tree(handle_.get(), &tree));
    return WeightedGraph(Handle(tree), ids_, false);
  }
  /// @brief Connected components of an undirected graph (depth-first, components in vertices() order).
  /// @throws std::logic_error for a directed graph.
  [[nodiscard]] std::vector<std::vector<Vertex>> connected_components() const {
    return detail::components(ids_, [&](std::size_t* order, std::size_t* offsets, std::size_t* count) {
      return C::connected_components(handle_.get(), order, offsets, count);
    });
  }
  /// @brief Strongly connected components of a directed graph (Tarjan, completion order).
  /// @throws std::logic_error for an undirected graph.
  [[nodiscard]] std::vector<std::vector<Vertex>> strongly_connected_components() const {
    return detail::components(ids_, [&](std::size_t* order, std::size_t* offsets, std::size_t* count) {
      return C::strongly_connected_components(handle_.get(), order, offsets, count);
    });
  }
  /// @brief Whether the graph has a cycle (a self-loop counts).
  [[nodiscard]] bool has_cycle() const {
    int result = 0;
    base::check(C::has_cycle(handle_.get(), &result));
    return result != 0;
  }

 private:
  WeightedGraph(Handle handle, const detail::VertexIds<Vertex>& ids, bool directed)
      : handle_(std::move(handle)), directed_(directed), ids_(ids) {}
  static Handle create(bool directed) {
    typename C::graph* g = nullptr;
    base::check(C::create(directed ? 1 : 0, &g));
    return Handle(g);
  }
  static datamunge_status vertex_less(std::size_t a, std::size_t b, int* result, void* context) {
    return base::guard([&] {
      const auto& ids = *static_cast<const detail::VertexIds<Vertex>*>(context);
      *result = (ids.at(a) < ids.at(b)) ? 1 : 0;
    });
  }
  void fill(ShortestPaths& result, const std::vector<Weight>& distance, const std::vector<std::size_t>& predecessor,
            const std::vector<unsigned char>& reached) const {
    for (std::size_t v = 0; v < ids_.size(); ++v) {
      if (!reached[v]) continue;
      result.distance.emplace(ids_.at(v), distance[v]);
      if (predecessor[v] != SIZE_MAX) result.predecessor.emplace(ids_.at(v), ids_.at(predecessor[v]));
    }
  }
  std::vector<std::pair<Vertex, Weight>> in_vertex_order(const ShortestPaths& result) const {
    std::vector<std::pair<Vertex, Weight>> out;
    out.reserve(result.distance.size());
    for (const auto& v : ids_.values()) {
      const auto it = result.distance.find(v);
      if (it != result.distance.end()) out.emplace_back(v, it->second);
    }
    return out;
  }
  Handle handle_;
  bool directed_;
  detail::VertexIds<Vertex> ids_;
};

} // namespace datamunge::dstruct
