#pragma once
/// @file graph_detail.hpp
/// @brief Internal bridge from the graph templates to the C integer-id graphs of
///        datamunge/dstruct/graph.h: the vertex value <-> id map and output conversion.

#include <datamunge/base/bridge.hpp>
#include <datamunge/dstruct/element.hpp>
#include <datamunge/dstruct/graph.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace datamunge::dstruct::detail {

/// @brief Vertex values in id order plus the reverse index (ids are positions, as in C).
template <class Vertex>
class VertexIds {
 public:
  /// @brief Id of @p vertex, or SIZE_MAX when absent (C then reports "... vertex not found").
  std::size_t id(const Vertex& vertex) const {
    const auto it = index_.find(vertex);
    return it == index_.end() ? SIZE_MAX : it->second;
  }
  /// @brief Whether @p vertex is present.
  bool contains(const Vertex& vertex) const { return index_.find(vertex) != index_.end(); }
  /// @brief Number of vertices.
  std::size_t size() const noexcept { return vertices_.size(); }
  /// @brief The vertices in id order.
  const std::vector<Vertex>& values() const noexcept { return vertices_; }
  /// @brief The vertex with id @p id.
  const Vertex& at(std::size_t id) const { return vertices_[id]; }

  /// @brief Records a new vertex already appended to the C graph by @p add_c (undone if this throws).
  /// @param vertex The value (copied or moved).
  /// @param add_c Appends a C vertex; returns its status.
  /// @param remove_c Removes C vertex id (rollback).
  template <class V, class AddC, class RemoveC>
  void append(V&& vertex, AddC&& add_c, RemoveC&& remove_c) {
    base::check(add_c());
    const std::size_t id = vertices_.size();
    try {
      vertices_.push_back(std::forward<V>(vertex));
      try {
        index_.emplace(vertices_.back(), id);
      } catch (...) {
        vertices_.pop_back();
        throw;
      }
    } catch (...) {
      remove_c(id);
      throw;
    }
  }
  /// @brief Forgets vertex @p id; later ids shift down (mirrors the C removal).
  void erase(std::size_t id) {
    index_.erase(vertices_[id]);
    vertices_.erase(vertices_.begin() + static_cast<std::ptrdiff_t>(id));
    for (std::size_t i = id; i < vertices_.size(); ++i) index_.at(vertices_[i]) = i;
  }
  /// @brief Forgets every vertex.
  void clear() noexcept {
    vertices_.clear();
    index_.clear();
  }
  /// @brief Maps C ids to vertex values.
  std::vector<Vertex> map(const std::size_t* ids, std::size_t count) const {
    std::vector<Vertex> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) out.push_back(vertices_[ids[i]]);
    return out;
  }
  /// @brief Maps C component output (order + offsets) to vertex groups.
  std::vector<std::vector<Vertex>> groups(const std::vector<std::size_t>& order, const std::vector<std::size_t>& offsets,
                                          std::size_t count) const {
    std::vector<std::vector<Vertex>> out;
    out.reserve(count);
    for (std::size_t c = 0; c < count; ++c) out.push_back(map(order.data() + offsets[c], offsets[c + 1] - offsets[c]));
    return out;
  }

 private:
  std::vector<Vertex> vertices_;
  std::unordered_map<Vertex, std::size_t> index_;
};

/// @brief Runs a C traversal writing up to @p n ids and maps the result.
template <class Vertex, class Run>
std::vector<Vertex> traverse(const VertexIds<Vertex>& ids, Run&& run) {
  std::vector<std::size_t> order(ids.size() + 1);
  std::size_t count = 0;
  base::check(std::forward<Run>(run)(order.data(), &count));
  return ids.map(order.data(), count);
}

/// @brief Runs a C component search and maps the groups.
template <class Vertex, class Run>
std::vector<std::vector<Vertex>> components(const VertexIds<Vertex>& ids, Run&& run) {
  std::vector<std::size_t> order(ids.size() + 1), offsets(ids.size() + 2);
  std::size_t count = 0;
  base::check(std::forward<Run>(run)(order.data(), offsets.data(), &count));
  return ids.groups(order, offsets, count);
}

} // namespace datamunge::dstruct::detail
