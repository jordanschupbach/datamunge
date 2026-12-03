/// @file proximity_graph_search.cpp
/// @brief Best-first search on proximity graphs (wrapper over datamunge/geometry/proximity_graph_search.h).

#include <datamunge/geometry/proximity_graph_search.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/proximity_graph_search.h>

namespace datamunge::geometry {

GraphSearchResult proximity_graph_search(const std::vector<std::vector<double>>& points,
                                         const std::vector<std::vector<std::size_t>>& adjacency,
                                         const std::vector<double>& query, std::size_t entry, int k, int ef) {
  std::vector<const double*> point_rows;
  std::vector<std::size_t> point_sizes;
  point_rows.reserve(points.size());
  point_sizes.reserve(points.size());
  for (const auto& p : points) {
    point_rows.push_back(p.data());
    point_sizes.push_back(p.size());
  }
  std::vector<const std::size_t*> adjacency_rows;
  std::vector<std::size_t> adjacency_sizes;
  adjacency_rows.reserve(adjacency.size());
  adjacency_sizes.reserve(adjacency.size());
  for (const auto& a : adjacency) {
    adjacency_rows.push_back(a.data());
    adjacency_sizes.push_back(a.size());
  }
  datamunge_geometry_GraphSearchResult c{};
  base::check(datamunge_geometry_proximity_graph_search(point_rows.data(), point_sizes.data(), point_rows.size(),
                                                        adjacency_rows.data(), adjacency_sizes.data(),
                                                        adjacency_rows.size(), query.data(), query.size(), entry, k,
                                                        ef, &c));
  GraphSearchResult out;
  out.indices.assign(c.indices, c.indices + c.count);
  out.distances.assign(c.distances, c.distances + c.count);
  out.evaluations = c.evaluations;
  out.expansions  = c.expansions;
  datamunge_geometry_GraphSearchResult_free(&c);
  return out;
}

}  // namespace datamunge::geometry
