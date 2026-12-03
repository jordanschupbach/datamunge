/// @file hopcroft_karp_analysis.cpp
/// @brief Bipartite matching plot (wrapper over datamunge/algorithms/hopcroft_karp_analysis.h).
#include <datamunge/algorithms/hopcroft_karp_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
graphics::RPlot hopcroft_karp_graph_plot(
    const HopcroftKarpGraph&       graph,
    const BipartiteMatchingResult& matching,
    std::string                    title,
    std::size_t                    max_vertices,
    std::size_t                    max_edges) {
  std::vector<std::size_t> flat;
  flat.reserve(2 * graph.edges.size());
  for (const auto& [u, v] : graph.edges) {
    flat.push_back(u);
    flat.push_back(v);
  }
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_hopcroft_karp_graph_plot(
        b.c(), graph.n_left, graph.n_right, flat.data(), graph.edges.size(), matching.match_left.data(),
        matching.match_left.size(), matching.match_right.data(), matching.match_right.size(), matching.size,
        datamunge_text{title.data(), title.size()}, max_vertices, max_edges));
  }
  return p;
}
} // namespace datamunge::algorithms
