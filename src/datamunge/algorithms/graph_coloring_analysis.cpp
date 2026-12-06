/// @file graph_coloring_analysis.cpp
/// @brief C++ adapters for native graph families and coloring diagrams.
#include <datamunge/algorithms/graph_coloring_analysis.h>

#include <datamunge/algorithms/graph_coloring_analysis.hpp>

#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {
ColoringGraph take(datamunge_algorithms_ColoringGraph& native) {
  const base::Handle<datamunge_algorithms_ColoringGraph, datamunge_algorithms_ColoringGraph_free>
                owner(&native);
  ColoringGraph result;
  result.vertices = native.vertices;
  result.edges.reserve(native.edge_count);
  for (std::size_t i = 0; i < native.edge_count; ++i)
    result.edges.emplace_back(native.edges[2 * i], native.edges[2 * i + 1]);
  return result;
}
} // namespace

namespace coloring_analysis_detail {
std::size_t product(std::size_t a, std::size_t b) {
  std::size_t result{};
  base::check(datamunge_algorithms_coloring_family_product(a, b, &result));
  return result;
}

void edges(std::size_t count, std::size_t cap) {
  base::check(datamunge_algorithms_coloring_family_edges(count, cap));
}
} // namespace coloring_analysis_detail

ColoringGraph coloring_cycle(std::size_t n, std::size_t max_edges) {
  datamunge_algorithms_ColoringGraph native{};
  base::check(datamunge_algorithms_coloring_cycle(n, max_edges, &native));
  return take(native);
}

ColoringGraph coloring_complete(std::size_t n, std::size_t max_edges) {
  datamunge_algorithms_ColoringGraph native{};
  base::check(datamunge_algorithms_coloring_complete(n, max_edges, &native));
  return take(native);
}

ColoringGraph coloring_crown(std::size_t k, bool paired, std::size_t max_edges) {
  datamunge_algorithms_ColoringGraph native{};
  base::check(datamunge_algorithms_coloring_crown(k, paired, max_edges, &native));
  return take(native);
}

ColoringResult coloring_crown_witness(std::size_t k, bool paired) {
  std::size_t* labels = nullptr;
  std::size_t  count{};
  base::check(datamunge_algorithms_coloring_crown_witness(k, paired, &labels, &count));
  const base::CBuffer<std::size_t> owner(labels);
  return {{labels, labels + count}, 2};
}

graphics::Diagram
coloring_diagram(const ColoringGraph& graph, const ColoringResult& coloring, std::string title) {
  std::vector<std::size_t> edges;
  edges.reserve(2 * graph.edges.size());
  for (const auto& [u, v] : graph.edges) {
    edges.push_back(u);
    edges.push_back(v);
  }
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_coloring_diagram(
      graph.vertices,
      edges.data(),
      graph.edges.size(),
      coloring.color.data(),
      coloring.color.size(),
      base::text(title),
      &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::algorithms
