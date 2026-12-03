/// @file johnson_analysis.cpp
/// @brief Johnson reweight diagram (wrapper over datamunge/algorithms/johnson_analysis.h).
#include <datamunge/algorithms/johnson_analysis.hpp>

#include "../plot/detail/diagram.hpp"
#include <cstddef>

namespace datamunge::algorithms {
namespace {
using CEvent = datamunge_algorithms_JohnsonEvent;
static_assert(sizeof(JohnsonEvent) == sizeof(CEvent));
static_assert(sizeof(JohnsonAction) == sizeof(datamunge_algorithms_JohnsonAction));
static_assert(offsetof(JohnsonEvent, action) == offsetof(CEvent, action));
static_assert(offsetof(JohnsonEvent, pass) == offsetof(CEvent, pass));
static_assert(offsetof(JohnsonEvent, source) == offsetof(CEvent, source));
static_assert(offsetof(JohnsonEvent, edge) == offsetof(CEvent, edge));
static_assert(offsetof(JohnsonEvent, u) == offsetof(CEvent, u));
static_assert(offsetof(JohnsonEvent, v) == offsetof(CEvent, v));
static_assert(offsetof(JohnsonEvent, before) == offsetof(CEvent, before));
static_assert(offsetof(JohnsonEvent, candidate) == offsetof(CEvent, candidate));
static_assert(offsetof(JohnsonEvent, after) == offsetof(CEvent, after));
static_assert(offsetof(JohnsonEvent, stale) == offsetof(CEvent, stale));
} // namespace

graphics::Diagram johnson_reweight_diagram(const JohnsonTrace& trace, std::size_t edge) {
  std::vector<datamunge_algorithms_WeightedEdge> edges;
  edges.reserve(trace.edges.size());
  for (const auto& [u, v, w] : trace.edges)
    edges.push_back({u, v, w});
  const auto&             h = trace.analysis.potentials;
  datamunge_plot_Diagram* d = nullptr;
  base::check(datamunge_algorithms_johnson_reweight_diagram(
      trace.vertex_count, edges.data(), edges.size(), h.data(), h.size(),
      reinterpret_cast<const CEvent*>(trace.events.data()), trace.events.size(), edge, &d));
  return graphics::DiagramAccess::adopt(d);
}
} // namespace datamunge::algorithms
