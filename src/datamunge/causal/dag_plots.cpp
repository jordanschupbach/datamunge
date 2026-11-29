/// @file dag_plots.cpp
/// @brief DAG adjustment display.

#include <datamunge/causal/dag_plots.hpp>

#include <algorithm>
#include <format>
#include <limits>
#include <map>
#include <stdexcept>

namespace datamunge::causal {

graphics::Diagram dag_adjustment_diagram(const DAG& graph, std::size_t exposure, std::size_t outcome,
                                         const std::vector<std::size_t>& adjustment,
                                         const std::vector<graphics::DiagramPoint>& positions,
                                         const std::vector<std::string>& labels) {
  const std::size_t n = graph.size();
  if (positions.size() != n || (!labels.empty() && labels.size() != n))
    throw std::invalid_argument("dag_adjustment_diagram: one position (and label) per node");
  const auto paths = dag_paths(graph, exposure, outcome, adjustment);
  const auto name = [&](std::size_t v) { return labels.empty() ? std::to_string(v) : labels[v]; };
  // Edge status: 3 open non-causal, 2 open causal, 1 blocked only, 0 on no path.
  std::map<std::pair<std::size_t, std::size_t>, int> status;
  const auto key = [](std::size_t a, std::size_t b) { return std::pair{std::min(a, b), std::max(a, b)}; };
  for (const auto& p : paths) {
    const int s = p.open ? (p.causal ? 2 : 3) : 1;
    for (std::size_t k = 0; k + 1 < p.nodes.size(); ++k) {
      auto& e = status[key(p.nodes[k], p.nodes[k + 1])];
      e = std::max(e, s);
    }
  }
  graphics::Diagram d;
  double bottom = std::numeric_limits<double>::infinity(), left = bottom, right = -bottom;
  for (std::size_t v = 0; v < n; ++v) {
    graphics::DiagramNodeStyle style;
    if (v == exposure) style.fill = {219, 234, 254};
    else if (v == outcome) style.fill = {220, 252, 231};
    else if (std::ranges::find(adjustment, v) != adjustment.end()) {
      style.fill = {203, 213, 225};
      style.border = {15, 23, 42};
    } else
      style.fill = {255, 255, 255};
    d.node(std::to_string(v), positions[v], name(v), style);
    bottom = std::min(bottom, positions[v].y), left = std::min(left, positions[v].x), right = std::max(right, positions[v].x);
  }
  for (std::size_t v = 0; v < n; ++v)
    for (const auto p : graph.parents(v)) {
      const auto it = status.find(key(p, v));
      const int s = it == status.end() ? 0 : it->second;
      graphics::DiagramStroke stroke;
      switch (s) {
        case 3: stroke.color = {220, 38, 38}; stroke.width = 3; break;
        case 2: stroke.color = {37, 99, 235}; stroke.width = 3; break;
        case 1: stroke.color = {148, 163, 184}; stroke.dashed = true; break;
        default: stroke.color = {203, 213, 225}; break;
      }
      d.edge(std::to_string(p), std::to_string(v), {}, stroke);
    }
  std::string set = "{";
  for (std::size_t k = 0; k < adjustment.size(); ++k) set += (k ? ", " : "") + name(adjustment[k]);
  set += "}";
  const bool valid = graph.is_backdoor_adjustment(exposure, outcome, adjustment);
  std::string text = std::format("Adjusting for {}: {}", set, valid ? "valid backdoor adjustment" : "not a valid backdoor adjustment");
  for (const auto& p : paths) {
    std::string line;
    for (std::size_t k = 0; k < p.nodes.size(); ++k) {
      if (k) line += graph.parents(p.nodes[k]).end() != std::ranges::find(graph.parents(p.nodes[k]), p.nodes[k - 1]) ? " → " : " ← ";
      line += name(p.nodes[k]);
    }
    line += std::format("   {}, {}", p.causal ? "causal" : p.backdoor ? "backdoor" : "non-causal", p.open ? "open" : "blocked");
    text += "\n" + line;
  }
  d.text({0.5 * (left + right), bottom - 1.6 - 0.32 * static_cast<double>(paths.size())}, text, 15);
  return d;
}

} // namespace datamunge::causal
