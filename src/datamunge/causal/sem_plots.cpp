/// @file sem_plots.cpp
/// @brief Path diagram of a fitted linear SEM.

#include <datamunge/causal/sem_plots.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::causal {

graphics::Diagram plot_sem_path(const LinearSEM& sem, const std::vector<graphics::DiagramPoint>& positions,
                                const std::vector<std::string>& names, bool standardized) {
  const auto& graph = sem.graph();
  const std::size_t p = graph.size();
  if (positions.size() != p || names.size() != p) throw std::invalid_argument("plot_sem_path: one position and one name per variable");
  const auto moments = sem.moments();
  const auto sd = [&](std::size_t j) { return std::sqrt(moments.covariance(j, j)); };
  graphics::Diagram d(60, 900);
  graphics::DiagramNodeStyle box;
  box.width = 2.2, box.height = 0.8, box.font_size = 16;
  for (std::size_t j = 0; j < p; ++j) d.node(std::to_string(j), positions[j], names[j], box);
  for (std::size_t c = 0; c < p; ++c)
    for (const auto parent : graph.parents(c)) {
      const double b = sem.coefficients()(c, parent);
      const double beta = b * sd(parent) / sd(c);
      graphics::DiagramStroke stroke;
      stroke.arrow = true;
      stroke.color = beta >= 0 ? graphics::RGB{37, 99, 235} : graphics::RGB{220, 38, 38};
      stroke.width = 1.2 + 4.0 * std::min(std::abs(beta), 1.0);
      d.edge(std::to_string(parent), std::to_string(c), std::format("{:.2f}", standardized ? beta : b), stroke);
    }
  graphics::DiagramStroke dist;
  dist.arrow = true;
  dist.width = 1.4;
  dist.color = {100, 116, 139};
  for (std::size_t c = 0; c < p; ++c) {
    if (graph.parents(c).empty()) continue;
    const auto [x, y] = positions[c];
    const double resid = sem.residual_variances()[c];
    const double shown = standardized ? resid / moments.covariance(c, c) : resid;
    d.path({{x, y + 1.3}, {x, y + 0.42}}, dist);
    d.text({x, y + 1.6}, std::format("{} {:.2f}", standardized ? "1 − R² =" : "residual var", shown), 13, {71, 85, 105});
  }
  return d;
}

} // namespace datamunge::causal
