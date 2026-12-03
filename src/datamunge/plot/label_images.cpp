/// @file label_images.cpp
/// @brief Label and value grids: thin wrappers over the C API (label_images.h).
#include <datamunge/plot/label_images.hpp>
#include <datamunge/plot/label_images.h>

#include "detail/diagram.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {
/// @brief Private conversion of C++ panels to borrowed C views.
namespace {
/// @brief Row views and panels of one call, valid while the C++ panels live.
struct Panels {
  std::vector<datamunge_cvec_i32>             rows;   ///< One view per row of every panel.
  std::vector<datamunge_plot_LabelImagePanel> panels; ///< The C panels.
};

/// @brief Views @p grids (each with its heading) as C panels.
/// @tparam P LabelImagePanel or ValueImagePanel.
/// @param grids The panels.
/// @param cells Member pointer to the grid.
/// @return The views.
template <class P>
Panels views(const std::vector<P>& grids, const std::vector<std::vector<int>> P::*cells) {
  Panels      v;
  std::size_t n = 0;
  for (const auto& g : grids) n += (g.*cells).size();
  v.rows.reserve(n);
  v.panels.reserve(grids.size());
  for (const auto& g : grids) {
    const auto first = v.rows.size();
    for (const auto& row : g.*cells) v.rows.push_back(datamunge_cvec_i32_of(row.data(), row.size()));
    v.panels.push_back({v.rows.data() + first, (g.*cells).size(), base::text(g.title)});
  }
  return v;
}
} // namespace

Diagram diagram_label_images(
    const std::vector<LabelImagePanel>& panels,
    bool                                show_labels,
    std::size_t                         max_cells) {
  const auto              v = views(panels, &LabelImagePanel::labels);
  datamunge_plot_Diagram* d = nullptr;
  base::check(datamunge_plot_diagram_label_images(v.panels.data(), v.panels.size(), show_labels, max_cells, &d));
  return DiagramAccess::adopt(d);
}

Diagram diagram_value_images(
    const std::vector<ValueImagePanel>& panels,
    bool                                show_values,
    std::size_t                         max_cells) {
  const auto              v = views(panels, &ValueImagePanel::values);
  datamunge_plot_Diagram* d = nullptr;
  base::check(datamunge_plot_diagram_value_images(v.panels.data(), v.panels.size(), show_values, max_cells, &d));
  return DiagramAccess::adopt(d);
}
} // namespace datamunge::graphics
