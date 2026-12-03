/// @file grayscale_images.cpp
/// @brief Grayscale pixel panels: thin wrapper over the C API (grayscale_images.h).
#include <datamunge/plot/grayscale_images.hpp>
#include <datamunge/plot/grayscale_images.h>

#include "detail/diagram.hpp"

#include <cstddef>
#include <vector>

namespace datamunge::graphics {
Diagram diagram_grayscale_images(
    const std::vector<GrayscaleImagePanel>& panels,
    bool                                    show_values,
    std::size_t                             cap) {
  std::size_t n = 0;
  for (const auto& panel : panels) n += panel.values.size();
  std::vector<datamunge_cvec_f64>                 rows;
  std::vector<datamunge_plot_GrayscaleImagePanel> c;
  rows.reserve(n);
  c.reserve(panels.size());
  for (const auto& panel : panels) {
    const auto first = rows.size();
    for (const auto& row : panel.values) rows.push_back(datamunge_cvec_f64_of(row.data(), row.size()));
    c.push_back({rows.data() + first, panel.values.size(), base::text(panel.title)});
  }
  datamunge_plot_Diagram* d = nullptr;
  base::check(datamunge_plot_diagram_grayscale_images(c.data(), c.size(), show_values, cap, &d));
  return DiagramAccess::adopt(d);
}
} // namespace datamunge::graphics
