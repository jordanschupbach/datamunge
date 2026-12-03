/// @file table_figure.cpp
/// @brief Table figures: thin wrappers over the C API (table_figure.h), writing into the RPlot
///        through detail::Builder.

#include <datamunge/plot/table_figure.hpp>
#include <datamunge/plot/table_figure.h>

#include "detail/builder.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

double measure_text(const std::string& text, double font_size) {
  return datamunge_plot_measure_text(base::text(text), font_size);
}

RPlot table_figure(const std::vector<std::string>& header, const std::vector<std::vector<std::string>>& rows, const TableFigureOptions& o) {
  const detail::TextArray head(header);
  std::vector<datamunge_text> cells;
  std::vector<std::size_t> sizes;
  sizes.reserve(rows.size());
  std::size_t total = 0;
  for (const auto& r : rows) total += r.size();
  cells.reserve(total);
  for (const auto& r : rows) {
    sizes.push_back(r.size());
    for (const auto& s : r) cells.push_back(base::text(s));
  }
  datamunge_plot_TableFigureOptions c = datamunge_plot_TableFigureOptions_default();
  c.title = base::text(o.title);
  c.subtitle = base::text(o.subtitle);
  c.right_align = o.right_align.data();
  c.n_right_align = o.right_align.size();
  c.font_size = o.font_size;
  c.highlight_rows = o.highlight_rows.data();
  c.n_highlight_rows = o.highlight_rows.size();
  c.max_width = o.max_width;
  auto p = RPlot::create();
  detail::Builder b(p);
  base::check(datamunge_plot_table_figure(b.c(), head.data(), head.size(), cells.data(), sizes.data(), sizes.size(), &c));
  return p;
}

} // namespace datamunge::graphics
