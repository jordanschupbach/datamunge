/// @file table_figure.cpp
/// @brief Table figures.

#include <datamunge/plot/table_figure.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace datamunge::graphics {

namespace detail {
double plot_text_width(const std::string& text, double px);  // defined in plot.cpp
}

double measure_text(const std::string& text, double font_size) { return detail::plot_text_width(text, font_size); }

RPlot table_figure(const std::vector<std::string>& header, const std::vector<std::vector<std::string>>& rows, const TableFigureOptions& o) {
  const std::size_t cols = header.size();
  if (cols == 0) throw std::invalid_argument("table_figure: need at least one column");
  if (!(o.font_size > 0)) throw std::invalid_argument("table_figure: font size must be positive");
  for (const auto& r : rows)
    if (r.size() != cols) throw std::invalid_argument("table_figure: every row needs one cell per column");
  double font = o.font_size;
  const double pad = 14;
  const auto widths = [&](double f) {
    std::vector<double> w(cols, 0.0);
    for (std::size_t c = 0; c < cols; ++c) {
      w[c] = measure_text(header[c], f);
      for (const auto& r : rows) w[c] = std::max(w[c], measure_text(r[c], f));
      w[c] += 2 * pad;
    }
    return w;
  };
  auto w = widths(font);
  double total = 0;
  for (double v : w) total += v;
  if (total + 40 > o.max_width) {
    font *= (o.max_width - 40) / (total + 40);
    w = widths(font);
    total = 0;
    for (double v : w) total += v;
  }
  const double row_h = 1.9 * font;
  const double n = static_cast<double>(rows.size() + 1);
  const double table_h = n * row_h;
  // Data units are pixels: x from 0 to total, y from 0 (bottom) to table_h (top).
  auto p = RPlot::create();
  const RGB band{241, 245, 249}, head{226, 232, 240}, hi{255, 237, 213}, line{148, 163, 184}, ink{15, 23, 42};
  const auto row_box = [&](std::size_t r, RGB fill) {
    const double top = table_h - static_cast<double>(r) * row_h, bottom = top - row_h;
    p.polygon({0, total, total, 0}, {bottom, bottom, top, top}, fill, true);
  };
  row_box(0, head);
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const bool lit = std::ranges::find(o.highlight_rows, r) != o.highlight_rows.end();
    if (lit) row_box(r + 1, hi);
    else if (r % 2 == 1) row_box(r + 1, band);
  }
  p.lines({0, total}, {table_h - row_h, table_h - row_h}, line, 1.2);
  p.lines({0, total}, {0, 0}, line, 1.2).lines({0, total}, {table_h, table_h}, line, 1.2);
  const auto put = [&](std::size_t r, const std::vector<std::string>& cells, RGB colour) {
    double x = 0;
    const double y = table_h - (static_cast<double>(r) + 0.5) * row_h;
    for (std::size_t c = 0; c < cols; ++c) {
      const bool right = c < o.right_align.size() && o.right_align[c] != 0;
      p.text(right ? x + w[c] - pad : x + pad, y, cells[c], colour, font, right ? 1.0 : 0.0);
      x += w[c];
    }
  };
  put(0, header, ink);
  for (std::size_t r = 0; r < rows.size(); ++r) put(r + 1, rows[r], ink);
  const double top_margin = (o.title.empty() ? 16.0 : 56.0) + (o.subtitle.empty() ? 0.0 : 26.0);
  // The canvas is wide enough for the title (26 px) and subtitle (16 px) too, up to max_width;
  // a narrower table is centred.
  const double canvas = std::min(std::max({total, o.title.empty() ? 0.0 : measure_text(o.title, 26.0),
                                           o.subtitle.empty() ? 0.0 : measure_text(o.subtitle, 16.0)}) + 40,
                                 std::max(o.max_width, total + 40));
  const double side = 0.5 * (canvas - total);
  p.margins(side, side, top_margin, 16);
  if (!o.title.empty()) p.title(o.title);
  if (!o.subtitle.empty()) p.subtitle(o.subtitle);
  p.hide_axes().show_grid(false).x_limits(0, total).y_limits(0, table_h);
  p.size(static_cast<std::size_t>(std::ceil(canvas)), static_cast<std::size_t>(std::ceil(table_h + top_margin + 16)));
  return p;
}

} // namespace datamunge::graphics
