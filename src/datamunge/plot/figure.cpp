/// @file figure.cpp
/// @brief Figure construction, titles, sizes and panel access (moved unchanged out of plot.cpp;
/// its outputs are in render.cpp). Figure(const Splom&) and Figure(const GGPlot&) are in splom.cpp
/// and ggplot.cpp.
#include <datamunge/plot/figure.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace datamunge::graphics {

Figure::Figure(Plot plot) : content_(std::move(plot)) {}

Figure::Figure(RLayout layout) : content_(std::move(layout)) {}

Figure& Figure::title(std::string value) {
  if (auto* plot = std::get_if<Plot>(&content_)) {
    plot->title(std::move(value));
  } else if (single_) {
    // Keep a single plot's title on the plot itself, not in a figure band.
    auto& layout = std::get<RLayout>(content_);
    Plot inner = layout.panel(0);
    inner.title(std::move(value));
    content_ = RLayout::create(1, 1).add(inner).size(layout.width(), layout.height()).dpi(layout.dpi()).fit_panels();
  } else {
    std::get<RLayout>(content_).title(std::move(value)).fit_panels();
  }
  return *this;
}

Figure& Figure::size(std::size_t width, std::size_t height) {
  if (auto* plot = std::get_if<Plot>(&content_)) {
    // A small single plot is drawn as a 1 x 1 grid so its canvas can stay min_panel_px or more.
    if (std::min(width, height) < RLayout::min_panel_px) {
      content_ = RLayout::create(1, 1).add(*plot).size(width, height).dpi(plot->dpi()).fit_panels();
      single_ = true;
      return *this;
    }
    plot->size(width, height);
  } else {
    std::get<RLayout>(content_).size(width, height).fit_panels();
  }
  return *this;
}

std::size_t Figure::width() const noexcept {
  return std::visit([](const auto& c) { return c.width(); }, content_);
}

std::size_t Figure::height() const noexcept {
  return std::visit([](const auto& c) { return c.height(); }, content_);
}

const std::string& Figure::title_text() const noexcept {
  if (single_) return std::get<RLayout>(content_).panel(0).title_text();
  return std::visit([](const auto& c) -> const std::string& { return c.title_text(); }, content_);
}

bool Figure::is_grid() const noexcept { return !single_ && std::holds_alternative<RLayout>(content_); }

std::size_t Figure::panel_count() const noexcept {
  if (const auto* layout = std::get_if<RLayout>(&content_)) return single_ ? 1 : layout->panel_count();
  return 1;
}

const Plot& Figure::panel(std::size_t index) const {
  if (const auto* layout = std::get_if<RLayout>(&content_)) return layout->panel(index);
  if (index != 0) throw std::out_of_range("Figure::panel: index out of range");
  return std::get<Plot>(content_);
}

} // namespace datamunge::graphics
