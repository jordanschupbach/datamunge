/// @file accessibility.cpp
/// @brief C++ scene and color adapters for the native accessibility routines.
#include <datamunge/plot/accessibility.hpp>

#include <datamunge/plot/accessibility.h>

#include "detail/builder.hpp"

#include <deque>

namespace datamunge::graphics {

static_assert(static_cast<int>(ColorVision::Normal) == DATAMUNGE_PLOT_VISION_NORMAL);
static_assert(static_cast<int>(ColorVision::Protanopia) == DATAMUNGE_PLOT_VISION_PROTANOPIA);
static_assert(static_cast<int>(ColorVision::Deuteranopia) == DATAMUNGE_PLOT_VISION_DEUTERANOPIA);
static_assert(static_cast<int>(ColorVision::Tritanopia) == DATAMUNGE_PLOT_VISION_TRITANOPIA);
static_assert(static_cast<int>(ColorVision::Greyscale) == DATAMUNGE_PLOT_VISION_GREYSCALE);

RGBA simulate_color_vision(RGBA color, ColorVision vision) {
  const auto mode = vision >= ColorVision::Normal && vision <= ColorVision::Greyscale
      ? static_cast<datamunge_plot_ColorVision>(vision) : DATAMUNGE_PLOT_VISION_NORMAL;
  return detail::cpp(datamunge_plot_simulate_color_vision(detail::c(color), mode));
}

double color_difference(RGBA a, RGBA b) {
  return datamunge_plot_color_difference(detail::c(a), detail::c(b));
}

std::vector<PaletteCheck> palette_check(const std::vector<RGBA>& palette) {
  datamunge_plot_PaletteCheck native[DATAMUNGE_PLOT_VISION_COUNT];
  base::check(datamunge_plot_palette_check(detail::c(palette), palette.size(), native));
  std::vector<PaletteCheck> out;
  out.reserve(DATAMUNGE_PLOT_VISION_COUNT);
  for (const auto& entry : native)
    out.push_back({static_cast<ColorVision>(entry.vision), entry.min_difference, entry.first, entry.second});
  return out;
}

std::string describe(const Plot& plot) {
  const detail::ViewHolder view(plot);
  char* text = nullptr;
  std::size_t size = 0;
  base::check(datamunge_plot_describe(view.view(), &text, &size));
  const base::CBuffer<char> owned(text);
  return std::string(text, size);
}

std::string describe(const RLayout& layout) {
  std::deque<detail::ViewHolder> views;
  std::vector<const datamunge_plot_PlotView*> panels;
  panels.reserve(layout.panel_count());
  for (std::size_t i = 0; i < layout.panel_count(); ++i) panels.push_back(views.emplace_back(layout.panel(i)).view());
  char* text = nullptr;
  std::size_t size = 0;
  base::check(datamunge_plot_describe_layout(base::text(layout.title_text()), panels.data(), panels.size(), &text, &size));
  const base::CBuffer<char> owned(text);
  return std::string(text, size);
}

} // namespace datamunge::graphics
