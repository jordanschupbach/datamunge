/// @file render.cpp
/// @brief C++ adapters for native rendering, file output and X11 viewing.
#include <datamunge/plot/plot.hpp>
#include <datamunge/plot/figure.hpp>
#include <datamunge/plot/render.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

#include "detail/builder.hpp"
#include "detail/render_file.h"
#include "detail/svg_writer.h"
#include "detail/viewer_x11.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace datamunge::graphics {

static_assert(RLayout::title_band_px == DATAMUNGE_PLOT_LAYOUT_TITLE_BAND);

namespace detail {

/// @brief Owns the descriptors backing one borrowed C layout render view.
class LayoutRenderView {
 public:
  /// @brief Builds descriptors for the layout, using its cached fragments for SVG-only calls.
  LayoutRenderView(const RLayout& layout, bool svg_only) {
    const std::size_t count = layout.panels_.size();
    views_.reserve(count);
    fragments_.reserve(count);
    if (svg_only) svg_settings_.reserve(count);
    else scenes_.reserve(count);
    for (const auto& panel : layout.panels_) {
      if (svg_only) {
        datamunge_plot_PlotView view{};
        view.settings = &PlotAccess::settings(panel.plot);
        svg_settings_.push_back(view);
        views_.push_back(&svg_settings_.back());
      } else {
        scenes_.push_back(std::make_unique<ViewHolder>(panel.plot));
        views_.push_back(scenes_.back()->view());
      }
      fragments_.push_back(datamunge_text_n(panel.svg_fragment.data(), panel.svg_fragment.size()));
    }
    layout_ = {layout.rows_, layout.cols_, layout.width_, layout.height_, layout.dpi_,
        datamunge_text_n(layout.title_.data(), layout.title_.size()), views_.data(), count, fragments_.data()};
  }

  /// @brief Borrows the layout view for the duration of a native render call.
  const datamunge_plot_LayoutView* get() const noexcept { return &layout_; }

 private:
  std::vector<std::unique_ptr<ViewHolder>> scenes_; ///< Full panel views for raster rendering.
  std::vector<datamunge_plot_PlotView> svg_settings_; ///< Panel view boxes when their SVG is already cached.
  std::vector<const datamunge_plot_PlotView*> views_; ///< Panel pointers in row-major order.
  std::vector<datamunge_text> fragments_; ///< Borrowed cached panel SVG bodies.
  datamunge_plot_LayoutView layout_{}; ///< Scene descriptor with pointers into this object.
};

} // namespace detail

namespace {

/// @brief Optional X11 search fallback from the independently configured C++ build.
const char* configured_x11_library() noexcept {
#ifdef DATAMUNGE_X11_LIBRARY
  return DATAMUNGE_X11_LIBRARY;
#else
  return nullptr;
#endif
}

/// @brief Converts native output into the C++ return container and releases the native allocation.
template<class Result, class Bytes>
Result take_output(datamunge_status status, const Bytes& bytes) {
  const std::unique_ptr<void, decltype(&datamunge_free)> owned(bytes.data, datamunge_free);
  base::check(status);
  const auto* first = reinterpret_cast<const typename Result::value_type*>(bytes.data);
  return Result(first, first + bytes.size);
}

/// @brief Renders a plot via a native output entry point.
template<class Result>
Result render_plot(const Plot& plot,
    datamunge_status (*render)(const datamunge_plot_PlotView*, datamunge_plot_Rendered*)) {
  const detail::ViewHolder scene(plot);
  datamunge_plot_Rendered bytes{};
  const auto status = render(scene.view(), &bytes);
  return take_output<Result>(status, bytes);
}

/// @brief Renders a layout via its borrowed native view.
template<class Result>
Result render_layout(const RLayout& layout, datamunge_plot_RenderFormat format) {
  const detail::LayoutRenderView scene(layout, format == DATAMUNGE_PLOT_RENDER_SVG);
  datamunge_plot_Rendered bytes{};
  const auto status = datamunge_plot_render_layout(scene.get(), format, &bytes);
  return take_output<Result>(status, bytes);
}

/// @brief Saves a plot using an explicitly requested format.
void save_plot(const Plot& plot, const std::string& path, datamunge_plot_RenderFormat format) {
  const detail::ViewHolder scene(plot);
  base::check(datamunge_plot_save_as(scene.view(), format, datamunge_text_n(path.data(), path.size())));
}

/// @brief Saves a layout using an explicitly requested format.
void save_layout(const RLayout& layout, const std::string& path, datamunge_plot_RenderFormat format) {
  const detail::LayoutRenderView scene(layout, format == DATAMUNGE_PLOT_RENDER_SVG);
  base::check(datamunge_plot_save_layout_as(scene.get(), format, datamunge_text_n(path.data(), path.size())));
}

/// @brief Writes bytes returned by a Figure alternative through the native file writer.
template<class Bytes>
void write_file(const Bytes& bytes, const std::string& path, const char* caller) {
  base::check(datamunge_plot_write_file(datamunge_text_n(path.data(), path.size()),
      datamunge_text_n(reinterpret_cast<const char*>(bytes.data()), bytes.size()), caller));
}

} // namespace
std::string Plot::to_svg() const {
  return render_plot<std::string>(*this, datamunge_plot_render_svg);
}

void Plot::save_svg(const std::string& path) const { save_plot(*this, path, DATAMUNGE_PLOT_RENDER_SVG); }

void Plot::save(const std::string& path) const {
  const detail::ViewHolder scene(*this);
  base::check(datamunge_plot_save(scene.view(), datamunge_text_n(path.data(), path.size())));
}

std::vector<std::uint8_t> Plot::to_png() const {
  return render_plot<std::vector<std::uint8_t>>(*this, datamunge_plot_render_png);
}

std::vector<std::uint8_t> Plot::to_pdf() const {
  return render_plot<std::vector<std::uint8_t>>(*this, datamunge_plot_render_pdf);
}

void Plot::save_png(const std::string& path) const { save_plot(*this, path, DATAMUNGE_PLOT_RENDER_PNG); }

void Plot::save_pdf(const std::string& path) const { save_plot(*this, path, DATAMUNGE_PLOT_RENDER_PDF); }

void Plot::view(const std::string& title_hint) const {
  show(title_hint);
}

void Plot::show(const std::string& title_hint) const {
  const detail::ViewHolder scene(*this);
  base::check(datamunge_plot_show_x11(scene.view(), datamunge_text_n(title_hint.data(), title_hint.size()),
      configured_x11_library()));
}

std::string RLayout::to_svg() const {
  return render_layout<std::string>(*this, DATAMUNGE_PLOT_RENDER_SVG);
}

void RLayout::save_svg(const std::string& path) const { save_layout(*this, path, DATAMUNGE_PLOT_RENDER_SVG); }

void RLayout::save(const std::string& path) const {
  const detail::LayoutRenderView scene(*this, false);
  base::check(datamunge_plot_save_layout(scene.get(), datamunge_text_n(path.data(), path.size())));
}

std::vector<std::uint8_t> RLayout::to_png() const {
  return render_layout<std::vector<std::uint8_t>>(*this, DATAMUNGE_PLOT_RENDER_PNG);
}

std::vector<std::uint8_t> RLayout::to_pdf() const {
  return render_layout<std::vector<std::uint8_t>>(*this, DATAMUNGE_PLOT_RENDER_PDF);
}

void RLayout::save_png(const std::string& path) const { save_layout(*this, path, DATAMUNGE_PLOT_RENDER_PNG); }

void RLayout::save_pdf(const std::string& path) const { save_layout(*this, path, DATAMUNGE_PLOT_RENDER_PDF); }

void RLayout::view(const std::string& title_hint) const {
  show(title_hint);
}

void RLayout::show(const std::string& title_hint) const {
  const detail::LayoutRenderView scene(*this, false);
  base::check(datamunge_plot_show_layout_x11(scene.get(), datamunge_text_n(title_hint.data(), title_hint.size()),
      configured_x11_library()));
}

std::string Figure::to_svg() const {
  return std::visit([](const auto& c) { return c.to_svg(); }, content_);
}

std::vector<std::uint8_t> Figure::to_png() const {
  return std::visit([](const auto& c) { return c.to_png(); }, content_);
}

std::vector<std::uint8_t> Figure::to_pdf() const {
  return std::visit([](const auto& c) { return c.to_pdf(); }, content_);
}

void Figure::save(const std::string& path) const {
  std::visit([&](const auto& c) { c.save(path); }, content_);
}

void Figure::save_svg(const std::string& path) const { write_file(to_svg(), path, "Figure::save_svg"); }

void Figure::save_png(const std::string& path) const { write_file(to_png(), path, "Figure::save_png"); }

void Figure::save_pdf(const std::string& path) const { write_file(to_pdf(), path, "Figure::save_pdf"); }

void Figure::show(const std::string& title_hint) const {
  std::visit([&](const auto& c) { c.show(title_hint); }, content_);
}

namespace detail {
/// @brief SVG body of @p plot as RLayout panels embed it (see RLayout::add()).
std::string plot_svg_body(const Plot& plot) {
  const ViewHolder scene(plot);
  datamunge_plot_SvgText svg{};
  const auto status = datamunge_plot_svg(scene.view(), false, &svg);
  return take_output<std::string>(status, svg);
}
} // namespace detail

} // namespace datamunge::graphics
