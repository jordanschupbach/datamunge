#pragma once
/// @file diagram.hpp
/// @brief Private bridge between the C++ `graphics::Diagram` and its C handle (diagram.h), for
///        wrappers whose C functions create or extend a diagram (tree_diagram, image_sheet,
///        label_images, grayscale_images and the C ports of diagram consumers).

#include <datamunge/base/bridge.hpp>
#include <datamunge/plot/diagram.h>
#include <datamunge/plot/diagram.hpp>

#include <cstddef>
#include <vector>

namespace datamunge::graphics {

static_assert(sizeof(RGB) == sizeof(datamunge_plot_RGB));
static_assert(offsetof(RGB, r) == offsetof(datamunge_plot_RGB, r));
static_assert(offsetof(RGB, g) == offsetof(datamunge_plot_RGB, g));
static_assert(offsetof(RGB, b) == offsetof(datamunge_plot_RGB, b));
static_assert(offsetof(RGB, alpha) == offsetof(datamunge_plot_RGB, alpha));
static_assert(sizeof(DiagramPoint) == sizeof(datamunge_plot_DiagramPoint));
static_assert(offsetof(DiagramPoint, x) == offsetof(datamunge_plot_DiagramPoint, x));
static_assert(offsetof(DiagramPoint, y) == offsetof(datamunge_plot_DiagramPoint, y));
static_assert(sizeof(DiagramStroke) == sizeof(datamunge_plot_DiagramStroke));
static_assert(offsetof(DiagramStroke, color) == offsetof(datamunge_plot_DiagramStroke, color));
static_assert(offsetof(DiagramStroke, width) == offsetof(datamunge_plot_DiagramStroke, width));
static_assert(offsetof(DiagramStroke, arrow) == offsetof(datamunge_plot_DiagramStroke, arrow));
static_assert(offsetof(DiagramStroke, dashed) == offsetof(datamunge_plot_DiagramStroke, dashed));
static_assert(sizeof(DiagramNodeStyle) == sizeof(datamunge_plot_DiagramNodeStyle));
static_assert(offsetof(DiagramNodeStyle, width) == offsetof(datamunge_plot_DiagramNodeStyle, width));
static_assert(offsetof(DiagramNodeStyle, height) == offsetof(datamunge_plot_DiagramNodeStyle, height));
static_assert(offsetof(DiagramNodeStyle, font_size) == offsetof(datamunge_plot_DiagramNodeStyle, font_size));
static_assert(offsetof(DiagramNodeStyle, padding) == offsetof(datamunge_plot_DiagramNodeStyle, padding));
static_assert(offsetof(DiagramNodeStyle, corner_radius) ==
              offsetof(datamunge_plot_DiagramNodeStyle, corner_radius));
static_assert(offsetof(DiagramNodeStyle, fill) == offsetof(datamunge_plot_DiagramNodeStyle, fill));
static_assert(offsetof(DiagramNodeStyle, border) == offsetof(datamunge_plot_DiagramNodeStyle, border));
static_assert(offsetof(DiagramNodeStyle, ink) == offsetof(datamunge_plot_DiagramNodeStyle, ink));
static_assert(offsetof(DiagramNodeStyle, circle) == offsetof(datamunge_plot_DiagramNodeStyle, circle));

/// @brief Private access to a Diagram's C handle (a friend of Diagram).
struct DiagramAccess {
  /// @brief Wraps a C diagram, taking ownership (freed if wrapping fails).
  /// @param diagram The C diagram.
  /// @return The C++ diagram.
  static Diagram adopt(datamunge_plot_Diagram* diagram) {
    base::Handle<datamunge_plot_Diagram, datamunge_plot_Diagram_free> owned(diagram);
    Diagram result(datamunge_plot_Diagram_unit(diagram), datamunge_plot_Diagram_max_width(diagram));
    result.h_ = Diagram::Holder(owned.release());
    return result;
  }
  /// @brief The C diagram of @p d, for appending (created first if @p d was moved from).
  /// @param d The diagram.
  /// @return Its C handle.
  static datamunge_plot_Diagram* get(Diagram& d) { return d.h_.get(); }
  /// @brief The C diagram of @p d, or null if @p d was moved from.
  /// @param d The diagram.
  /// @return Its C handle or null.
  static const datamunge_plot_Diagram* peek(const Diagram& d) noexcept { return d.h_.peek(); }
};

/// @brief A C++ point array seen as C points (layout-identical, checked above).
/// @param p The points.
/// @return The C view.
inline const datamunge_plot_DiagramPoint* c_points(const std::vector<DiagramPoint>& p) noexcept {
  return reinterpret_cast<const datamunge_plot_DiagramPoint*>(p.data());
}
/// @brief C stroke of a C++ stroke.
/// @param s The stroke.
/// @return The C value.
inline datamunge_plot_DiagramStroke c_stroke(const DiagramStroke& s) noexcept {
  return {{s.color.r, s.color.g, s.color.b, s.color.alpha}, s.width, s.arrow, s.dashed};
}

} // namespace datamunge::graphics
