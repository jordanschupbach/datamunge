#pragma once

/// @file class_regions.hpp
/// @brief Shading a plane by the class a two-predictor classifier predicts, as merged
///        rectangles, for the classifiers' plot_decision_regions() methods.

#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/plot.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace datamunge::graphics {

/// @brief Mixes @p color with white.
/// @param color     Base colour.
/// @param fraction  Share of white, in \f$[0,1]\f$ (0.8 gives a pale tint).
/// @return The tint.
inline RGB tint(RGB color, double fraction) {
    const datamunge_plot_RGB t = datamunge_plot_tint(datamunge_plot_RGB{color.r, color.g, color.b, color.alpha}, fraction);
    return RGB{t.r, t.g, t.b};
}

/// @brief Shades the box @p box = {x_min, x_max, y_min, y_max} by the class @p classify returns
///        at each cell centre of a @p resolution × @p resolution grid, then sets the plot's
///        axis limits to the box.
///
/// Runs of equal cells along a row are merged into one rectangle, so a fine grid stays small
/// (a few hundred polygons for smooth boundaries). Each rectangle overlaps the next row and
/// column by a quarter cell so renderers leave no seams. Draw points after calling this.
/// @param plot        Plot to draw on.
/// @param classify    Class index (into @p fills) at a point; a value outside @p fills leaves the cell empty.
/// @param box         {x_min, x_max, y_min, y_max}.
/// @param resolution  Cells per axis (at least 2).
/// @param fills       Fill colour per class.
/// @throws std::invalid_argument  If the box is not increasing.
///
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// dm::graphics::add_class_regions(plt, [](double x, double y) { return x + y > 1.0 ? 1u : 0u; },
///                                 {0.0, 1.0, 0.0, 1.0}, 100, {dm::RGB{219, 234, 254}, dm::RGB{254, 226, 226}});
/// plt.save_svg("halves.svg");
/// @endcode
void add_class_regions(RPlot& plot, const std::function<std::size_t(double, double)>& classify,
                       const std::array<double, 4>& box, std::size_t resolution, const std::vector<RGB>& fills);

} // namespace datamunge::graphics
