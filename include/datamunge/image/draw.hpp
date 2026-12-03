#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/draw.h>
#include <datamunge/image/image.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>
#include <vector>

namespace datamunge::image {

namespace detail {
inline void set_pixel_clipped(Image& img, int x, int y, const Pixel& color) {
    base::check(datamunge_image_detail_set_pixel_clipped(img.data().data(), img.width(), img.height(), static_cast<int>(img.mode()), x, y, datamunge_image_Pixel{color.r, color.g, color.b, color.a}));
}

inline void stamp(Image& img, int cx, int cy, const Pixel& color, int thickness) {
    base::check(datamunge_image_detail_stamp(img.data().data(), img.width(), img.height(), static_cast<int>(img.mode()), cx, cy, datamunge_image_Pixel{color.r, color.g, color.b, color.a}, thickness));
}
} // namespace detail

/// @brief Draws a straight line from (x0,y0) to (x1,y1) directly onto @p img (Bresenham's
///        integer algorithm). @p thickness > 1 stamps a (thickness x thickness) square at
///        every line pixel -- simple, not a true round/mitered stroke, but sufficient for this
///        module's scope. Points (and any square stamps) outside @p img's bounds are silently
///        clipped rather than throwing, matching typical drawing-library behavior for
///        partially-offscreen shapes.
inline void draw_line(Image& img, int x0, int y0, int x1, int y1, const Pixel& color, int thickness = 1) {
    base::check(datamunge_image_draw_line(img.data().data(), img.width(), img.height(), static_cast<int>(img.mode()), x0, y0, x1, y1, datamunge_image_Pixel{color.r, color.g, color.b, color.a}, thickness));
}

/// @brief Draws the rectangle with corners (x0,y0) and (x1,y1) (either diagonal order works)
///        onto @p img, either as a one-pixel-wide outline or filled solid.
inline void draw_rectangle(Image& img, int x0, int y0, int x1, int y1, const Pixel& color, bool filled = false) {
    base::check(datamunge_image_draw_rectangle(img.data().data(), img.width(), img.height(), static_cast<int>(img.mode()), x0, y0, x1, y1, datamunge_image_Pixel{color.r, color.g, color.b, color.a}, filled ? 1 : 0));
}

/// @brief Draws a circle of the given @p radius centered at (cx,cy) onto @p img, either as a
///        one-pixel-wide outline (the midpoint circle algorithm) or filled solid (bounding-box
///        scan with a squared-distance test).
inline void draw_circle(Image& img, int cx, int cy, int radius, const Pixel& color, bool filled = false) {
    base::check(datamunge_image_draw_circle(img.data().data(), img.width(), img.height(), static_cast<int>(img.mode()), cx, cy, radius, datamunge_image_Pixel{color.r, color.g, color.b, color.a}, filled ? 1 : 0));
}

/// @brief Draws the polygon defined by @p points (in order, implicitly closed back to the
///        first point) onto @p img. Outline mode connects consecutive vertices with
///        draw_line(); filled mode uses a standard even-odd scanline fill. Fewer than 3 points
///        draws nothing.
inline void draw_polygon(Image& img, const std::vector<std::pair<int, int>>& points, const Pixel& color, bool filled = false) {
    std::vector<int> xy;
    xy.reserve(2 * points.size());
    for (const auto& [x, y] : points) {
        xy.push_back(x);
        xy.push_back(y);
    }
    base::check(datamunge_image_draw_polygon(img.data().data(), img.width(), img.height(), static_cast<int>(img.mode()), xy.data(), points.size(), datamunge_image_Pixel{color.r, color.g, color.b, color.a}, filled ? 1 : 0));
}

} // namespace datamunge::image
