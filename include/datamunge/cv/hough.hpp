#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/cv/detail/gaussian_double.hpp>
#include <datamunge/cv/hough.h>
#include <datamunge/image/color.hpp>
#include <datamunge/image/image.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::cv {

/// @brief A detected line in the classical (rho, theta) normal-form parameterization: every
///        point (x, y) on the line satisfies x*cos(theta) + y*sin(theta) = rho. Represents an
///        INFINITE line, not a segment -- see line_endpoints() to clip it to an image.
struct HoughLine {
    double rho{0.0};
    double theta{0.0};
    int votes{0};
};

/// @brief The two points where the infinite line @p line crosses the border of a @p
///        image_width x @p image_height image, for drawing/visualization. Returns false (and
///        leaves the output points unchanged) if the line doesn't intersect the image
///        rectangle at all (only possible for a line entirely outside it).
[[nodiscard]] inline bool line_endpoints(const HoughLine& line, int image_width, int image_height, std::pair<int, int>& p1,
                                          std::pair<int, int>& p2) {
    int a[2] = {0, 0};
    int b[2] = {0, 0};
    if (datamunge_cv_line_endpoints(datamunge_cv_HoughLine{line.rho, line.theta, line.votes}, image_width, image_height, a, b) == 0) {
        return false;
    }
    p1 = {a[0], a[1]};
    p2 = {b[0], b[1]};
    return true;
}

/// @brief Standard Hough line transform: every pixel of @p img whose grayscale luma is >= @p
///        edge_threshold votes, in a rho-theta accumulator (theta stepped every degree over
///        [0, pi), rho stepped every pixel over the image's diagonal range), for every line
///        that could pass through it. Returns every accumulator cell with at least @p
///        min_votes, non-max-suppressed within a (2*nms_radius+1) rho-theta cell window so a
///        single real line doesn't produce a cluster of near-duplicate near-identical results.
///        Intended input is an edge map (e.g. image::sobel_edges()'s output), not a raw photo.
[[nodiscard]] inline std::vector<HoughLine> hough_lines(const image::Image& img, int edge_threshold = 128, int min_votes = 50,
                                                          int nms_radius = 5) {
    datamunge_cv_HoughLine* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_cv_hough_lines(image::detail::image_ref(img), edge_threshold, min_votes, nms_radius, &raw, &count));
    const base::CBuffer<datamunge_cv_HoughLine> owned(raw);
    std::vector<HoughLine> lines;
    lines.reserve(count);
    for (std::size_t i = 0; i < count; ++i) lines.push_back(HoughLine{raw[i].rho, raw[i].theta, raw[i].votes});
    return lines;
}

/// @brief A detected circle: center, radius, and the raw vote count that found it.
struct HoughCircle {
    int cx{0};
    int cy{0};
    int radius{0};
    int votes{0};
};

/// @brief Gradient-direction-guided Hough circle transform: for every edge pixel (Sobel
///        gradient magnitude >= @p gradient_threshold on @p img's grayscale conversion), and
///        for every candidate radius in [@p min_radius, @p max_radius], votes for the two
///        candidate centers at that distance along the pixel's gradient line (handles both
///        bright-disk-on-dark and dark-disk-on-bright edge polarity). Each radius gets an
///        independent 2D (cx, cy) accumulator and non-max suppression pass -- simpler to
///        reason about than a combined 3D (cx, cy, r) accumulator, at the cost of not
///        suppressing near-duplicate detections across adjacent radii.
[[nodiscard]] inline std::vector<HoughCircle> hough_circles(const image::Image& img, int min_radius, int max_radius,
                                                              double gradient_threshold = 50.0, int min_votes = 20, int nms_radius = 10) {
    datamunge_cv_HoughCircle* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_cv_hough_circles(image::detail::image_ref(img), min_radius, max_radius, gradient_threshold, min_votes,
                                           nms_radius, &raw, &count));
    const base::CBuffer<datamunge_cv_HoughCircle> owned(raw);
    std::vector<HoughCircle> results;
    results.reserve(count);
    for (std::size_t i = 0; i < count; ++i) results.push_back(HoughCircle{raw[i].cx, raw[i].cy, raw[i].radius, raw[i].votes});
    return results;
}

} // namespace datamunge::cv
