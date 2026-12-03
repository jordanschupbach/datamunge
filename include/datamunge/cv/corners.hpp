#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/cv/corners.h>
#include <datamunge/cv/detail/gaussian_double.hpp>
#include <datamunge/image/color.hpp>
#include <datamunge/image/image.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace datamunge::cv {

/// @brief A detected corner: its pixel location and a detector-specific response score (higher
///        is a stronger corner). Meant to be independently sortable/filterable by the caller.
struct Corner {
    int x{0};
    int y{0};
    double response{0.0};
};

namespace detail {

struct StructureTensorField {
    std::vector<double> sxx;
    std::vector<double> syy;
    std::vector<double> sxy;
};

/// @brief The Gaussian-smoothed second-moment (structure) tensor at every pixel: Sobel
///        gradients Ix/Iy, their per-pixel outer product Ix^2/Iy^2/IxIy, then smoothed with a
///        Gaussian window of the given @p sigma -- the shared computation behind both Harris
///        and Shi-Tomasi corner response, which differ only in how they combine these three
///        fields into a single scalar score.
inline StructureTensorField structure_tensor(const image::Image& img, double sigma) {
    const std::size_t n = static_cast<std::size_t>(img.width()) * static_cast<std::size_t>(img.height());
    StructureTensorField field{std::vector<double>(n), std::vector<double>(n), std::vector<double>(n)};
    base::check(datamunge_cv_structure_tensor(image::detail::image_ref(img), sigma, field.sxx.data(), field.syy.data(),
                                              field.sxy.data()));
    return field;
}

/// @brief Keeps only the response-field entries that are a strict local maximum within a
///        (2*radius+1)^2 window AND exceed @p threshold, as a sorted-by-descending-response
///        Corner list -- the standard non-max-suppression + thresholding pass shared by every
///        response-map-based corner detector.
inline std::vector<Corner> extract_local_maxima(const std::vector<double>& response, int width, int height, double threshold, int nms_radius) {
    datamunge_cv_Corner* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_cv_extract_local_maxima(response.data(), width, height, threshold, nms_radius, &raw, &count));
    const base::CBuffer<datamunge_cv_Corner> owned(raw);
    std::vector<Corner> corners;
    corners.reserve(count);
    for (std::size_t i = 0; i < count; ++i) corners.push_back(Corner{raw[i].x, raw[i].y, raw[i].response});
    return corners;
}

} // namespace detail

/// @brief Harris corner detection: response = det(M) - k*trace(M)^2 of the structure tensor M
///        at every pixel, thresholded at @p threshold_ratio * (the response map's own max, so
///        callers don't have to guess an absolute scale) and non-max-suppressed within a
///        (2*nms_radius+1)^2 window. @p k is the classical Harris free parameter (0.04-0.06).
[[nodiscard]] inline std::vector<Corner> harris_corners(const image::Image& img, double k = 0.04, double sigma = 1.0,
                                                         double threshold_ratio = 0.01, int nms_radius = 3) {
    datamunge_cv_Corner* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_cv_harris_corners(image::detail::image_ref(img), k, sigma, threshold_ratio, nms_radius, &raw, &count));
    const base::CBuffer<datamunge_cv_Corner> owned(raw);
    std::vector<Corner> corners;
    corners.reserve(count);
    for (std::size_t i = 0; i < count; ++i) corners.push_back(Corner{raw[i].x, raw[i].y, raw[i].response});
    return corners;
}

/// @brief Shi-Tomasi ("good features to track") corner detection: response = the structure
///        tensor's SMALLER eigenvalue at every pixel (a corner needs strong gradient variation
///        in BOTH directions, so the weaker direction is the limiting factor) -- otherwise
///        identical thresholding/NMS pipeline to harris_corners().
[[nodiscard]] inline std::vector<Corner> shi_tomasi_corners(const image::Image& img, double sigma = 1.0, double threshold_ratio = 0.01,
                                                             int nms_radius = 3) {
    datamunge_cv_Corner* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_cv_shi_tomasi_corners(image::detail::image_ref(img), sigma, threshold_ratio, nms_radius, &raw, &count));
    const base::CBuffer<datamunge_cv_Corner> owned(raw);
    std::vector<Corner> corners;
    corners.reserve(count);
    for (std::size_t i = 0; i < count; ++i) corners.push_back(Corner{raw[i].x, raw[i].y, raw[i].response});
    return corners;
}

/// @brief FAST corner detection: a pixel is a corner if @p min_contiguous (out of 16) pixels on
///        the Bresenham circle of radius 3 around it are ALL brighter than center+@p threshold
///        or ALL darker than center-@p threshold. This is the direct O(16) full-circle test
///        (no accelerated high-speed pre-rejection on pixels 1/5/9/13) -- simpler to verify
///        correct, at the cost of the constant-factor speed FAST is normally chosen for.
///        Response is the found arc's mean absolute deviation from the center intensity.
[[nodiscard]] inline std::vector<Corner> fast_corners(const image::Image& img, int threshold = 20, int min_contiguous = 9) {
    datamunge_cv_Corner* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_cv_fast_corners(image::detail::image_ref(img), threshold, min_contiguous, &raw, &count));
    const base::CBuffer<datamunge_cv_Corner> owned(raw);
    std::vector<Corner> corners;
    corners.reserve(count);
    for (std::size_t i = 0; i < count; ++i) corners.push_back(Corner{raw[i].x, raw[i].y, raw[i].response});
    return corners;
}

} // namespace datamunge::cv
