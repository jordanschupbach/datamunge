#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/cv/detail/gaussian_double.h>
#include <datamunge/image/color.hpp>
#include <datamunge/image/image.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace datamunge::cv::detail {

/// @brief Grayscale luma of every pixel of @p img as plain doubles (row-major), for algorithms
///        that need to accumulate/difference intensities without image::Image's uint8
///        [0,255] clamping (squared gradients, scale-space differences, etc. routinely exceed
///        that range or go negative).
[[nodiscard]] inline std::vector<double> to_double_luma(const image::Image& img) {
    std::vector<double> out(static_cast<std::size_t>(img.width()) * static_cast<std::size_t>(img.height()));
    base::check(datamunge_cv_to_double_luma(img.data().data(), img.width(), img.height(),
                                            static_cast<int>(img.mode()), out.data()));
    return out;
}

/// @brief Separable Gaussian blur of a row-major @p width x @p height double buffer, with
///        clamp-to-edge borders (matches image::convolve()'s border handling). Kept as a
///        distinct double-precision implementation (rather than reusing image::gaussian_blur)
///        specifically because callers here (structure-tensor smoothing, DoG scale space) need
///        values that routinely fall outside [0, 255] or go negative.
[[nodiscard]] inline std::vector<double> smooth_doubles(const std::vector<double>& data, int width, int height, double sigma) {
    std::vector<double> out(data.size());
    base::check(datamunge_cv_smooth_doubles(data.data(), data.size(), width, height, sigma, out.data()));
    return out;
}

} // namespace datamunge::cv::detail
