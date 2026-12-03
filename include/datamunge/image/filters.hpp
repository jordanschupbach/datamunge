#pragma once

#include <datamunge/image/filters.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/color.hpp>
#include <datamunge/image/image.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace datamunge::image {

/// @brief A square @p size x @p size convolution kernel, row-major (kernel[ky * size + kx]).
using Kernel = std::vector<double>;

/// @brief A normalized (sums to 1) box blur kernel of the given odd size.
[[nodiscard]] inline Kernel box_kernel(int size) {
    if (size <= 0 || size % 2 == 0) base::check(datamunge_image_box_kernel(size, nullptr));
    Kernel kernel(static_cast<std::size_t>(size) * static_cast<std::size_t>(size));
    base::check(datamunge_image_box_kernel(size, kernel.data()));
    return kernel;
}

/// @brief A normalized 2D Gaussian kernel with standard deviation @p sigma; the kernel radius
///        is chosen as ceil(3*sigma) (covers >99.7% of the distribution's mass), size = 2*radius+1.
[[nodiscard]] inline Kernel gaussian_kernel(double sigma) {
    int size = 0;
    base::check(datamunge_image_gaussian_kernel_size(sigma, &size));
    Kernel kernel(static_cast<std::size_t>(size) * static_cast<std::size_t>(size));
    base::check(datamunge_image_gaussian_kernel(sigma, kernel.data()));
    return kernel;
}

/// @brief Applies a square convolution @p kernel to every channel of @p src (alpha included),
///        clamping accesses at the border (edge-replicate padding, avoiding any darkening
///        artifact a zero-padded border would introduce). @p kernel's side length must be odd.
[[nodiscard]] inline Image convolve(const Image& src, const Kernel& kernel) {
    Image out(src.width(), src.height(), src.mode());
    base::check(datamunge_image_convolve(detail::image_ref(src), kernel.data(), kernel.size(), out.data().data()));
    return out;
}

[[nodiscard]] inline Image box_blur(const Image& src, int radius) { return convolve(src, box_kernel(2 * radius + 1)); }

[[nodiscard]] inline Image gaussian_blur(const Image& src, double sigma) { return convolve(src, gaussian_kernel(sigma)); }

/// @brief Sharpens @p src via an unsharp-mask kernel: the center weight grows (and the
///        neighbor weights, already negative, grow more negative) as @p amount increases past
///        its neutral value of 0 (0 = no change).
[[nodiscard]] inline Image sharpen(const Image& src, double amount = 1.0) {
    Image out(src.width(), src.height(), src.mode());
    base::check(datamunge_image_sharpen(detail::image_ref(src), amount, out.data().data()));
    return out;
}

/// @brief Sobel gradient-magnitude edge detection: converts to grayscale first, then computes
///        the horizontal and vertical Sobel gradients at every pixel and returns their
///        Euclidean magnitude (clamped to [0, 255]) as a new Grayscale image.
[[nodiscard]] inline Image sobel_edges(const Image& src) {
    Image out(src.width(), src.height(), ImageMode::Grayscale);
    base::check(datamunge_image_sobel_edges(detail::image_ref(src), out.data().data()));
    return out;
}

/// @brief Adds @p delta to every color channel (alpha untouched), clamped to [0, 255].
///        Negative @p delta darkens, positive brightens.
[[nodiscard]] inline Image adjust_brightness(const Image& src, int delta) {
    Image out(src.width(), src.height(), src.mode());
    base::check(datamunge_image_adjust_brightness(detail::image_ref(src), delta, out.data().data()));
    return out;
}

/// @brief Scales every color channel's distance from mid-gray (128) by @p factor (alpha
///        untouched), clamped to [0, 255]. factor=1 is a no-op; factor=0 collapses to solid
///        gray; factor>1 increases contrast.
[[nodiscard]] inline Image adjust_contrast(const Image& src, double factor) {
    if (factor < 0.0) base::check(datamunge_image_adjust_contrast(detail::image_ref(src), factor, nullptr));
    Image out(src.width(), src.height(), src.mode());
    base::check(datamunge_image_adjust_contrast(detail::image_ref(src), factor, out.data().data()));
    return out;
}

/// @brief A binary (black/white) Grayscale image: pixels whose luma (rgb_to_gray) is >=
///        @p level become 255 (white), everything else becomes 0 (black).
[[nodiscard]] inline Image threshold(const Image& src, std::uint8_t level) {
    Image out(src.width(), src.height(), ImageMode::Grayscale);
    base::check(datamunge_image_threshold(detail::image_ref(src), level, out.data().data()));
    return out;
}

} // namespace datamunge::image
