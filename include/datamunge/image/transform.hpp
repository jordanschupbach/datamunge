#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/image.hpp>
#include <datamunge/image/transform.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace datamunge::image {

enum class ResampleFilter { Nearest, Bilinear };

namespace detail {
/// @brief Read-only C view of @p img (no copy).
/// @param img The image.
/// @return Its bytes, geometry and mode.
[[nodiscard]] inline datamunge_image_ImageRef transform_ref(const Image& img) noexcept {
    return {img.data().data(), img.width(), img.height(), static_cast<int>(img.mode())};
}

[[nodiscard]] inline std::uint8_t lerp_byte(std::uint8_t a, std::uint8_t b, double t) {
    return datamunge_image_detail_lerp_byte(a, b, t);
}

[[nodiscard]] inline Pixel bilinear_sample(const Image& src, double x, double y) {
    datamunge_image_Pixel p{};
    base::check(datamunge_image_detail_bilinear_sample(transform_ref(src), x, y, &p));
    return Pixel{p.r, p.g, p.b, p.a};
}
} // namespace detail

/// @brief A new image of size @p new_width x @p new_height, resampled from @p src. Nearest
///        maps each destination pixel to its closest source pixel (blocky, but exact for
///        integer scale factors); Bilinear interpolates the four surrounding source pixels
///        (smoother, the usual default for photographic content).
[[nodiscard]] inline Image resize(const Image& src, int new_width, int new_height, ResampleFilter filter = ResampleFilter::Bilinear) {
    if (new_width <= 0 || new_height <= 0 || src.width() == 0 || src.height() == 0) {
        // Invalid arguments: the C call fails before touching the (absent) destination.
        base::check(datamunge_image_resize(detail::transform_ref(src), new_width, new_height,
                                           static_cast<datamunge_image_ResampleFilter>(filter), nullptr));
    }
    Image out(new_width, new_height, src.mode());
    base::check(datamunge_image_resize(detail::transform_ref(src), new_width, new_height,
                                       static_cast<datamunge_image_ResampleFilter>(filter), out.data().data()));
    return out;
}

/// @brief The sub-image [x, x+width) x [y, y+height) of @p src. Throws std::out_of_range if
///        the requested rectangle isn't fully contained in @p src.
[[nodiscard]] inline Image crop(const Image& src, int x, int y, int width, int height) {
    base::check(datamunge_image_crop_check(detail::transform_ref(src), x, y, width, height));
    Image out(width, height, src.mode());
    base::check(datamunge_image_crop(detail::transform_ref(src), x, y, width, height, out.data().data()));
    return out;
}

/// @brief A new image with every row reversed left-to-right (mirror image).
[[nodiscard]] inline Image flip_horizontal(const Image& src) {
    Image out(src.width(), src.height(), src.mode());
    base::check(datamunge_image_flip_horizontal(detail::transform_ref(src), out.data().data()));
    return out;
}

/// @brief A new image with every column reversed top-to-bottom (upside down).
[[nodiscard]] inline Image flip_vertical(const Image& src) {
    Image out(src.width(), src.height(), src.mode());
    base::check(datamunge_image_flip_vertical(detail::transform_ref(src), out.data().data()));
    return out;
}

/// @brief A new image rotated clockwise by exactly 90, 180, or 270 degrees (any other value
///        throws std::invalid_argument -- use rotate() for arbitrary angles). 90/270 swap
///        width and height; 180 keeps them.
[[nodiscard]] inline Image rotate90(const Image& src, int degrees) {
    int out_width = 0, out_height = 0;
    base::check(datamunge_image_rotate90_size(src.width(), src.height(), degrees, &out_width, &out_height));
    Image out(out_width, out_height, src.mode());
    base::check(datamunge_image_rotate90(detail::transform_ref(src), degrees, out.data().data()));
    return out;
}

/// @brief A new image rotated clockwise by an arbitrary angle (in degrees) about its center,
///        via inverse-mapping + bilinear resampling. The output canvas is exactly large enough
///        to contain the fully-rotated source (like Pillow's expand=True), and pixels sourced
///        from outside the original image are filled with @p fill_color.
[[nodiscard]] inline Image rotate(const Image& src, double degrees, const Pixel& fill_color = Pixel()) {
    int out_width = 0, out_height = 0;
    base::check(datamunge_image_rotate_size(src.width(), src.height(), degrees, &out_width, &out_height));
    Image out(out_width, out_height, src.mode());
    base::check(datamunge_image_rotate(detail::transform_ref(src), degrees, {fill_color.r, fill_color.g, fill_color.b, fill_color.a},
                                       out.data().data()));
    return out;
}

} // namespace datamunge::image
