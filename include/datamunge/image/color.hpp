#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/color.h>
#include <datamunge/image/image.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace datamunge::image {

namespace detail {
/// @brief Read-only C view of @p img (no copy).
/// @param img The image.
/// @return Its bytes, geometry and mode.
[[nodiscard]] inline datamunge_image_ImageRef image_ref(const Image& img) noexcept {
    return {img.data().data(), img.width(), img.height(), static_cast<int>(img.mode())};
}
} // namespace detail

/// @brief A pixel color in HSV space: h in [0, 360), s and v in [0, 1].
struct HSV {
    double h{0.0};
    double s{0.0};
    double v{0.0};
};

/// @brief The standard luma-weighted RGB -> grayscale conversion (ITU-R BT.601 coefficients,
///        the same weights Pillow's "L" conversion and most other libraries use).
[[nodiscard]] inline std::uint8_t rgb_to_gray(std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    return datamunge_image_rgb_to_gray(r, g, b);
}

[[nodiscard]] inline HSV rgb_to_hsv(std::uint8_t r8, std::uint8_t g8, std::uint8_t b8) {
    const datamunge_image_HSV c = datamunge_image_rgb_to_hsv(r8, g8, b8);
    return HSV{c.h, c.s, c.v};
}

[[nodiscard]] inline Pixel hsv_to_rgb(const HSV& hsv) {
    const datamunge_image_Pixel p = datamunge_image_hsv_to_rgb({hsv.h, hsv.s, hsv.v});
    return Pixel{p.r, p.g, p.b, p.a};
}

/// @brief A new image converted to Grayscale mode. Any existing alpha channel is dropped.
[[nodiscard]] inline Image to_grayscale(const Image& src) {
    Image out(src.width(), src.height(), ImageMode::Grayscale);
    base::check(datamunge_image_to_grayscale(detail::image_ref(src), out.data().data()));
    return out;
}

/// @brief A new image converted to RGB mode. Grayscale sources are expanded (r=g=b); any
///        existing alpha channel is dropped.
[[nodiscard]] inline Image to_rgb(const Image& src) {
    Image out(src.width(), src.height(), ImageMode::RGB);
    base::check(datamunge_image_to_rgb(detail::image_ref(src), out.data().data()));
    return out;
}

/// @brief A new RGBA image with the same colors as @p src and every pixel's alpha set to
///        @p src's existing alpha (255 for modes with no alpha channel).
[[nodiscard]] inline Image to_rgba(const Image& src) {
    Image out(src.width(), src.height(), ImageMode::RGBA);
    base::check(datamunge_image_to_rgba(detail::image_ref(src), out.data().data()));
    return out;
}

/// @brief One 8-bit single-channel plane, e.g. as produced by split_channels().
using Channel = std::vector<std::uint8_t>;

/// @brief Splits @p src into one Grayscale-mode Image per channel, in the source's own
///        channel order (so RGB -> {R, G, B}, RGBA -> {R, G, B, A}, etc.).
[[nodiscard]] inline std::vector<Image> split_channels(const Image& src) {
    std::vector<Image> planes(static_cast<std::size_t>(src.channels()), Image(src.width(), src.height(), ImageMode::Grayscale));
    std::vector<std::uint8_t> bytes(src.data().size());
    datamunge_image_split_channels(detail::image_ref(src), bytes.data());
    const std::size_t plane = static_cast<std::size_t>(src.width()) * static_cast<std::size_t>(src.height());
    for (std::size_t c = 0; c < planes.size(); ++c)
        std::copy(bytes.begin() + static_cast<std::ptrdiff_t>(c * plane),
                  bytes.begin() + static_cast<std::ptrdiff_t>((c + 1) * plane), planes[c].data().begin());
    return planes;
}

/// @brief The inverse of split_channels(): combines Grayscale-mode @p planes (same width and
///        height, one plane per output channel, in channel order) into a single image of the
///        matching mode. Throws std::invalid_argument if the plane count isn't 1-4 or the
///        planes' dimensions disagree.
[[nodiscard]] inline Image merge_channels(const std::vector<Image>& planes) {
    std::vector<datamunge_image_ImageRef> refs;
    refs.reserve(planes.size());
    for (const auto& plane : planes) refs.push_back(detail::image_ref(plane));
    int width = 0, height = 0;
    base::check(datamunge_image_merge_channels_check(refs.data(), refs.size(), &width, &height));
    Image out(width, height, static_cast<ImageMode>(planes.size()));
    base::check(datamunge_image_merge_channels(refs.data(), refs.size(), out.data().data()));
    return out;
}

} // namespace datamunge::image
