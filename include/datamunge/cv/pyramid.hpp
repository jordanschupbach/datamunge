#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/cv/pyramid.h>
#include <datamunge/image/color.hpp>
#include <datamunge/image/filters.hpp>
#include <datamunge/image/image.hpp>
#include <datamunge/image/transform.hpp>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::cv {

/// @brief The classical Gaussian pyramid: level 0 is @p img itself; each subsequent level is
///        the previous level Gaussian-blurred (sigma = @p sigma) then downsampled by 2x
///        (bilinear resize) -- a coarse-to-fine multi-resolution representation used
///        throughout this module (e.g. as the natural foundation for a pyramidal optical-flow
///        extension, though lucas_kanade_optical_flow() itself stays single-level). Stops
///        early (producing fewer than @p levels images) if a level's dimensions would shrink
///        below 1x1. Throws std::invalid_argument for levels < 1.
[[nodiscard]] inline std::vector<image::Image> gaussian_pyramid(const image::Image& img, int levels, double sigma = 1.0) {
    datamunge_cv_PyramidLevel* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_cv_gaussian_pyramid(image::detail::image_ref(img), levels, sigma, &raw, &count));
    const auto release = [count](datamunge_cv_PyramidLevel* p) { datamunge_cv_pyramid_free(p, count); };
    const std::unique_ptr<datamunge_cv_PyramidLevel, decltype(release)> guard(raw, release);
    std::vector<image::Image> pyramid;
    pyramid.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        image::Image level(raw[i].width, raw[i].height, img.mode());
        if (!level.data().empty()) std::memcpy(level.data().data(), raw[i].data, level.data().size());
        pyramid.push_back(std::move(level));
    }
    return pyramid;
}

namespace detail {
/// @brief Per-channel signed difference (cur - upsampled), re-centered at 128 and clamped to
///        [0, 255] so it stores in an ordinary Image -- the standard way to make a Laplacian
///        pyramid level (which is naturally signed) visualizable/storable without introducing
///        a separate signed-pixel image type just for this.
inline image::Image signed_difference_image(const image::Image& cur, const image::Image& upsampled) {
    image::Image out(cur.width(), cur.height(), cur.mode());
    base::check(datamunge_cv_signed_difference_image(image::detail::image_ref(cur), image::detail::image_ref(upsampled),
                                                     out.data().data()));
    return out;
}
} // namespace detail

/// @brief The Laplacian pyramid: for every level except the last, level_i = (Gaussian level i)
///        minus (Gaussian level i+1 upsampled back to level i's size) -- the detail lost by
///        blurring+downsampling at that scale, re-centered at 128 (see
///        detail::signed_difference_image()) so it stores as an ordinary image; the final
///        level is the smallest Gaussian level kept as-is (the residual low-frequency image
///        the whole pyramid was built from). Reconstructing the original from a Laplacian
///        pyramid is the classical use (progressively add each un-recentered level back onto
///        the upsampled reconstruction-so-far) but isn't implemented here -- this module only
///        needed the decomposition direction.
[[nodiscard]] inline std::vector<image::Image> laplacian_pyramid(const image::Image& img, int levels, double sigma = 1.0) {
    datamunge_cv_PyramidLevel* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_cv_laplacian_pyramid(image::detail::image_ref(img), levels, sigma, &raw, &count));
    const auto release = [count](datamunge_cv_PyramidLevel* p) { datamunge_cv_pyramid_free(p, count); };
    const std::unique_ptr<datamunge_cv_PyramidLevel, decltype(release)> guard(raw, release);
    std::vector<image::Image> pyramid;
    pyramid.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        image::Image level(raw[i].width, raw[i].height, img.mode());
        if (!level.data().empty()) std::memcpy(level.data().data(), raw[i].data, level.data().size());
        pyramid.push_back(std::move(level));
    }
    return pyramid;
}

} // namespace datamunge::cv
