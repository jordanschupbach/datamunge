#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/cv/blob.h>
#include <datamunge/cv/detail/gaussian_double.hpp>
#include <datamunge/image/color.hpp>
#include <datamunge/image/image.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace datamunge::cv {

/// @brief A detected blob keypoint: its pixel location, the Gaussian scale (sigma) at which it
///        was found, and the Difference-of-Gaussians response at that scale (higher magnitude
///        is a stronger blob).
struct KeyPoint {
    int x{0};
    int y{0};
    double scale{0.0};
    double response{0.0};
};

/// @brief Difference-of-Gaussians blob detection (the detector SIFT keypoints are built on,
///        without the orientation/descriptor stages): builds @p num_scales + 1 Gaussian-
///        blurred copies of @p img at geometrically-spaced sigma_i = @p sigma0 * 2^(i /
///        num_scales), subtracts consecutive pairs to get @p num_scales DoG images, then keeps
///        every point that is a strict extremum (min or max) among its 26 neighbors in the
///        resulting (x, y, scale) volume -- 8 in its own DoG layer plus 9 in each adjacent
///        layer -- and whose |response| exceeds @p threshold. A single octave only (no
///        image-halving between octaves like full SIFT) -- simpler, and sufficient for
///        detecting blobs across a single order-of-magnitude size range.
[[nodiscard]] inline std::vector<KeyPoint> dog_blobs(const image::Image& img, int num_scales = 4, double sigma0 = 1.6,
                                                       double threshold = 3.0) {
    datamunge_cv_KeyPoint* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_cv_dog_blobs(image::detail::image_ref(img), num_scales, sigma0, threshold, &raw, &count));
    const base::CBuffer<datamunge_cv_KeyPoint> owned(raw);
    std::vector<KeyPoint> keypoints;
    keypoints.reserve(count);
    for (std::size_t i = 0; i < count; ++i) keypoints.push_back(KeyPoint{raw[i].x, raw[i].y, raw[i].scale, raw[i].response});
    return keypoints;
}

} // namespace datamunge::cv
