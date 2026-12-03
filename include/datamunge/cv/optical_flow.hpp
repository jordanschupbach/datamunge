#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/cv/detail/gaussian_double.hpp>
#include <datamunge/cv/optical_flow.h>
#include <datamunge/image/color.hpp>
#include <datamunge/image/image.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::cv {

/// @brief The estimated motion of one tracked point between two frames. @p valid is false when
///        the point's window was too close to the image border, or too textureless/aperture-
///        ambiguous (the same "does the structure tensor have two strong eigenvalues"
///        criterion shi_tomasi_corners() uses to pick good points to track in the first place
///        -- Lucas-Kanade windows should generally be centered on such points).
struct FlowVector {
    double dx{0.0};
    double dy{0.0};
    bool valid{false};
};

/// @brief Sparse Lucas-Kanade optical flow: for each of @p points, solves the classical 2x2
///        windowed least-squares system (built from Sobel spatial gradients Ix/Iy on @p prev
///        and the temporal gradient It = next - prev, both accumulated over a
///        (2*window_radius+1)^2 window) for the local translation (dx, dy) that best explains
///        the window's brightness change under the standard optical-flow brightness-constancy
///        assumption. Single-level (not the pyramidal coarse-to-fine extension real
///        implementations use for large motions) -- correctly handles motions up to roughly
///        @p window_radius pixels, which is this module's documented scope tradeoff; use
///        gaussian_pyramid() externally and call this once per level if larger motions matter.
[[nodiscard]] inline std::vector<FlowVector> lucas_kanade_optical_flow(const image::Image& prev, const image::Image& next,
                                                                         const std::vector<std::pair<int, int>>& points,
                                                                         int window_radius = 7) {
    std::vector<int> flat;
    flat.reserve(points.size() * 2);
    for (const auto& [px, py] : points) {
        flat.push_back(px);
        flat.push_back(py);
    }
    std::vector<datamunge_cv_FlowVector> raw(points.size());
    base::check(datamunge_cv_lucas_kanade_optical_flow(image::detail::image_ref(prev), image::detail::image_ref(next), flat.data(),
                                                       points.size(), window_radius, raw.data()));
    std::vector<FlowVector> results;
    results.reserve(raw.size());
    for (const auto& f : raw) results.push_back(FlowVector{f.dx, f.dy, f.valid != 0});
    return results;
}

} // namespace datamunge::cv
