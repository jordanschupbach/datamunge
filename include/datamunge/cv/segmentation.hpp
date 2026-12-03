#pragma once

#include <datamunge/cv/segmentation.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/color.hpp>
#include <datamunge/image/image.hpp>

#include <array>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace datamunge::cv {

/// @brief The result of connected_components(): a per-pixel label image (row-major, same
///        layout as image::Image::data() but one int per pixel rather than per channel byte).
///        Label 0 is always background; foreground components are numbered 1..count.
struct LabelMap {
    std::vector<int> labels;
    int width{0};
    int height{0};
    int count{0};
};

/// @brief Labels every foreground (luma >= 128) connected region of @p img with a distinct
///        positive integer via flood fill (simple breadth-first flood fill per unvisited
///        foreground pixel, rather than the classical two-pass union-find labeling algorithm
///        -- same asymptotic complexity, much easier to verify correct, matching this module's
///        established simplicity-over-cleverness bias). @p eight_connected selects 8-
///        neighborhood (diagonals count) vs. 4-neighborhood (orthogonal only) connectivity.
[[nodiscard]] inline LabelMap connected_components(const image::Image& img, bool eight_connected = true) {
    LabelMap result;
    result.width = img.width();
    result.height = img.height();
    result.labels.assign(static_cast<std::size_t>(img.width()) * static_cast<std::size_t>(img.height()), 0);
    base::check(datamunge_cv_connected_components(image::detail::image_ref(img), eight_connected ? 1 : 0,
                                                  result.labels.data(), &result.count));
    return result;
}

/// @brief Otsu's method: the grayscale threshold (0-255) that maximizes the between-class
///        variance of the pixels it would split into "below" and "at-or-above" groups --
///        the standard automatic threshold selection when a fixed threshold isn't known in
///        advance. Pairs directly with image::threshold(img, otsu_threshold(img)).
[[nodiscard]] inline int otsu_threshold(const image::Image& img) {
    int threshold = 0;
    base::check(datamunge_cv_otsu_threshold(image::detail::image_ref(img), &threshold));
    return threshold;
}

/// @brief K-means color segmentation: clusters every pixel of @p img by its RGB value into @p
///        k clusters (Lloyd's algorithm, deterministic fixed-seed initialization by sampling k
///        distinct pixels) and returns a new RGB image where every pixel is replaced by its
///        assigned cluster's mean color. Throws std::invalid_argument if @p k exceeds the
///        number of distinct pixels available to seed from.
[[nodiscard]] inline image::Image kmeans_segment(const image::Image& img, int k, int max_iterations = 20, unsigned seed = 42) {
    if (k <= 0) base::check(datamunge_cv_kmeans_segment(image::detail::image_ref(img), k, max_iterations, seed, nullptr));
    image::Image out(img.width(), img.height(), image::ImageMode::RGB);
    base::check(datamunge_cv_kmeans_segment(image::detail::image_ref(img), k, max_iterations, seed, out.data().data()));
    return out;
}

} // namespace datamunge::cv
