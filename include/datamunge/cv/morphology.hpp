#pragma once

#include <datamunge/cv/morphology.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/color.hpp>
#include <datamunge/image/image.hpp>

#include <cstdlib>

namespace datamunge::cv {

/// @brief The neighborhood shape morphological operations probe around each pixel.
enum class StructuringElement { Square, Cross };

namespace detail {
[[nodiscard]] inline bool in_structuring_element(StructuringElement se, int dx, int dy, int radius) {
    return datamunge_cv_in_structuring_element(static_cast<datamunge_cv_StructuringElement>(se), dx, dy, radius) != 0;
}

[[nodiscard]] inline bool is_foreground(const image::Image& img, int x, int y) { return img.get_pixel(x, y).r >= 128; }
} // namespace detail

/// @brief Binary erosion: a pixel stays foreground (luma >= 128, matching image::threshold()'s
///        convention) only if EVERY pixel within the structuring element centered on it is
///        also foreground -- shrinks foreground regions and removes thin protrusions. Returns
///        a Grayscale image with 0/255 values. Pixels outside the image count as background.
[[nodiscard]] inline image::Image erode(const image::Image& img, StructuringElement se = StructuringElement::Square, int radius = 1) {
    image::Image out(img.width(), img.height(), image::ImageMode::Grayscale);
    base::check(datamunge_cv_erode(image::detail::image_ref(img), static_cast<datamunge_cv_StructuringElement>(se), radius,
                    out.data().data()));
    return out;
}

/// @brief Binary dilation: a pixel becomes foreground if ANY pixel within the structuring
///        element centered on it is foreground -- grows foreground regions and fills small
///        gaps. Returns a Grayscale image with 0/255 values.
[[nodiscard]] inline image::Image dilate(const image::Image& img, StructuringElement se = StructuringElement::Square, int radius = 1) {
    image::Image out(img.width(), img.height(), image::ImageMode::Grayscale);
    base::check(datamunge_cv_dilate(image::detail::image_ref(img), static_cast<datamunge_cv_StructuringElement>(se), radius,
                    out.data().data()));
    return out;
}

/// @brief Morphological opening (erode then dilate): removes small foreground specks and thin
///        protrusions while leaving the size of larger regions roughly unchanged.
[[nodiscard]] inline image::Image morphological_open(const image::Image& img, StructuringElement se = StructuringElement::Square,
                                                       int radius = 1) {
    image::Image out(img.width(), img.height(), image::ImageMode::Grayscale);
    base::check(datamunge_cv_morphological_open(image::detail::image_ref(img), static_cast<datamunge_cv_StructuringElement>(se), radius,
                    out.data().data()));
    return out;
}

/// @brief Morphological closing (dilate then erode): fills small holes and gaps in foreground
///        regions while leaving their overall size roughly unchanged.
[[nodiscard]] inline image::Image morphological_close(const image::Image& img, StructuringElement se = StructuringElement::Square,
                                                        int radius = 1) {
    image::Image out(img.width(), img.height(), image::ImageMode::Grayscale);
    base::check(datamunge_cv_morphological_close(image::detail::image_ref(img), static_cast<datamunge_cv_StructuringElement>(se), radius,
                    out.data().data()));
    return out;
}

} // namespace datamunge::cv
