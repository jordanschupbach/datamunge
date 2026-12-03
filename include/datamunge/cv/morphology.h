/** @file morphology.h
 *  @brief Binary morphology (erosion, dilation, opening, closing) of 8-bit images stored as
 *         (data, width, height, mode) buffers.
 *
 *  The source is converted to grayscale first; a pixel is foreground when its luma is >= 128
 *  (image threshold convention) and pixels outside the image count as background. Results are
 *  Grayscale 0/255 images written to caller buffers of width * height bytes.
 *
 *  C++: datamunge/cv/morphology.hpp (erode, dilate, morphological_open, morphological_close)
 *  wraps this API inline.
 */
#ifndef DATAMUNGE_CV_MORPHOLOGY_H
#define DATAMUNGE_CV_MORPHOLOGY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Neighbourhood shape of the structuring element (C++ StructuringElement, same values). */
typedef enum datamunge_cv_StructuringElement {
  DATAMUNGE_CV_SQUARE = 0, /**< The (2 radius + 1)^2 square. */
  DATAMUNGE_CV_CROSS  = 1  /**< The plus shape (dx == 0 or dy == 0) within the square. */
} datamunge_cv_StructuringElement;

/** @brief Whether offset (dx, dy) lies in structuring element @p se of @p radius. */
DATAMUNGE_C_API int datamunge_cv_in_structuring_element(datamunge_cv_StructuringElement se, int dx, int dy,
                                                        int radius);

/** @brief Binary erosion: 255 where every element pixel is foreground, else 0.
 *  @param src Source image.  @param se Element shape.  @param radius Element radius (a negative
 *         radius gives an empty element: every pixel stays foreground).
 *  @param dst Receives width * height bytes.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a get_pixel error of an unknown mode. */
DATAMUNGE_C_API datamunge_status datamunge_cv_erode(datamunge_image_ImageRef src, datamunge_cv_StructuringElement se,
                                                    int radius, uint8_t* dst);

/** @brief Binary dilation: 255 where any element pixel is foreground, else 0.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a get_pixel error of an unknown mode. */
DATAMUNGE_C_API datamunge_status datamunge_cv_dilate(datamunge_image_ImageRef src, datamunge_cv_StructuringElement se,
                                                     int radius, uint8_t* dst);

/** @brief Opening: dilate(erode(src)).
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a get_pixel error of an unknown mode. */
DATAMUNGE_C_API datamunge_status datamunge_cv_morphological_open(datamunge_image_ImageRef        src,
                                                                 datamunge_cv_StructuringElement se, int radius,
                                                                 uint8_t* dst);

/** @brief Closing: erode(dilate(src)).
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a get_pixel error of an unknown mode. */
DATAMUNGE_C_API datamunge_status datamunge_cv_morphological_close(datamunge_image_ImageRef        src,
                                                                  datamunge_cv_StructuringElement se, int radius,
                                                                  uint8_t* dst);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_MORPHOLOGY_H */
