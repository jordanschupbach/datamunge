/** @file segmentation.h
 *  @brief Image segmentation: connected-component labeling, Otsu's threshold and k-means
 *         colour clustering of 8-bit images stored as (data, width, height, mode) buffers.
 *
 *  k-means draws from MT19937 (32-bit, datamunge_random_MersenneTwister32) seeded with the
 *  caller's seed through the library samplers (random.h): uniform_u64() for the first centroid
 *  and uniform01() for the k-means++ roulette.
 *
 *  C++: datamunge/cv/segmentation.hpp (connected_components, otsu_threshold, kmeans_segment)
 *  wraps this API inline.
 */
#ifndef DATAMUNGE_CV_SEGMENTATION_H
#define DATAMUNGE_CV_SEGMENTATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Labels the foreground (luma >= 128) connected regions of @p src by flood fill.
 *
 *  Pixels are scanned row by row; each unlabeled foreground pixel starts label 1, 2, ...
 *  Background pixels get 0.
 *  @param src Source image.  @param eight_connected Nonzero for 8-neighbourhoods, 0 for 4.
 *  @param labels Receives width * height labels (row-major).  @param count Receives the number
 *         of components.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a get_pixel error of an unknown mode. */
DATAMUNGE_C_API datamunge_status datamunge_cv_connected_components(datamunge_image_ImageRef src, int eight_connected,
                                                                   int* labels, int* count);

/** @brief Otsu's threshold: 1 + the grey level maximizing the between-class variance (pixels
 *         at or above the result are foreground).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("otsu_threshold: image must be non-empty"),
 *          DATAMUNGE_NO_MEMORY or a get_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_cv_otsu_threshold(datamunge_image_ImageRef src, int* out);

/** @brief k-means colour segmentation (k-means++ seeding, Lloyd iterations until no
 *         assignment changes or @p max_iterations): each pixel becomes its cluster's rounded
 *         mean colour.
 *  @param src Source image.  @param k Cluster count.  @param max_iterations Lloyd iterations.
 *  @param seed MT19937 seed.  @param dst Receives the RGB result (3 * width * height bytes).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("kmeans_segment: k must be positive",
 *          "kmeans_segment: k cannot exceed the number of pixels"); DATAMUNGE_NO_MEMORY; or a
 *          get_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_cv_kmeans_segment(datamunge_image_ImageRef src, int k, int max_iterations,
                                                             uint32_t seed, uint8_t* dst);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_SEGMENTATION_H */
