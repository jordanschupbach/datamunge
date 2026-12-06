/** @file bar_images.h
 *  @brief Validated generation of noisy bar images and their true masks. */
#ifndef DATAMUNGE_NN_BAR_IMAGES_H
#define DATAMUNGE_NN_BAR_IMAGES_H

#include <datamunge/nn/dtype.h>

DATAMUNGE_C_BEGIN

/** @brief Geometry, sample range and output dtype for a bar-image dataset. */
typedef struct datamunge_nn_BarImageOptions {
  int64_t side;         /**< Positive square image side. */
  int64_t thickness;    /**< Positive thickness, at most side. */
  int64_t min_position; /**< Inclusive minimum bar start. */
  int64_t max_position; /**< Inclusive maximum start, or -1 for side minus thickness. */
  double  noise_stddev; /**< Finite nonnegative Gaussian scale. */
  int     dtype;        /**< DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64. */
} datamunge_nn_BarImageOptions;

/** @brief Validated extents for the generated buffers. */
typedef struct datamunge_nn_BarImagePlan {
  int64_t rows;          /**< Number of images and of entries in each metadata array. */
  int64_t pixels;        /**< Number of pixels per image. */
  int64_t elements;      /**< Total pixel count in the image or mask buffer. */
  int64_t last_position; /**< Resolved inclusive upper bound for the bar start. */
} datamunge_nn_BarImagePlan;

/** @brief Borrow distinct output buffers sized according to a bar-image plan. */
typedef struct datamunge_nn_BarImageBuffers {
  void*    images;        /**< Packed [rows,side,side,1] values in the requested dtype. */
  void*    mask;          /**< Packed true membership, in the requested dtype. */
  int64_t* labels;        /**< One label per row, horizontal zero or vertical one. */
  int64_t* positions;     /**< Bar start for each row. */
  int64_t* shuffled_rows; /**< Complete permutation of original rows. */
} datamunge_nn_BarImageBuffers;

/** @brief Random primitives sharing one caller-owned stream. */
typedef struct datamunge_nn_BarImageRandom {
  void* user; /**< Caller-specific random state. */
  /** @brief Draw one integer in the supplied inclusive interval. */
  datamunge_status (*position)(void* user, int64_t first, int64_t last, int64_t* out);
  /** @brief Fill independent zero-mean Gaussian draws for one image, in row-major order. */
  datamunge_status (*noise)(void* user, double stddev, double* out, size_t count);
  /** @brief Shuffle the original row IDs in place after generating all images. */
  datamunge_status (*shuffle)(void* user, int64_t* ids, size_t count);
} datamunge_nn_BarImageRandom;

/** @brief Validate bar-image options and compute buffer sizes.
 *  @param per_class Positive number of samples per orientation.
 *  @param options Geometry and dtype.
 *  @param out Receives the computed extents.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code{.c}
 *  const datamunge_nn_BarImageOptions options = {3, 1, 0, -1, 0, DATAMUNGE_NN_FLOAT32};
 *  datamunge_nn_BarImagePlan plan;
 *  datamunge_nn_bar_image_plan(2, options, &plan); // Four images with 36 total pixels.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_bar_image_plan(
    int64_t                      per_class,
    datamunge_nn_BarImageOptions options,
    datamunge_nn_BarImagePlan*   out);

/** @brief Generate alternating horizontal and vertical bars, then shuffle their row IDs.
 *  Draw one position followed by one noise block per image. A zero noise scale skips noise.
 *  Pixels are clipped to [0,1]. Masks reflect noiseless geometry.
 *  @param per_class Number of samples per orientation.
 *  @param options Geometry, noise scale and dtype.
 *  @param random Caller-owned random provider. Its noise callback is optional with zero noise.
 *  @param output Distinct initialized pointers to caller-owned writable storage.
 *  @return DATAMUNGE_OK, a validation or allocation error, or a callback failure.
 *          Outputs may be partially written after a callback failure.
 *  @par Example
 *  @code{.c}
 *  // With suitably sized buffers and a configured random provider:
 *  datamunge_nn_make_bar_images(2, options, &random, output);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_make_bar_images(
    int64_t                            per_class,
    datamunge_nn_BarImageOptions       options,
    const datamunge_nn_BarImageRandom* random,
    datamunge_nn_BarImageBuffers       output);

DATAMUNGE_C_END
#endif
