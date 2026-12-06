/** @file image_io.h
 *  @brief Host tensor image quantization and sample-sheet assembly.
 *  C++: image_io.hpp. */
#ifndef DATAMUNGE_NN_IMAGE_IO_H
#define DATAMUNGE_NN_IMAGE_IO_H

#include <datamunge/image/image.h>
#include <datamunge/nn/dtype.h>

DATAMUNGE_C_BEGIN

/** @brief Resolve a tensor's pixel dimensions and channel mode.
 *  @param shape Layout [H,W], [H,W,C] or [1,H,W,C].
 *  @param rank Number of dimensions.
 *  @param width Receives W.
 *  @param height Receives H.
 *  @param mode Receives the image mode for one through four channels.
 *  @return DATAMUNGE_OK or an argument or dimension error.
 *  @see datamunge_nn_image_to_u8() */
DATAMUNGE_C_API datamunge_status datamunge_nn_image_dimensions(
    const int64_t* shape, size_t rank, int* width, int* height, datamunge_image_ImageMode* mode);

/** @brief Map packed host tensor values from [low,high] to bytes.
 *  Values clamp to [0,255], ties round up and NaN maps to zero.
 *  @param input Packed, aligned source with count elements.
 *  @param count Number of elements.
 *  @param dtype Source datamunge_nn_DType.
 *  @param low Value mapped to zero.
 *  @param high Value mapped to 255. Must be greater than low.
 *  @param output Array of count bytes, disjoint from input.
 *  @return DATAMUNGE_OK or an argument or extent error.
 *  @par Example
 *  @code
 *  const float input[] = {-1, 0, 1};
 *  uint8_t pixels[3];
 *  datamunge_nn_image_to_u8(input, 3, DATAMUNGE_NN_FLOAT32, -1, 1, pixels);
 *  // pixels is {0, 128, 255}.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_image_to_u8(
    const void* input, size_t count, int dtype, double low, double high, uint8_t* output);

/** @brief Convert packed pixels to host tensor elements in the range [0,255].
 *  Bool records whether each byte is nonzero.
 *  @param input Packed pixel bytes.
 *  @param count Number of byte values to convert.
 *  @param dtype Destination datamunge_nn_DType.
 *  @param output Array of count aligned elements, disjoint from input.
 *  @return DATAMUNGE_OK or an argument or extent error.
 *  @see datamunge_nn_image_to_u8() */
DATAMUNGE_C_API datamunge_status datamunge_nn_image_from_u8(
    const uint8_t* input, size_t count, int dtype, void* output);

/** @brief Prepared geometry for a packed row-major sample sheet. */
typedef struct datamunge_nn_ImageGridPlan {
  int64_t images;       /**< Number of tiles to place. */
  int64_t height;       /**< Height of an input image before scaling. */
  int64_t width;        /**< Width of an input image before scaling. */
  int64_t channels;     /**< Input and output channel count. */
  int64_t tiles_across; /**< Number of tile columns. */
  int64_t padding;      /**< Pixels between adjacent tiles. */
  int64_t scale;        /**< Replication factor on each spatial axis. */
  int64_t shape[3];     /**< Output HWC dimensions. */
  int64_t input_count;  /**< Number of input elements. */
  int64_t output_count; /**< Number of output elements. */
} datamunge_nn_ImageGridPlan;

/** @brief Determine the output geometry of a padded and optionally enlarged sample sheet.
 *  @param shape Borrowed [N,H,W,C] or grayscale [N,H,W] dimensions with N positive.
 *  @param rank Number of dimensions.
 *  @param columns Desired number of tile columns. Zero picks ceil(sqrt(N)).
 *  @param padding Nonnegative separation between tiles.
 *  @param scale Positive per-axis replication factor.
 *  @param plan Receives the validated geometry.
 *  @return DATAMUNGE_OK or an argument or extent error.
 *  @see datamunge_nn_image_grid_packed() */
DATAMUNGE_C_API datamunge_status datamunge_nn_image_grid_plan(
    const int64_t* shape, size_t rank, int64_t columns, int64_t padding, int64_t scale,
    datamunge_nn_ImageGridPlan* plan);

/** @brief Tile a packed image batch, filling gaps and unused tiles with pad_value.
 *  @param plan Validated geometry from datamunge_nn_image_grid_plan().
 *  @param input Packed source, with plan->input_count elements.
 *  @param dtype Common input and output datamunge_nn_DType.
 *  @param pad_value Value converted to dtype before filling the sheet.
 *  @param output Packed array of plan->output_count elements, disjoint from input.
 *  @return DATAMUNGE_OK or an argument, extent or execution error.
 *  @par Example
 *  @code
 *  const int64_t shape[] = {2, 1, 2};
 *  const float batch[] = {1, 2, 3, 4};
 *  float sheet[5];
 *  datamunge_nn_ImageGridPlan plan;
 *  datamunge_nn_image_grid_plan(shape, 3, 2, 1, 1, &plan);
 *  datamunge_nn_image_grid_packed(&plan, batch, DATAMUNGE_NN_FLOAT32, -1, sheet);
 *  // sheet is {1, 2, -1, 3, 4}.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_image_grid_packed(
    const datamunge_nn_ImageGridPlan* plan, const void* input, int dtype, double pad_value, void* output);

DATAMUNGE_C_END
#endif
