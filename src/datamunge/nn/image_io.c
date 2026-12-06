/** @file image_io.c
 *  @brief Native pixel conversion and padded image grids. */
#include <datamunge/nn/image_io.h>
#include <datamunge/nn/host_storage.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#include "dtype_impl.h"
#include "shape_impl.h"

datamunge_status datamunge_nn_image_dimensions(
    const int64_t* shape, size_t rank, int* width, int* height, datamunge_image_ImageMode* mode) {
  if (!shape || !width || !height || !mode ||
      (rank != 2 && rank != 3 && (rank != 4 || shape[0] != 1)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "to_image: expected [H, W], [H, W, C] or [1, H, W, C]");
  const size_t axis = rank == 4 ? 1 : 0;
  const int64_t h = shape[axis], w = shape[axis + 1], c = rank == 2 ? 1 : shape[axis + 2];
  if (c < 1 || c > 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "to_image: expected 1, 2, 3 or 4 channels, got %" PRId64, c);
  if (h < 0 || w < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Image: width and height must be non-negative");
  if (h > INT_MAX || w > INT_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "to_image: dimensions exceed image limits");
  *width = (int)w;
  *height = (int)h;
  *mode = (datamunge_image_ImageMode)c;
  return DATAMUNGE_OK;
}

/** @brief Clamp and round without rounding an additional half-pixel addition. */
static inline uint8_t pixel(double value) {
  if (!(value > 0)) return 0;
  if (value >= 255) return 255;
  const int whole = (int)value;
  return (uint8_t)(whole + (value - whole >= 0.5));
}

#define PIXELS_TO_BYTES(T, VALUE)                                                                       \
  do {                                                                                                 \
    const T* values = input;                                                                           \
    for (size_t i = 0; i < count; ++i) output[i] = pixel(((VALUE) - low) * scale);                       \
  } while (0)

datamunge_status datamunge_nn_image_to_u8(
    const void* input, size_t count, int dtype, double low, double high, uint8_t* output) {
  if (!(high > low))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "to_image: need high > low");
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (!width || (count && (!input || !output)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "to_image: invalid pixel storage");
  if (count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "to_image: pixel extent overflow");
  const double scale = 255.0 / (high - low);
  switch (dtype) {
    case DATAMUNGE_NN_BOOL: PIXELS_TO_BYTES(uint8_t, (double)(values[i] != 0)); break;
    case DATAMUNGE_NN_INT32: PIXELS_TO_BYTES(int32_t, (double)values[i]); break;
    case DATAMUNGE_NN_INT64: PIXELS_TO_BYTES(int64_t, (double)values[i]); break;
    case DATAMUNGE_NN_FLOAT32: PIXELS_TO_BYTES(float, (double)values[i]); break;
    case DATAMUNGE_NN_FLOAT64: PIXELS_TO_BYTES(double, values[i]); break;
  }
  return DATAMUNGE_OK;
}

#undef PIXELS_TO_BYTES

#define PIXELS_FROM_BYTES(T, VALUE)                                                                     \
  do {                                                                                                  \
    T* values = output;                                                                                \
    for (size_t i = 0; i < count; ++i) values[i] = (T)(VALUE);                                           \
  } while (0)

datamunge_status datamunge_nn_image_from_u8(const uint8_t* input, size_t count, int dtype, void* output) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (!width)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "nn: unknown dtype");
  if (count && (!input || !output))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "from_image: invalid pixel storage");
  if (count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "from_image: pixel extent overflow");
  switch (dtype) {
    case DATAMUNGE_NN_BOOL: PIXELS_FROM_BYTES(uint8_t, input[i] != 0); break;
    case DATAMUNGE_NN_INT32: PIXELS_FROM_BYTES(int32_t, input[i]); break;
    case DATAMUNGE_NN_INT64: PIXELS_FROM_BYTES(int64_t, input[i]); break;
    case DATAMUNGE_NN_FLOAT32: PIXELS_FROM_BYTES(float, input[i]); break;
    case DATAMUNGE_NN_FLOAT64: PIXELS_FROM_BYTES(double, input[i]); break;
  }
  return DATAMUNGE_OK;
}

#undef PIXELS_FROM_BYTES

/** @brief Compute one output axis including the padding between tiles. */
static datamunge_status grid_extent(int64_t tiles, int64_t length, int64_t padding, int64_t* out) {
  if (length > INT64_MAX / tiles ||
      (tiles > 1 && padding > (INT64_MAX - tiles * length) / (tiles - 1)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "image_grid: sheet dimensions overflow");
  *out = tiles * length + (tiles - 1) * padding;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_image_grid_plan(
    const int64_t* shape, size_t rank, int64_t columns, int64_t padding, int64_t scale,
    datamunge_nn_ImageGridPlan* out) {
  if (!shape || !out || (rank != 3 && rank != 4) || shape[0] <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image_grid: expected a nonempty [N, H, W, C] or [N, H, W] batch");
  if (columns < 0 || padding < 0 || scale < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image_grid: invalid cols, padding or scale");

  const int64_t n = shape[0], h = shape[1], w = shape[2], c = rank == 4 ? shape[3] : 1;
  datamunge_nn_ImageGridPlan plan = {
      .images = n, .height = h, .width = w, .channels = c, .padding = padding, .scale = scale};
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(shape, rank, &plan.input_count));
  if (h > INT64_MAX / scale || w > INT64_MAX / scale)
    return datamunge_error(DATAMUNGE_OVERFLOW, "image_grid: scaled dimensions overflow");
  if (!columns) columns = (int64_t)ceil(sqrt((double)n));
  if (columns > n) columns = n;
  plan.tiles_across = columns;
  DATAMUNGE_TRY(grid_extent(1 + (n - 1) / columns, h * scale, padding, &plan.shape[0]));
  DATAMUNGE_TRY(grid_extent(columns, w * scale, padding, &plan.shape[1]));
  plan.shape[2] = c;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(plan.shape, 3, &plan.output_count));
  *out = plan;
  return DATAMUNGE_OK;
}

/** @brief Enlarge a packed row by repeating each pixel bit for bit. */
static void scale_row(
    uint8_t* target, const uint8_t* source, size_t width, size_t pixel_bytes, size_t scale) {
  for (size_t x = 0; x < width; ++x) {
    for (size_t r = 0; r < scale; ++r)
      memcpy(target + r * pixel_bytes, source, pixel_bytes);
    source += pixel_bytes;
    target += scale * pixel_bytes;
  }
}

datamunge_status datamunge_nn_image_grid_packed(
    const datamunge_nn_ImageGridPlan* p, const void* input, int dtype, double pad_value, void* output) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (!p || !width || (p->input_count && !input) || (p->output_count && !output))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image_grid: invalid pixel storage");
  if ((uint64_t)p->input_count > SIZE_MAX / width || (uint64_t)p->output_count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "image_grid: pixel extent overflow");

  uint8_t pattern[8];
  DATAMUNGE_TRY(datamunge_nn_dtype_scalar_pattern_inline(dtype, pad_value, true, pattern));
  const datamunge_nn_HostLayout target = {(size_t)p->output_count * width, NULL, 0};
  DATAMUNGE_TRY(datamunge_nn_host_fill(output, target, pattern, width, p->shape, 3));
  if (!p->input_count)
    return DATAMUNGE_OK;
  const size_t stride = (size_t)p->shape[1] * (size_t)p->channels * width;
  const size_t pixel_bytes = (size_t)p->channels * width;
  const size_t row_bytes = (size_t)p->width * pixel_bytes, scale = (size_t)p->scale;
  const uint8_t* source = input;
  for (int64_t i = 0; i < p->images; ++i) {
    const int64_t tile_y = i / p->tiles_across, tile_x = i % p->tiles_across;
    const size_t y0 = (size_t)(tile_y * (p->height * p->scale) + tile_y * p->padding);
    const size_t x0 = (size_t)(tile_x * (p->width * p->scale) + tile_x * p->padding);
    uint8_t* tile = (uint8_t*)output + y0 * stride + x0 * pixel_bytes;
    for (int64_t y = 0; y < p->height; ++y) {
      uint8_t* row = tile + (size_t)y * scale * stride;
      if (scale == 1)
        memcpy(row, source, row_bytes);
      else {
        scale_row(row, source, (size_t)p->width, pixel_bytes, scale);
        for (size_t r = 1; r < scale; ++r)
          memcpy(row + r * stride, row, row_bytes * scale);
      }
      source += row_bytes;
    }
  }
  return DATAMUNGE_OK;
}
