/** @file bar_images.c
 *  @brief Native balanced bar geometry, clipping, and random draw scheduling. */

#include <datamunge/base/alloc.h>
#include <datamunge/nn/bar_images.h>
#include <datamunge/nn/shape.h>
#include <math.h>

datamunge_status datamunge_nn_bar_image_plan(
    int64_t                      per_class,
    datamunge_nn_BarImageOptions o,
    datamunge_nn_BarImagePlan*   out) {
  if (!out || per_class < 1 || o.side < 1 || o.thickness < 1 || o.thickness > o.side ||
      !isfinite(o.noise_stddev) || o.noise_stddev < 0 || !datamunge_nn_dtype_is_floating(o.dtype))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "bar images: invalid count, geometry, noise or floating dtype");
  const int64_t last = o.max_position == -1 ? o.side - o.thickness : o.max_position;
  if (o.min_position < 0 || last < o.min_position || last > o.side - o.thickness)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bar images: invalid position interval");
  if (per_class > INT64_MAX / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "bar images: sample count overflow");

  const int64_t rows         = per_class * 2;
  const int64_t dimensions[] = {rows, o.side, o.side, 1};
  int64_t       elements;
  if (datamunge_nn_shape_numel(dimensions, 4, &elements) != DATAMUNGE_OK ||
      (uint64_t)elements > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "bar images: tensor dimensions overflow");
  *out = (datamunge_nn_BarImagePlan){rows, elements / rows, elements, last};
  return DATAMUNGE_OK;
}

/** @brief Write one packed image and its independent exact mask at the chosen precision. */
#define WRITE_IMAGE(NAME, TYPE)                                                           \
  static void NAME(                                                                       \
      TYPE*         images,                                                               \
      TYPE*         masks,                                                                \
      int64_t       side,                                                                 \
      int64_t       first,                                                                \
      int64_t       last,                                                                 \
      bool          vertical,                                                             \
      const double* samples) {                                                            \
    size_t index = 0;                                                                     \
    for (int64_t y = 0; y < side; ++y) {                                                  \
      for (int64_t x = 0; x < side; ++x, ++index) {                                       \
        const int64_t coordinate = vertical ? x : y;                                      \
        const double  mask       = coordinate >= first && coordinate < last ? 1.0 : 0.0;  \
        const double  value      = mask + (samples ? samples[index] : 0.0);               \
        masks[index]             = (TYPE)mask;                                            \
        images[index]            = (TYPE)(value < 0.0 ? 0.0 : value > 1.0 ? 1.0 : value); \
      }                                                                                   \
    }                                                                                     \
  }

WRITE_IMAGE(write_f32, float)
WRITE_IMAGE(write_f64, double)
#undef WRITE_IMAGE

/** @brief Generate each image before advancing to the next row and shuffle on success. */
static datamunge_status generate(
    datamunge_nn_BarImageOptions       o,
    datamunge_nn_BarImagePlan          plan,
    const datamunge_nn_BarImageRandom* random,
    datamunge_nn_BarImageBuffers       out,
    double*                            samples) {
  for (int64_t row = 0; row < plan.rows; ++row) {
    int64_t first;
    DATAMUNGE_TRY(random->position(random->user, o.min_position, plan.last_position, &first));
    if (first < o.min_position || first > plan.last_position)
      return datamunge_error(
          DATAMUNGE_OUT_OF_RANGE, "bar images: random position outside interval");
    if (samples)
      DATAMUNGE_TRY(random->noise(random->user, o.noise_stddev, samples, (size_t)plan.pixels));
    const bool vertical    = row % 2 != 0;
    out.labels[row]        = vertical;
    out.positions[row]     = first;
    out.shuffled_rows[row] = row;

    const int64_t offset = row * plan.pixels;
    const int64_t last   = first + o.thickness;
    if (o.dtype == DATAMUNGE_NN_FLOAT32)
      write_f32(
          (float*)out.images + offset,
          (float*)out.mask + offset,
          o.side,
          first,
          last,
          vertical,
          samples);
    else
      write_f64(
          (double*)out.images + offset,
          (double*)out.mask + offset,
          o.side,
          first,
          last,
          vertical,
          samples);
  }
  return random->shuffle(random->user, out.shuffled_rows, (size_t)plan.rows);
}

datamunge_status datamunge_nn_make_bar_images(
    int64_t                            per_class,
    datamunge_nn_BarImageOptions       options,
    const datamunge_nn_BarImageRandom* random,
    datamunge_nn_BarImageBuffers       output) {
  datamunge_nn_BarImagePlan plan;
  DATAMUNGE_TRY(datamunge_nn_bar_image_plan(per_class, options, &plan));
  if (!random || !random->position || !random->shuffle ||
      (options.noise_stddev > 0 && !random->noise) || !output.images || !output.mask ||
      !output.labels || !output.positions || !output.shuffled_rows)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "bar images: missing random provider or output storage");
  double* samples = NULL;
  if (options.noise_stddev > 0) {
    samples = datamunge_alloc((size_t)plan.pixels * sizeof *samples);
    if (!samples)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "bar images: noise workspace");
  }
  const datamunge_status status = generate(options, plan, random, output, samples);
  datamunge_free(samples);
  return status;
}
