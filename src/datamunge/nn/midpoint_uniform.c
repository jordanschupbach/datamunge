/** @file midpoint_uniform.c
 *  @brief Packed uniform coordinates from the raw output of a local MT19937. */
#include <datamunge/nn/midpoint_uniform.h>
#include "../random/random_impl.h"

#include "dtype_impl.h"

/** @brief Convert one raw word to the center of its uniform subinterval. */
static double next_midpoint(datamunge_random_MersenneTwister32* engine) {
  return ((double)datamunge_random_mt32_next_inline(engine) + 0.5) / 4294967296.0;
}

datamunge_status datamunge_nn_midpoint_uniform(
    int64_t rows, int64_t columns, uint32_t seed, int dtype, void* out) {
  if (rows <= 0 || columns <= 0 || rows > INT64_MAX / columns ||
      !datamunge_nn_dtype_is_floating(dtype) || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid midpoint uniform geometry or dtype");
  const uint64_t count = (uint64_t)(rows * columns);
  if (count > SIZE_MAX / datamunge_nn_dtype_size_inline(dtype))
    return datamunge_error(DATAMUNGE_OVERFLOW, "midpoint uniform: buffer extent overflows size_t");

  datamunge_random_MersenneTwister32 engine;
  datamunge_random_MersenneTwister32_seed(&engine, seed);
  if (dtype == DATAMUNGE_NN_FLOAT32) {
    float* values = (float*)out;
    for (size_t i = 0; i < count; ++i) values[i] = (float)next_midpoint(&engine);
  } else {
    double* values = (double*)out;
    for (size_t i = 0; i < count; ++i) values[i] = next_midpoint(&engine);
  }
  return DATAMUNGE_OK;
}
