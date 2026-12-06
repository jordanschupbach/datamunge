/** @file random_impl.h
 *  @brief Scalar NN draws shared by the C API, bulk samplers, and C++ wrapper. */
#ifndef DATAMUNGE_NN_RANDOM_IMPL_H
#define DATAMUNGE_NN_RANDOM_IMPL_H

#include "datamunge/nn/random.h"
#include "../random/random_impl.h"
#include <math.h>

/** @brief Expand one raw word to a double in [0, 1). */
static inline double datamunge_nn_uniform_inline(datamunge_nn_Generator* generator) {
  return (double)(datamunge_random_xoshiro_next_inline(&generator->engine) >> 11) * 0x1.0p-53;
}

/** @brief Draw a standard normal by pairing two Box-Muller samples. */
static inline double datamunge_nn_normal_inline(datamunge_nn_Generator* generator) {
  if (generator->has_spare) {
    generator->has_spare = false;
    return generator->spare;
  }
  double u1 = datamunge_nn_uniform_inline(generator);
  while (u1 <= 0.0)
    u1 = datamunge_nn_uniform_inline(generator);
  const double u2 = datamunge_nn_uniform_inline(generator);
  const double radius = sqrt(-2.0 * log(u1));
  const double angle = 2.0 * 3.14159265358979323846 * u2;
  generator->spare = radius * sin(angle);
  generator->has_spare = true;
  return radius * cos(angle);
}

/** @brief Find the exclusive endpoint of a multiple of span in the raw word range. */
static inline uint64_t datamunge_nn_random_cutoff(uint64_t span) {
  return UINT64_MAX - UINT64_MAX % span;
}

/** @brief Reject raw words outside the largest complete interval. */
static inline uint64_t datamunge_nn_below_inline(
    datamunge_nn_Generator* generator, uint64_t span, uint64_t cutoff) {
  uint64_t value;
  do {
    value = datamunge_random_xoshiro_next_inline(&generator->engine);
  } while (value >= cutoff);
  return value % span;
}

#endif
