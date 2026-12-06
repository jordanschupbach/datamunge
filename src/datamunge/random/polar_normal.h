/** @file polar_normal.h
 *  @brief Private seeded polar stream matching the GNU C++ normal draw order.
 */
#ifndef DATAMUNGE_RANDOM_POLAR_NORMAL_H
#define DATAMUNGE_RANDOM_POLAR_NORMAL_H

#include "random_impl.h"
#include <math.h>
#include <stdbool.h>

/** @brief Raw MT19937-64 state and the spare from the last accepted pair. */
typedef struct datamunge_random_PolarNormal {
  datamunge_random_MersenneTwister64 engine; /**< Word generator. */
  double spare; /**< Cached standard-normal draw. */
  bool saved; /**< Whether the cached draw is available. */
} datamunge_random_PolarNormal;

/** @brief Draws a standard normal using the second coordinate first and caching the first.
 *  @param state Seeded stream. Consumes the spare or advances the word generator and caches a spare.
 *  @return A standard-normal variate.
 */
static inline double datamunge_random_polar_normal(datamunge_random_PolarNormal* state) {
  if (state->saved) {
    state->saved = false;
    return state->spare;
  }
  double x, y, r2;
  do {
    x = 2 * datamunge_random_uniform_full_word(datamunge_random_MersenneTwister64_next(&state->engine)) - 1;
    y = 2 * datamunge_random_uniform_full_word(datamunge_random_MersenneTwister64_next(&state->engine)) - 1;
    r2 = x * x + y * y;
  } while (r2 > 1 || r2 == 0);
  const double scale = sqrt(-2 * log(r2) / r2);
  state->spare = x * scale;
  state->saved = true;
  return y * scale;
}

#endif
