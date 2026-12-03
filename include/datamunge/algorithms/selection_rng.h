/** @file selection_rng.h
 *  @brief Shared historical xorshift selection stream (13/7/17), not a cryptographic generator.
 *
 *  C++: datamunge/algorithms/selection_rng.hpp (detail::SelRng) wraps these inline functions;
 *  the selection operators (tournament, stochastic universal sampling, ...) draw from it.
 */
#ifndef DATAMUNGE_ALGORITHMS_SELECTION_RNG_H
#define DATAMUNGE_ALGORITHMS_SELECTION_RNG_H

#include <datamunge/base/export.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Nonzero state used when the seed is zero. */
#define DATAMUNGE_ALGORITHMS_SELECTION_RNG_FALLBACK_SEED 0x9E3779B97F4A7C15ULL

/** @brief Invocation-owned historical selection engine state. */
typedef struct datamunge_algorithms_SelRng {
  uint64_t s; /**< Mutable xorshift state (never zero after init). */
} datamunge_algorithms_SelRng;

/** @brief Initializes the engine; a zero seed uses the fixed nonzero fallback.
 *  @param seed Complete unsigned seed.
 *  @return The engine. */
DATAMUNGE_C_INLINE datamunge_algorithms_SelRng datamunge_algorithms_SelRng_init(uint64_t seed) {
  datamunge_algorithms_SelRng r;
  r.s = seed ? seed : DATAMUNGE_ALGORITHMS_SELECTION_RNG_FALLBACK_SEED;
  return r;
}

/** @brief Advances the 13/7/17 xorshift transition.
 *  @param rng The engine.
 *  @return The next 64-bit word. */
DATAMUNGE_C_INLINE uint64_t datamunge_algorithms_SelRng_next(datamunge_algorithms_SelRng* rng) {
  rng->s ^= rng->s << 13;
  rng->s ^= rng->s >> 7;
  rng->s ^= rng->s << 17;
  return rng->s;
}

/** @brief Draws a top-53-bit half-open unit fraction.
 *  @param rng The engine.
 *  @return A double in [0, 1). */
DATAMUNGE_C_INLINE double datamunge_algorithms_SelRng_uniform(datamunge_algorithms_SelRng* rng) {
  return (double)(datamunge_algorithms_SelRng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

/** @brief The historical modulo-index primitive (modulo bias is not removed).
 *  @param rng The engine.
 *  @param n Strictly positive modulus (the caller must ensure n > 0).
 *  @return The next word modulo n. */
DATAMUNGE_C_INLINE size_t datamunge_algorithms_SelRng_below(datamunge_algorithms_SelRng* rng, size_t n) {
  return (size_t)(datamunge_algorithms_SelRng_next(rng) % n);
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SELECTION_RNG_H */
