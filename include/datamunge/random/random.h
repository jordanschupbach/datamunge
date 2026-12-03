/** @file random.h
 *  @brief Deterministic pseudorandom engines (and ChaCha20) and the common samplers behind
 *         them: uniform grid, bounded integers, Bernoulli, exponential and Box-Muller normal.
 *
 *  Engines with fixed-size state are plain structs (copy one to fork its stream). Acorn64 and
 *  LaggedFibonacci64 have caller-sized state and are kernels over a caller-owned word buffer.
 *
 *  Samplers draw from a datamunge_random_Source: a `next` callback over any engine plus the
 *  cached Box-Muller spare. Make one with datamunge_random_source() or an engine's `_source`
 *  helper and keep it for the whole stream, since the spare lives in it. Samplers validate
 *  their arguments before drawing; a failing `next` (a callback error) stops them and is
 *  returned. Messages match the C++ API.
 *
 *  C++: datamunge/random/random.hpp (RandomGenerator and the engine classes).
 */
#ifndef DATAMUNGE_RANDOM_RANDOM_H
#define DATAMUNGE_RANDOM_RANDOM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ sources and samplers */

/** @brief Produces one raw 64-bit word from @p engine. */
typedef datamunge_status (*datamunge_random_NextU64)(void* engine, uint64_t* out);

/** @brief A raw word stream plus the Box-Muller spare owned by its samplers. */
typedef struct datamunge_random_Source {
  datamunge_random_NextU64 next; /**< Raw word callback. */
  void* engine;                  /**< Passed to next. */
  int has_spare;                 /**< Whether normal() returns `spare` next. */
  double spare;                  /**< Cached Box-Muller sine sample. */
} datamunge_random_Source;

/** @brief A source over @p engine with an empty normal cache. */
DATAMUNGE_C_API datamunge_random_Source datamunge_random_source(datamunge_random_NextU64 next, void* engine);

/** @brief One raw word.  @param source The source.  @param out Receives the word.
 *  @return DATAMUNGE_OK or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_random_next_u64(datamunge_random_Source* source, uint64_t* out);
/** @brief High 53 bits of one raw word on the grid [0, 1).
 *  @return DATAMUNGE_OK or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_random_uniform01(datamunge_random_Source* source, double* out);
/** @brief One draw in the finite half-open interval [lower, upper).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_random_uniform(datamunge_random_Source* source, double lower, double upper,
                                                          double* out);
/** @brief Unbiased integer in [lower, upper] (Lemire multiply-high rejection).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_random_uniform_u64(datamunge_random_Source* source, uint64_t lower,
                                                              uint64_t upper, uint64_t* out);
/** @brief uniform01() < probability.  @param out Receives 1 or 0.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_random_bernoulli(datamunge_random_Source* source, double probability,
                                                            int* out);
/** @brief -log1p(-u) / rate.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_random_exponential(datamunge_random_Source* source, double rate,
                                                              double* out);
/** @brief Standard normal (Box-Muller; the sine sample is cached in the source).
 *  @return DATAMUNGE_OK or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_random_normal(datamunge_random_Source* source, double* out);
/** @brief mean + standard_deviation * normal().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_random_normal_scaled(datamunge_random_Source* source, double mean,
                                                                double standard_deviation, double* out);

/* ------------------------------------------------------------------ SplitMix64 */

/** @brief SplitMix64: a 64-bit Weyl counter with canonical mixing. */
typedef struct datamunge_random_SplitMix64 {
  uint64_t state; /**< Weyl counter. */
} datamunge_random_SplitMix64;

/** @brief Seeds @p e (any seed). */
DATAMUNGE_C_API void datamunge_random_SplitMix64_seed(datamunge_random_SplitMix64* e, uint64_t seed);
/** @brief Next raw word. */
DATAMUNGE_C_API uint64_t datamunge_random_SplitMix64_next(datamunge_random_SplitMix64* e);
/** @brief A sampler source over @p e. */
DATAMUNGE_C_API datamunge_random_Source datamunge_random_SplitMix64_source(datamunge_random_SplitMix64* e);

/* ------------------------------------------------------------------ Acorn64 (caller buffer) */

/** @brief Fills state[0..order] from a SplitMix64 seeding (state[0] made odd).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Acorn64: order must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_random_acorn64_seed(uint64_t seed, size_t order, uint64_t* state);
/** @brief Validates an explicit state (at least two words, odd first word).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_random_acorn64_check(const uint64_t* state, size_t size);
/** @brief Advances the cumulative sums once and returns the last word. */
DATAMUNGE_C_API uint64_t datamunge_random_acorn64_next(uint64_t* state, size_t size);
/** @brief Jumps @p steps ahead in O(size^2) with binomial coefficients modulo 2^64.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_random_acorn64_discard(uint64_t* state, size_t size, uint64_t steps);

/* ------------------------------------------------------------------ Blum Blum Shub */

/** @brief Blum Blum Shub x <- x^2 mod pq (one output bit per squaring). */
typedef struct datamunge_random_BlumBlumShub {
  uint64_t modulus; /**< p * q. */
  uint64_t state;   /**< Current residue. */
} datamunge_random_BlumBlumShub;

/** @brief Seeds @p e with primes p, q = 3 (mod 4).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_random_BlumBlumShub_seed(datamunge_random_BlumBlumShub* e, uint64_t seed,
                                                                    uint64_t p, uint64_t q);
/** @brief One squaring; returns the low bit. */
DATAMUNGE_C_API uint64_t datamunge_random_BlumBlumShub_next_bit(datamunge_random_BlumBlumShub* e);
/** @brief 64 squarings, least significant bit first. */
DATAMUNGE_C_API uint64_t datamunge_random_BlumBlumShub_next(datamunge_random_BlumBlumShub* e);

/* ------------------------------------------------------------------ lagged Fibonacci (caller buffer) */

/** @brief One additive lagged-Fibonacci step, as recorded. */
typedef struct datamunge_random_LaggedFibonacciStep {
  size_t write_index; /**< Slot overwritten (the oldest word). */
  size_t short_index; /**< Slot of the short-lag operand. */
  uint64_t long_word; /**< Oldest word before the overwrite. */
  uint64_t short_word;/**< Short-lag operand. */
  uint64_t value;     /**< Their sum modulo 2^64 (the output). */
  size_t next_index;  /**< Next slot to overwrite. */
} datamunge_random_LaggedFibonacciStep;

/** @brief Fills the long_lag-word ring from a SplitMix64 seeding.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("LaggedFibonacci64: require 0 < short_lag < long_lag"). */
DATAMUNGE_C_API datamunge_status datamunge_random_lagged_fibonacci_seed(uint64_t seed, size_t short_lag,
                                                                        size_t long_lag, uint64_t* state);
/** @brief One step on the ring @p state of @p long_lag words; *index is the oldest slot.
 *  @param out Receives the step record (may be NULL).  @return The output word. */
DATAMUNGE_C_API uint64_t datamunge_random_lagged_fibonacci_step(uint64_t* state, size_t long_lag, size_t short_lag,
                                                                size_t* index,
                                                                datamunge_random_LaggedFibonacciStep* out);

/* ------------------------------------------------------------------ linear congruential */

/** @brief One affine step x -> a x + c (mod 2^64), as recorded. */
typedef struct datamunge_random_LCG64Step {
  uint64_t before, multiplier, increment, product, after; /**< Input, parameters, a*x, a*x+c. */
  int multiplication_wrapped; /**< a * x exceeded 2^64 - 1. */
  int addition_wrapped;       /**< The low product plus c exceeded 2^64 - 1. */
} datamunge_random_LCG64Step;

/** @brief The affine step of @p state. */
DATAMUNGE_C_API datamunge_random_LCG64Step datamunge_random_lcg64_step(uint64_t state, uint64_t multiplier,
                                                                       uint64_t increment);

/** @brief A 64-bit LCG (full period: multiplier = 1 mod 4, odd increment). */
typedef struct datamunge_random_LinearCongruential64 {
  uint64_t state, multiplier, increment; /**< Current word and parameters. */
} datamunge_random_LinearCongruential64;

/** @brief Seeds @p e.  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_random_LinearCongruential64_seed(datamunge_random_LinearCongruential64* e,
                                                                            uint64_t seed, uint64_t multiplier,
                                                                            uint64_t increment);
/** @brief One recorded step (the output is its `after`). */
DATAMUNGE_C_API datamunge_random_LCG64Step datamunge_random_LinearCongruential64_step(
    datamunge_random_LinearCongruential64* e);

/* ------------------------------------------------------------------ MT19937-64 */

/** @brief MT19937-64 (raw outputs match std::mt19937_64). */
typedef struct datamunge_random_MersenneTwister64 {
  uint64_t state[312]; /**< Raw words. */
  size_t index;        /**< Next position; 312 requests a twist. */
} datamunge_random_MersenneTwister64;

/** @brief Fills a 312-word state like std::mt19937_64(seed) (the next call twists). */
DATAMUNGE_C_API void datamunge_random_mt19937_64_fill(uint64_t seed, uint64_t state[312]);
/** @brief Next raw word of the state @p state at position *index (312: twist first). */
DATAMUNGE_C_API uint64_t datamunge_random_mt19937_64_next(uint64_t state[312], size_t* index);
/** @brief Seeds @p e like std::mt19937_64(seed). */
DATAMUNGE_C_API void datamunge_random_MersenneTwister64_seed(datamunge_random_MersenneTwister64* e, uint64_t seed);
/** @brief Next raw word. */
DATAMUNGE_C_API uint64_t datamunge_random_MersenneTwister64_next(datamunge_random_MersenneTwister64* e);
/** @brief Source over @p e (one raw word per draw, the std::mt19937_64 stream). */
DATAMUNGE_C_API datamunge_random_Source datamunge_random_MersenneTwister64_source(datamunge_random_MersenneTwister64* e);
/** @brief The continuation after one complete aligned block of 312 outputs (untempered). */
DATAMUNGE_C_API void datamunge_random_MersenneTwister64_from_outputs(datamunge_random_MersenneTwister64* e,
                                                                     const uint64_t outputs[312]);
/** @brief Twist stages for one word: joined, shifted, correction, result. */
DATAMUNGE_C_API void datamunge_random_mt19937_64_twist(uint64_t left, uint64_t right, uint64_t lag, uint64_t out[4]);
/** @brief Tempering stages: input then the four shifted xors. */
DATAMUNGE_C_API void datamunge_random_mt19937_64_temper(uint64_t word, uint64_t out[5]);
/** @brief Inverts the tempering. */
DATAMUNGE_C_API uint64_t datamunge_random_mt19937_64_untemper(uint64_t output);

/* ------------------------------------------------------------------ MT19937 (32-bit) */

/** @brief MT19937 (raw 32-bit outputs match std::mt19937). */
typedef struct datamunge_random_MersenneTwister32 {
  uint32_t state[624]; /**< Raw words. */
  size_t index;        /**< Next position; 624 requests a twist. */
} datamunge_random_MersenneTwister32;

/** @brief Seeds @p e like std::mt19937(seed). */
DATAMUNGE_C_API void datamunge_random_MersenneTwister32_seed(datamunge_random_MersenneTwister32* e, uint32_t seed);
/** @brief Next raw 32-bit output. */
DATAMUNGE_C_API uint32_t datamunge_random_MersenneTwister32_next(datamunge_random_MersenneTwister32* e);
/** @brief Source over @p e: each 64-bit word joins two consecutive outputs, the first in the low half. */
DATAMUNGE_C_API datamunge_random_Source datamunge_random_MersenneTwister32_source(datamunge_random_MersenneTwister32* e);

/* ------------------------------------------------------------------ PCG32 */

/** @brief One PCG32 (XSH RR) step, as recorded. */
typedef struct datamunge_random_Pcg32Step {
  uint64_t before, after;                 /**< Old and new LCG state. */
  uint32_t xorshifted, rotation, output;  /**< Permutation stages. */
} datamunge_random_Pcg32Step;

/** @brief PCG32 XSH RR; next() joins two 32-bit outputs (high first). */
typedef struct datamunge_random_Pcg32 {
  uint64_t state;     /**< LCG state. */
  uint64_t increment; /**< Odd stream increment. */
} datamunge_random_Pcg32;

/** @brief Seeds @p e with the canonical warm-up. */
DATAMUNGE_C_API void datamunge_random_Pcg32_seed(datamunge_random_Pcg32* e, uint64_t seed, uint64_t sequence);
/** @brief One recorded 32-bit step. */
DATAMUNGE_C_API datamunge_random_Pcg32Step datamunge_random_Pcg32_step(datamunge_random_Pcg32* e);
/** @brief Next raw 64-bit word. */
DATAMUNGE_C_API uint64_t datamunge_random_Pcg32_next(datamunge_random_Pcg32* e);

/* ------------------------------------------------------------------ xoroshiro / xoshiro / sfc */

/** @brief xoroshiro128+. */
typedef struct datamunge_random_Xoroshiro128Plus {
  uint64_t state[2]; /**< Not all zero. */
} datamunge_random_Xoroshiro128Plus;

/** @brief Seeds both words from SplitMix64(seed). */
DATAMUNGE_C_API void datamunge_random_Xoroshiro128Plus_seed(datamunge_random_Xoroshiro128Plus* e, uint64_t seed);
/** @brief Sets an explicit state.  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (all zero). */
DATAMUNGE_C_API datamunge_status datamunge_random_Xoroshiro128Plus_set(datamunge_random_Xoroshiro128Plus* e,
                                                                       const uint64_t state[2]);
/** @brief Next raw word. */
DATAMUNGE_C_API uint64_t datamunge_random_Xoroshiro128Plus_next(datamunge_random_Xoroshiro128Plus* e);
/** @brief Advances 2^64 (jump) or 2^96 (long_jump) steps. */
DATAMUNGE_C_API void datamunge_random_Xoroshiro128Plus_jump(datamunge_random_Xoroshiro128Plus* e, int long_jump);

/** @brief xoshiro256**. */
typedef struct datamunge_random_Xoshiro256StarStar {
  uint64_t state[4]; /**< Not all zero. */
} datamunge_random_Xoshiro256StarStar;

/** @brief Seeds the four words from SplitMix64(seed). */
DATAMUNGE_C_API void datamunge_random_Xoshiro256StarStar_seed(datamunge_random_Xoshiro256StarStar* e, uint64_t seed);
/** @brief Sets an explicit state.  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (all zero). */
DATAMUNGE_C_API datamunge_status datamunge_random_Xoshiro256StarStar_set(datamunge_random_Xoshiro256StarStar* e,
                                                                         const uint64_t state[4]);
/** @brief Next raw word. */
DATAMUNGE_C_API uint64_t datamunge_random_Xoshiro256StarStar_next(datamunge_random_Xoshiro256StarStar* e);
/** @brief Advances 2^128 (jump) or 2^192 (long_jump) steps. */
DATAMUNGE_C_API void datamunge_random_Xoshiro256StarStar_jump(datamunge_random_Xoshiro256StarStar* e, int long_jump);

/** @brief SFC64 (a, b, c, counter). */
typedef struct datamunge_random_Sfc64 {
  uint64_t state[4]; /**< a, b, c, counter. */
} datamunge_random_Sfc64;

/** @brief Seeds a, b, c from SplitMix64(seed); counter = 1. */
DATAMUNGE_C_API void datamunge_random_Sfc64_seed(datamunge_random_Sfc64* e, uint64_t seed);
/** @brief Next raw word; @p before / @p after (may be NULL) receive the state around the step. */
DATAMUNGE_C_API uint64_t datamunge_random_Sfc64_next(datamunge_random_Sfc64* e, uint64_t before[4], uint64_t after[4]);

/* ------------------------------------------------------------------ ChaCha20 */

/** @brief ChaCha20 keystream as 64-bit words (low word first) under a fixed nonce. */
typedef struct datamunge_random_ChaCha20 {
  uint32_t state[16];  /**< Constants, key, block counter, nonce. */
  uint32_t buffer[16]; /**< Last generated block. */
  size_t buffer_index; /**< Next unused 32-bit word (16: refill). */
  int exhausted;       /**< The final block counter was used. */
} datamunge_random_ChaCha20;

/** @brief Expands a 64-bit seed into a key with SplitMix64 (low half first). */
DATAMUNGE_C_API void datamunge_random_chacha20_seed_key(uint64_t seed, uint32_t key[8]);
/** @brief Keys @p e; @p nonce may be NULL (all zero). */
DATAMUNGE_C_API void datamunge_random_ChaCha20_init(datamunge_random_ChaCha20* e, const uint32_t key[8],
                                                   const uint32_t nonce[3], uint32_t initial_counter);
/** @brief Next raw word.  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR (block counter exhausted). */
DATAMUNGE_C_API datamunge_status datamunge_random_ChaCha20_next(datamunge_random_ChaCha20* e, uint64_t* out);
/** @brief Raw words still available. */
DATAMUNGE_C_API uint64_t datamunge_random_ChaCha20_remaining(const datamunge_random_ChaCha20* e);

DATAMUNGE_C_END

#endif /* DATAMUNGE_RANDOM_RANDOM_H */
