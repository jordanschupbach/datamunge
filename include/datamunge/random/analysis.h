/** @file analysis.h
 *  @brief Traces, orbits and jump decompositions of the raw engines in random.h, and the
 *         reference sampling run used by the random-number reports.
 *
 *  Variable-length results are library-allocated (release with datamunge_free); fixed-length
 *  results go to caller buffers. C++: datamunge/random/{blum_blum_shub,chacha20,sfc64,
 *  lagged_fibonacci,linear_congruential,sampling}_analysis.hpp.
 */
#ifndef DATAMUNGE_RANDOM_ANALYSIS_H
#define DATAMUNGE_RANDOM_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ Blum Blum Shub */

/** @brief One squaring of a Blum Blum Shub engine. */
typedef struct datamunge_random_BlumBlumShubStep {
  uint64_t before; /**< State before the square. */
  uint64_t after;  /**< State after the square modulo N. */
  uint64_t bit;    /**< Low bit of after. */
} datamunge_random_BlumBlumShubStep;

/** @brief Advances @p e @p count bits, recording each step in @p out. */
DATAMUNGE_C_API void datamunge_random_blum_blum_shub_trace(datamunge_random_BlumBlumShub* e, size_t count,
                                                           datamunge_random_BlumBlumShubStep* out);

/** @brief Iterates a copy of @p e until a state repeats or @p max_steps squarings were made.
 *  @param states Receives the initial and every later state (closing repeat included); free it.
 *  @param closed Receives 1 when a state repeated; then @p transient is the first occurrence's
 *         index and @p period the distance to the repeat. */
DATAMUNGE_C_API datamunge_status datamunge_random_blum_blum_shub_orbit(const datamunge_random_BlumBlumShub* e,
                                                                      size_t max_steps, uint64_t** states,
                                                                      size_t* count, int* closed, size_t* transient,
                                                                      size_t* period);

/* ------------------------------------------------------------------ ChaCha20 */

/** @brief One ChaCha20 raw draw and where it came from. */
typedef struct datamunge_random_ChaCha20Draw {
  uint32_t counter;          /**< Block counter that supplied the draw. */
  size_t word_index;         /**< uint64 index within the block (0..7). */
  uint64_t remaining_before; /**< Draws available before this one (including it). */
  uint64_t value;            /**< The draw. */
} datamunge_random_ChaCha20Draw;

/** @brief Draws @p count words, recording each in @p out (NULL: only validate).
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR ("chacha20_trace: requested raw draws exceed
 *          capacity") before drawing anything. */
DATAMUNGE_C_API datamunge_status datamunge_random_chacha20_trace(datamunge_random_ChaCha20* e, size_t count,
                                                                datamunge_random_ChaCha20Draw* out);

/* ------------------------------------------------------------------ SFC64 */

/** @brief One SFC64 transition (state before and after, and the output). */
typedef struct datamunge_random_Sfc64Step {
  uint64_t before[4]; /**< a, b, c, counter before. */
  uint64_t value;     /**< Output word. */
  uint64_t after[4];  /**< a, b, c, counter after. */
} datamunge_random_Sfc64Step;

/** @brief Summary of an SFC64 sample from a seed. */
typedef struct datamunge_random_Sfc64Summary {
  size_t ones[64];       /**< One-bit counts, low bit first. */
  size_t low_bytes[256]; /**< Least-significant-byte counts. */
  uint64_t initial[4];   /**< Seeded state. */
  uint64_t final[4];     /**< State after the sample. */
} datamunge_random_Sfc64Summary;

/** @brief Draws @p count words from Sfc64(seed) into @p outputs, and when @p capture is set
 *  records each transition in @p steps. With @p summary NULL it only validates.
 *  @param max_draws Limit on count (0: none).  @param max_trace_entries Limit on recorded steps
 *         (0: none).
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR ("SFC64: complete sample/capture policy"). */
DATAMUNGE_C_API datamunge_status datamunge_random_sfc64_sample(uint64_t seed, size_t count, size_t max_draws,
                                                              size_t max_trace_entries, int capture, uint64_t* outputs,
                                                              datamunge_random_Sfc64Step* steps,
                                                              datamunge_random_Sfc64Summary* summary);

/* ------------------------------------------------------------------ lagged Fibonacci */

/** @brief Records @p count lagged-Fibonacci steps of the ring (@p long_lag words) in @p steps.
 *  @param max_entries Limit on 2 * long_lag + count (0: none).
 *  @param captured Receives 2 * long_lag + count.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR ("LFG capture count overflow", "LFG capture
 *          quota"); nothing is advanced on error. */
DATAMUNGE_C_API datamunge_status datamunge_random_lagged_fibonacci_trace(
    uint64_t* state, size_t long_lag, size_t short_lag, size_t* index, size_t count, size_t max_entries,
    datamunge_random_LaggedFibonacciStep* steps, size_t* captured);

/** @brief Distinct oldest-first parity masks of a copy of the ring until one repeats.
 *  @param max_states Limit on recorded masks (0: none).
 *  @param masks Receives the masks (free it).  @param complete Receives 1 when a mask repeated;
 *         then @p repeat_offset is its first index and @p period the cycle length.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("LFG parity masks require k<=63"). */
DATAMUNGE_C_API datamunge_status datamunge_random_lagged_fibonacci_parity_orbit(
    const uint64_t* state, size_t long_lag, size_t short_lag, size_t index, size_t max_states, uint64_t** masks,
    size_t* count, int* complete, size_t* repeat_offset, size_t* period);

/* ------------------------------------------------------------------ linear congruential */

/** @brief One binary-powering stage of datamunge_random_lcg64_jump. */
typedef struct datamunge_random_LCG64JumpStage {
  uint64_t remaining;              /**< Remaining jump count before this stage. */
  int applied;                     /**< Whether its low bit composed the current power. */
  uint64_t power_multiplier;       /**< Power multiplier before squaring. */
  uint64_t power_increment;        /**< Power offset before squaring. */
  uint64_t accumulated_multiplier; /**< Accumulated multiplier after this stage. */
  uint64_t accumulated_increment;  /**< Accumulated offset after this stage. */
  uint64_t squared_multiplier;     /**< Next power multiplier. */
  uint64_t squared_increment;      /**< Next power offset. */
} datamunge_random_LCG64JumpStage;

/** @brief Records @p count LCG steps in @p steps (count + 1 entries against @p max_entries;
 *  0: none).  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR ("LCG complete trace count/quota"). */
DATAMUNGE_C_API datamunge_status datamunge_random_lcg64_trace(datamunge_random_LinearCongruential64* e, size_t count,
                                                             size_t max_entries, datamunge_random_LCG64Step* steps);

/** @brief Jumps state @p count steps ahead by binary powering of the affine map.
 *  @param stages Receives at most 64 stage records.  @param nstages Receives their number.
 *  @return The state after the jump. */
DATAMUNGE_C_API uint64_t datamunge_random_lcg64_jump(uint64_t state, uint64_t multiplier, uint64_t increment,
                                                     uint64_t count, datamunge_random_LCG64JumpStage stages[64],
                                                     size_t* nstages);

/** @brief Orbit of the low @p bits bits (1..20) of an LCG until a residue repeats.
 *  @param states Caller buffer of max_steps + 1 residues (max_steps <= 1048576).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("LCG reduced width/step budget"). */
DATAMUNGE_C_API datamunge_status datamunge_random_lcg64_low_bits_orbit(uint64_t seed, uint64_t multiplier,
                                                                      uint64_t increment, unsigned bits,
                                                                      size_t max_steps, uint64_t* states,
                                                                      size_t* count, int* complete,
                                                                      size_t* repeat_offset, size_t* period);

/* ------------------------------------------------------------------ sampling report */

/** @brief Parameters of the reference sampling run. */
typedef struct datamunge_random_SamplingParameters {
  uint64_t integer_lower, integer_upper; /**< Inclusive integer range. */
  double probability;                    /**< Bernoulli probability. */
  double normal_mean, normal_deviation;  /**< Normal location and scale. */
  double exponential_rate;               /**< Exponential rate. */
  double uniform_lower, uniform_upper;   /**< Final uniform draw's range. */
} datamunge_random_SamplingParameters;

/** @brief One sampled tuple and the raw-draw counts around it. */
typedef struct datamunge_random_SamplingTuple {
  uint64_t integer;      /**< Bounded integer sample. */
  int bernoulli;         /**< Bernoulli outcome. */
  double normal;         /**< Normal sample. */
  double exponential;    /**< Exponential sample. */
  size_t raw_offsets[5]; /**< Raw counts before the tuple and after each sample. */
} datamunge_random_SamplingTuple;

/** @brief Totals of the reference sampling run. */
typedef struct datamunge_random_SamplingSummary {
  size_t raw_draws;                                     /**< SplitMix64 calls, final uniform included. */
  size_t successes;                                     /**< Bernoulli successes. */
  uint64_t minimum, maximum;                            /**< Integer range observed (0 when empty). */
  double bernoulli_mean, normal_mean, exponential_mean; /**< Empirical means (0 when empty). */
  double final_uniform;                                 /**< Uniform draw after the tuples. */
  size_t uniform_raw_begin;                             /**< Raw count before that draw. */
} datamunge_random_SamplingSummary;

/** @brief Samples @p count (integer, Bernoulli, normal, exponential) tuples from SplitMix64(seed)
 *  into @p samples, then one uniform.
 *  @param max_samples, max_raw_draws, max_trace_entries Limits (0: none).
 *  @param raw_words When not NULL, receives every raw word (free it) and @p nraw their count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("sampling: invalid distribution
 *          parameter"), DATAMUNGE_LENGTH_ERROR ("sampling: tuple policy", "sampling:
 *          raw/history policy") or DATAMUNGE_OVERFLOW ("sampling: nonfinite empirical sum"). */
DATAMUNGE_C_API datamunge_status datamunge_random_sample_distributions(
    uint64_t seed, size_t count, const datamunge_random_SamplingParameters* parameters, size_t max_samples,
    size_t max_raw_draws, size_t max_trace_entries, datamunge_random_SamplingTuple* samples, uint64_t** raw_words,
    size_t* nraw, datamunge_random_SamplingSummary* summary);

DATAMUNGE_C_END

#endif /* DATAMUNGE_RANDOM_ANALYSIS_H */
