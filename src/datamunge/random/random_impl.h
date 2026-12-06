/** @file random_impl.h
 *  @brief Shared inline raw steps for native random engines and their consumers. */
#ifndef DATAMUNGE_RANDOM_IMPL_H
#define DATAMUNGE_RANDOM_IMPL_H

#include <datamunge/random/random.h>

/** @brief Maps an MT19937-64 word to a uniform double with the GNU C++ draw convention.
 *  @param word One full generator word.
 *  @return A value in [0, 1), with the rounded upper endpoint clamped.
 */
static inline double datamunge_random_uniform_full_word(uint64_t word) {
  const double value = (double)word * 0x1p-64;
  return value >= 1 ? 0x1.fffffffffffffp-1 : value;
}

/** @brief Rotate left by a nonzero distance below 64 bits. */
static inline uint64_t datamunge_random_rotl64_inline(uint64_t value, unsigned int shift) {
  return (value << shift) | (value >> (64 - shift));
}

/** @brief Return a xoshiro256** word and advance the four-word stream. */
static inline uint64_t datamunge_random_xoshiro_next_inline(datamunge_random_Xoshiro256StarStar* engine) {
  uint64_t* s = engine->state;
  const uint64_t result = datamunge_random_rotl64_inline(s[1] * 5, 7) * 9;
  const uint64_t t = s[1] << 17;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = datamunge_random_rotl64_inline(s[3], 45);
  return result;
}

/** @brief Combine two adjacent state words for one MT19937 twist step. */
static inline uint32_t datamunge_random_mt32_mix(uint32_t current, uint32_t next) {
  const uint32_t joined = (current & UINT32_C(0x80000000)) | (next & UINT32_C(0x7fffffff));
  return (joined >> 1) ^ ((UINT32_C(0) - (joined & 1u)) & UINT32_C(0x9908b0df));
}

/** @brief Perform the in-place MT19937 twist, wrapping the source indices at the state boundary. */
static inline void datamunge_random_mt32_twist(datamunge_random_MersenneTwister32* engine) {
  uint32_t* state = engine->state;
  for (size_t i = 0; i < 227; ++i)
    state[i] = state[i + 397] ^ datamunge_random_mt32_mix(state[i], state[i + 1]);
  for (size_t i = 227; i < 623; ++i)
    state[i] = state[i - 227] ^ datamunge_random_mt32_mix(state[i], state[i + 1]);
  state[623] = state[396] ^ datamunge_random_mt32_mix(state[623], state[0]);
  engine->index = 0;
}

/** @brief Advance and temper the next raw MT19937 word. */
static inline uint32_t datamunge_random_mt32_next_inline(datamunge_random_MersenneTwister32* engine) {
  if (engine->index >= 624) datamunge_random_mt32_twist(engine);
  uint32_t y = engine->state[engine->index++];
  y ^= y >> 11;
  y ^= (y << 7) & UINT32_C(0x9d2c5680);
  y ^= (y << 15) & UINT32_C(0xefc60000);
  return y ^ (y >> 18);
}

/** @brief Combines adjacent words for an MT19937-64 twist. */
static inline uint64_t datamunge_random_mt64_mix(uint64_t current, uint64_t next) {
  const uint64_t joined = (current & UINT64_C(0xffffffff80000000)) | (next & UINT64_C(0x7fffffff));
  return (joined >> 1) ^ ((UINT64_C(0) - (joined & 1u)) & UINT64_C(0xb5026f5aa96619e9));
}

/** @brief Twists an MT19937-64 state in place, reusing twisted words after wraparound. */
static inline void datamunge_random_mt64_twist_inline(uint64_t state[312]) {
  for (size_t i = 0; i < 156; ++i)
    state[i] = state[i + 156] ^ datamunge_random_mt64_mix(state[i], state[i + 1]);
  for (size_t i = 156; i < 311; ++i)
    state[i] = state[i - 156] ^ datamunge_random_mt64_mix(state[i], state[i + 1]);
  state[311] = state[155] ^ datamunge_random_mt64_mix(state[311], state[0]);
}

/** @brief Advances and tempers one raw MT19937-64 word. */
static inline uint64_t datamunge_random_mt64_next_inline(uint64_t state[312], size_t* index) {
  if (*index == 312) {
    datamunge_random_mt64_twist_inline(state);
    *index = 0;
  }
  uint64_t y = state[(*index)++];
  y ^= (y >> 29) & UINT64_C(0x5555555555555555);
  y ^= (y << 17) & UINT64_C(0x71d67fffeda60000);
  y ^= (y << 37) & UINT64_C(0xfff7eee000000000);
  return y ^ (y >> 43);
}

#endif
