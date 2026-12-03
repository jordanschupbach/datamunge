/** @file random.c
 *  @brief Engines and samplers of random.h (literal ports of random.cpp and the step helpers in
 *         linear_congruential_analysis.cpp, mt19937_64_analysis.cpp and chacha20_analysis.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

#include "../base/platform/int128.h"

static uint64_t rotl64(uint64_t value, int shift) { return (value << shift) | (value >> (64 - shift)); }

static uint64_t splitmix64_step(uint64_t* state) {
  uint64_t value = (*state += 0x9E3779B97F4A7C15ULL);
  value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31U);
}

/* ------------------------------------------------------------------ samplers */

datamunge_random_Source datamunge_random_source(datamunge_random_NextU64 next, void* engine) {
  datamunge_random_Source s;
  s.next = next;
  s.engine = engine;
  s.has_spare = 0;
  s.spare = 0.0;
  return s;
}

datamunge_status datamunge_random_next_u64(datamunge_random_Source* source, uint64_t* out) {
  return source->next(source->engine, out);
}

datamunge_status datamunge_random_uniform01(datamunge_random_Source* source, double* out) {
  uint64_t word = 0;
  DATAMUNGE_TRY(source->next(source->engine, &word));
  *out = (double)(word >> 11U) * (1.0 / 9007199254740992.0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_uniform(datamunge_random_Source* source, double lower, double upper, double* out) {
  if (!(isfinite(lower) && isfinite(upper) && upper > lower))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "uniform: bounds must be finite and upper must be greater than lower");
  double u = 0.0;
  DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
  const double span = upper - lower;
  double value = isfinite(span) ? lower + span * u
                                : (double)((1 - (long double)u) * lower + (long double)u * upper);
  if (value >= upper) value = nextafter(upper, lower);
  *out = lower < value ? value : lower; /* std::max(lower, value) */
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_uniform_u64(datamunge_random_Source* source, uint64_t lower, uint64_t upper,
                                              uint64_t* out) {
  if (upper < lower)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "uniform_u64: upper must not be less than lower");
  const uint64_t range = upper - lower + 1U;
  uint64_t word = 0;
  DATAMUNGE_TRY(source->next(source->engine, &word));
  if (range == 0U) {
    *out = word;
    return DATAMUNGE_OK;
  }
  uint64_t low = 0;
  uint64_t high = datamunge_mul64(word, range, &low);
  if (low < range) {
    const uint64_t threshold = (0 - range) % range;
    while (low < threshold) {
      DATAMUNGE_TRY(source->next(source->engine, &word));
      high = datamunge_mul64(word, range, &low);
    }
  }
  *out = lower + high;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_bernoulli(datamunge_random_Source* source, double probability, int* out) {
  if (!(probability >= 0.0 && probability <= 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bernoulli: probability must be in [0, 1]");
  double u = 0.0;
  DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
  *out = u < probability;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_exponential(datamunge_random_Source* source, double rate, double* out) {
  if (!(isfinite(rate) && rate > 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "exponential: rate must be finite and greater than zero");
  double u = 0.0;
  DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
  const double value = -log1p(-u) / rate;
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "exponential: result outside finite double range");
  *out = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_normal(datamunge_random_Source* source, double* out) {
  if (source->has_spare) {
    source->has_spare = 0;
    *out = source->spare;
    return DATAMUNGE_OK;
  }
  double u1 = 0.0, u2 = 0.0;
  while (u1 <= 0.0) DATAMUNGE_TRY(datamunge_random_uniform01(source, &u1));
  DATAMUNGE_TRY(datamunge_random_uniform01(source, &u2));
  const double radius = sqrt(-2.0 * log(u1));
  const double theta = 6.28318530717958647692 * u2;
  source->spare = radius * sin(theta);
  source->has_spare = 1;
  *out = radius * cos(theta);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_normal_scaled(datamunge_random_Source* source, double mean,
                                                double standard_deviation, double* out) {
  if (!(isfinite(mean) && isfinite(standard_deviation) && standard_deviation > 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "normal: mean must be finite and standard_deviation must be finite and greater than zero");
  double z = 0.0;
  DATAMUNGE_TRY(datamunge_random_normal(source, &z));
  const double value = mean + standard_deviation * z;
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "normal: result outside finite double range");
  *out = value;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ SplitMix64 */

void datamunge_random_SplitMix64_seed(datamunge_random_SplitMix64* e, uint64_t seed) { e->state = seed; }

uint64_t datamunge_random_SplitMix64_next(datamunge_random_SplitMix64* e) { return splitmix64_step(&e->state); }

static datamunge_status splitmix64_source_next(void* engine, uint64_t* out) {
  *out = splitmix64_step(&((datamunge_random_SplitMix64*)engine)->state);
  return DATAMUNGE_OK;
}

datamunge_random_Source datamunge_random_SplitMix64_source(datamunge_random_SplitMix64* e) {
  return datamunge_random_source(splitmix64_source_next, e);
}

/* ------------------------------------------------------------------ Acorn64 */

datamunge_status datamunge_random_acorn64_seed(uint64_t seed, size_t order, uint64_t* state) {
  if (order == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Acorn64: order must be positive");
  uint64_t seeder = seed;
  for (size_t i = 0; i <= order; ++i) state[i] = splitmix64_step(&seeder);
  state[0] |= 1ULL;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_acorn64_check(const uint64_t* state, size_t size) {
  if (size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Acorn64: state must contain an increment and an output word");
  if ((state[0] & 1ULL) == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Acorn64: the first state word must be odd");
  return DATAMUNGE_OK;
}

uint64_t datamunge_random_acorn64_next(uint64_t* state, size_t size) {
  for (size_t i = 1; i < size; ++i) state[i] += state[i - 1];
  return state[size - 1];
}

static uint64_t inverse_mod_2_64(uint64_t a) {
  uint64_t x = a; /* correct to 3 bits for odd a */
  for (int i = 0; i < 5; ++i) x *= 2U - a * x;
  return x;
}

/* Odd part (low 64 bits) of the 65-bit value high * 2^64 + low; *twos += the stripped twos. */
static uint64_t odd_part(uint64_t high, uint64_t low, int* twos) {
  while ((low & 1U) == 0U) {
    low = (low >> 1U) | (high << 63U);
    high >>= 1U;
    ++*twos;
  }
  return low;
}

datamunge_status datamunge_random_acorn64_discard(uint64_t* state, size_t size, uint64_t steps) {
  if (steps == 0) return DATAMUNGE_OK;
  const size_t k = size - 1;
  uint64_t* c = (uint64_t*)datamunge_alloc(2 * size * sizeof *c);
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "Acorn64: out of memory");
  uint64_t* next = c + size;
  uint64_t odd_num = 1U, odd_den = 1U;
  int twos = 0;
  c[0] = 1U;
  for (size_t r = 1; r <= k; ++r) {
    int num_twos = 0, den_twos = 0;
    const uint64_t low = steps + (uint64_t)(r - 1U);
    odd_num *= odd_part(low < steps ? 1U : 0U, low, &num_twos);
    odd_den *= odd_part(0U, (uint64_t)r, &den_twos);
    twos += num_twos - den_twos; /* never negative: the ratio is an integer */
    c[r] = twos >= 64 ? 0U : (odd_num * inverse_mod_2_64(odd_den)) << twos;
  }
  for (size_t j = 0; j <= k; ++j) {
    next[j] = 0U;
    for (size_t m = 0; m <= j; ++m) next[j] += c[j - m] * state[m];
  }
  memcpy(state, next, size * sizeof *state);
  datamunge_free(c);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ Blum Blum Shub */

static uint64_t gcd64(uint64_t a, uint64_t b) {
  while (b) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

datamunge_status datamunge_random_BlumBlumShub_seed(datamunge_random_BlumBlumShub* e, uint64_t seed, uint64_t p,
                                                    uint64_t q) {
  if (p < 3 || q < 3 || p == q || p % 4 != 3 || q % 4 != 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BlumBlumShub: p and q must be distinct and congruent to 3 mod 4");
  uint64_t modulus = 0;
  if (datamunge_mul64(p, q, &modulus) != 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BlumBlumShub: p*q does not fit in uint64_t");
  if (gcd64(seed, modulus) != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BlumBlumShub: seed must be coprime to p*q");
  e->modulus = modulus;
  e->state = datamunge_mulmod64(seed % modulus, seed % modulus, modulus);
  return DATAMUNGE_OK;
}

uint64_t datamunge_random_BlumBlumShub_next_bit(datamunge_random_BlumBlumShub* e) {
  e->state = datamunge_mulmod64(e->state, e->state, e->modulus);
  return e->state & 1ULL;
}

uint64_t datamunge_random_BlumBlumShub_next(datamunge_random_BlumBlumShub* e) {
  uint64_t word = 0;
  for (unsigned bit = 0; bit < 64; ++bit) word |= datamunge_random_BlumBlumShub_next_bit(e) << bit;
  return word;
}

/* ------------------------------------------------------------------ lagged Fibonacci */

datamunge_status datamunge_random_lagged_fibonacci_seed(uint64_t seed, size_t short_lag, size_t long_lag,
                                                        uint64_t* state) {
  if (short_lag == 0 || short_lag >= long_lag)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaggedFibonacci64: require 0 < short_lag < long_lag");
  uint64_t seeder = seed;
  for (size_t i = 0; i < long_lag; ++i) state[i] = splitmix64_step(&seeder);
  return DATAMUNGE_OK;
}

uint64_t datamunge_random_lagged_fibonacci_step(uint64_t* state, size_t long_lag, size_t short_lag, size_t* index,
                                                datamunge_random_LaggedFibonacciStep* out) {
  const size_t k = long_lag, i = *index;
  const size_t short_index = i >= short_lag ? i - short_lag : k - (short_lag - i);
  const size_t next = i + 1 == k ? 0 : i + 1;
  datamunge_random_LaggedFibonacciStep step;
  step.write_index = i;
  step.short_index = short_index;
  step.long_word = state[i];
  step.short_word = state[short_index];
  step.value = state[i] + state[short_index];
  step.next_index = next;
  state[i] = step.value;
  *index = next;
  if (out) *out = step;
  return step.value;
}

/* ------------------------------------------------------------------ linear congruential */

datamunge_random_LCG64Step datamunge_random_lcg64_step(uint64_t state, uint64_t multiplier, uint64_t increment) {
  datamunge_random_LCG64Step out;
  out.before = state;
  out.multiplier = multiplier;
  out.increment = increment;
  out.multiplication_wrapped = multiplier && state > UINT64_MAX / multiplier;
  out.product = multiplier * state;
  out.addition_wrapped = out.product > UINT64_MAX - increment;
  out.after = out.product + increment;
  return out;
}

datamunge_status datamunge_random_LinearCongruential64_seed(datamunge_random_LinearCongruential64* e, uint64_t seed,
                                                            uint64_t multiplier, uint64_t increment) {
  if ((multiplier & 3ULL) != 1ULL || (increment & 1ULL) == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LinearCongruential64: require multiplier = 1 mod 4 and an odd increment");
  e->state = seed;
  e->multiplier = multiplier;
  e->increment = increment;
  return DATAMUNGE_OK;
}

datamunge_random_LCG64Step datamunge_random_LinearCongruential64_step(datamunge_random_LinearCongruential64* e) {
  const datamunge_random_LCG64Step step = datamunge_random_lcg64_step(e->state, e->multiplier, e->increment);
  e->state = step.after;
  return step;
}

/* ------------------------------------------------------------------ MT19937-64 */

void datamunge_random_mt19937_64_twist(uint64_t left, uint64_t right, uint64_t lag, uint64_t out[4]) {
  const uint64_t joined = (left & 0xffffffff80000000ULL) | (right & 0x7fffffffULL);
  const uint64_t shifted = joined >> 1U;
  const uint64_t correction = (joined & 1U) ? 0xb5026f5aa96619e9ULL : 0;
  out[0] = joined;
  out[1] = shifted;
  out[2] = correction;
  out[3] = lag ^ shifted ^ correction;
}

void datamunge_random_mt19937_64_temper(uint64_t word, uint64_t out[5]) {
  out[0] = word;
  out[1] = out[0] ^ ((out[0] >> 29U) & 0x5555555555555555ULL);
  out[2] = out[1] ^ ((out[1] << 17U) & 0x71d67fffeda60000ULL);
  out[3] = out[2] ^ ((out[2] << 37U) & 0xfff7eee000000000ULL);
  out[4] = out[3] ^ (out[3] >> 43U);
}

static uint64_t undo_right(uint64_t output, unsigned shift, uint64_t mask) {
  uint64_t word = output;
  for (unsigned offset = shift; offset < 64; offset += shift) word = output ^ ((word >> shift) & mask);
  return word;
}

static uint64_t undo_left(uint64_t output, unsigned shift, uint64_t mask) {
  uint64_t word = output;
  for (unsigned offset = shift; offset < 64; offset += shift) word = output ^ ((word << shift) & mask);
  return word;
}

uint64_t datamunge_random_mt19937_64_untemper(uint64_t output) {
  uint64_t word = undo_right(output, 43, ~(uint64_t)0);
  word = undo_left(word, 37, 0xfff7eee000000000ULL);
  word = undo_left(word, 17, 0x71d67fffeda60000ULL);
  return undo_right(word, 29, 0x5555555555555555ULL);
}

void datamunge_random_mt19937_64_fill(uint64_t seed, uint64_t state[312]) {
  state[0] = seed;
  for (size_t i = 1; i < 312; ++i) state[i] = 6364136223846793005ULL * (state[i - 1] ^ (state[i - 1] >> 62U)) + i;
}

uint64_t datamunge_random_mt19937_64_next(uint64_t state[312], size_t* index) {
  if (*index == 312) {
    uint64_t steps[4];
    for (size_t i = 0; i < 312; ++i) {
      datamunge_random_mt19937_64_twist(state[i], state[(i + 1) % 312], state[(i + 156) % 312], steps);
      state[i] = steps[3];
    }
    *index = 0;
  }
  uint64_t tempered[5];
  datamunge_random_mt19937_64_temper(state[(*index)++], tempered);
  return tempered[4];
}

void datamunge_random_MersenneTwister64_seed(datamunge_random_MersenneTwister64* e, uint64_t seed) {
  datamunge_random_mt19937_64_fill(seed, e->state);
  e->index = 312;
}

uint64_t datamunge_random_MersenneTwister64_next(datamunge_random_MersenneTwister64* e) {
  return datamunge_random_mt19937_64_next(e->state, &e->index);
}

void datamunge_random_MersenneTwister64_from_outputs(datamunge_random_MersenneTwister64* e,
                                                     const uint64_t outputs[312]) {
  for (size_t i = 0; i < 312; ++i) e->state[i] = datamunge_random_mt19937_64_untemper(outputs[i]);
  e->index = 312;
}

/* ------------------------------------------------------------------ PCG32 */

datamunge_random_Pcg32Step datamunge_random_Pcg32_step(datamunge_random_Pcg32* e) {
  datamunge_random_Pcg32Step s;
  s.before = e->state;
  e->state = s.before * 6364136223846793005ULL + e->increment;
  s.after = e->state;
  s.xorshifted = (uint32_t)(((s.before >> 18U) ^ s.before) >> 27U);
  s.rotation = (uint32_t)(s.before >> 59U);
  s.output = (uint32_t)((s.xorshifted >> s.rotation) | (s.xorshifted << ((0U - s.rotation) & 31U)));
  return s;
}

void datamunge_random_Pcg32_seed(datamunge_random_Pcg32* e, uint64_t seed, uint64_t sequence) {
  e->state = 0;
  e->increment = (sequence << 1U) | 1U;
  (void)datamunge_random_Pcg32_step(e);
  e->state += seed;
  (void)datamunge_random_Pcg32_step(e);
}

uint64_t datamunge_random_Pcg32_next(datamunge_random_Pcg32* e) {
  const uint64_t high = datamunge_random_Pcg32_step(e).output;
  const uint64_t low = datamunge_random_Pcg32_step(e).output;
  return (high << 32U) | low;
}

/* ------------------------------------------------------------------ xoroshiro128+ */

void datamunge_random_Xoroshiro128Plus_seed(datamunge_random_Xoroshiro128Plus* e, uint64_t seed) {
  e->state[0] = splitmix64_step(&seed);
  e->state[1] = splitmix64_step(&seed);
}

datamunge_status datamunge_random_Xoroshiro128Plus_set(datamunge_random_Xoroshiro128Plus* e, const uint64_t state[2]) {
  if ((state[0] | state[1]) == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Xoroshiro128Plus: all-zero state");
  e->state[0] = state[0];
  e->state[1] = state[1];
  return DATAMUNGE_OK;
}

uint64_t datamunge_random_Xoroshiro128Plus_next(datamunge_random_Xoroshiro128Plus* e) {
  const uint64_t s0 = e->state[0];
  uint64_t s1 = e->state[1];
  const uint64_t result = s0 + s1;
  s1 ^= s0;
  e->state[0] = rotl64(s0, 24) ^ s1 ^ (s1 << 16U);
  e->state[1] = rotl64(s1, 37);
  return result;
}

void datamunge_random_Xoroshiro128Plus_jump(datamunge_random_Xoroshiro128Plus* e, int long_jump) {
  static const uint64_t short_poly[2] = {0xdf900294d8f554a5ULL, 0x170865df4b3201fcULL};
  static const uint64_t long_poly[2] = {0xd2a98b26625eee7bULL, 0xdddf9b1090aa7ac1ULL};
  const uint64_t* polynomial = long_jump ? long_poly : short_poly;
  uint64_t a = 0, b = 0;
  for (int w = 0; w < 2; ++w)
    for (int bit = 0; bit < 64; ++bit) {
      if ((polynomial[w] >> bit) & 1U) {
        a ^= e->state[0];
        b ^= e->state[1];
      }
      (void)datamunge_random_Xoroshiro128Plus_next(e);
    }
  e->state[0] = a;
  e->state[1] = b;
}

/* ------------------------------------------------------------------ xoshiro256** */

void datamunge_random_Xoshiro256StarStar_seed(datamunge_random_Xoshiro256StarStar* e, uint64_t seed) {
  for (int i = 0; i < 4; ++i) e->state[i] = splitmix64_step(&seed);
}

datamunge_status datamunge_random_Xoshiro256StarStar_set(datamunge_random_Xoshiro256StarStar* e,
                                                         const uint64_t state[4]) {
  if ((state[0] | state[1] | state[2] | state[3]) == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Xoshiro256StarStar: all-zero state");
  memcpy(e->state, state, sizeof e->state);
  return DATAMUNGE_OK;
}

uint64_t datamunge_random_Xoshiro256StarStar_next(datamunge_random_Xoshiro256StarStar* e) {
  uint64_t* s = e->state;
  const uint64_t result = rotl64(s[1] * 5ULL, 7) * 9ULL;
  const uint64_t t = s[1] << 17U;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = rotl64(s[3], 45);
  return result;
}

void datamunge_random_Xoshiro256StarStar_jump(datamunge_random_Xoshiro256StarStar* e, int long_jump) {
  static const uint64_t short_poly[4] = {0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL, 0xa9582618e03fc9aaULL,
                                         0x39abdc4529b1661cULL};
  static const uint64_t long_poly[4] = {0x76e15d3efefdcbbfULL, 0xc5004e441c522fb3ULL, 0x77710069854ee241ULL,
                                        0x39109bb02acbe635ULL};
  const uint64_t* polynomial = long_jump ? long_poly : short_poly;
  uint64_t target[4] = {0, 0, 0, 0};
  for (int w = 0; w < 4; ++w)
    for (int bit = 0; bit < 64; ++bit) {
      if ((polynomial[w] >> bit) & 1U)
        for (int i = 0; i < 4; ++i) target[i] ^= e->state[i];
      (void)datamunge_random_Xoshiro256StarStar_next(e);
    }
  memcpy(e->state, target, sizeof target);
}

/* ------------------------------------------------------------------ SFC64 */

void datamunge_random_Sfc64_seed(datamunge_random_Sfc64* e, uint64_t seed) {
  e->state[0] = splitmix64_step(&seed);
  e->state[1] = splitmix64_step(&seed);
  e->state[2] = splitmix64_step(&seed);
  e->state[3] = 1;
}

uint64_t datamunge_random_Sfc64_next(datamunge_random_Sfc64* e, uint64_t before[4], uint64_t after[4]) {
  uint64_t* s = e->state;
  if (before) memcpy(before, s, 4 * sizeof *s);
  const uint64_t result = s[0] + s[1] + s[3]++;
  s[0] = s[1] ^ (s[1] >> 11U);
  s[1] = s[2] + (s[2] << 3U);
  s[2] = rotl64(s[2], 24) + result;
  if (after) memcpy(after, s, 4 * sizeof *s);
  return result;
}

/* ------------------------------------------------------------------ ChaCha20 */

static uint32_t rotl32(uint32_t value, int shift) { return (value << shift) | (value >> (32 - shift)); }

static void chacha_quarter(uint32_t* x, int a, int b, int c, int d) {
  x[a] += x[b];
  x[d] = rotl32(x[d] ^ x[a], 16);
  x[c] += x[d];
  x[b] = rotl32(x[b] ^ x[c], 12);
  x[a] += x[b];
  x[d] = rotl32(x[d] ^ x[a], 8);
  x[c] += x[d];
  x[b] = rotl32(x[b] ^ x[c], 7);
}

static void chacha_permute(uint32_t x[16]) {
  for (int round = 0; round < 20; round += 2) {
    chacha_quarter(x, 0, 4, 8, 12);
    chacha_quarter(x, 1, 5, 9, 13);
    chacha_quarter(x, 2, 6, 10, 14);
    chacha_quarter(x, 3, 7, 11, 15);
    chacha_quarter(x, 0, 5, 10, 15);
    chacha_quarter(x, 1, 6, 11, 12);
    chacha_quarter(x, 2, 7, 8, 13);
    chacha_quarter(x, 3, 4, 9, 14);
  }
}

void datamunge_random_chacha20_seed_key(uint64_t seed, uint32_t key[8]) {
  for (int i = 0; i < 8; i += 2) {
    const uint64_t word = splitmix64_step(&seed);
    key[i] = (uint32_t)word;
    key[i + 1] = (uint32_t)(word >> 32);
  }
}

void datamunge_random_ChaCha20_init(datamunge_random_ChaCha20* e, const uint32_t key[8], const uint32_t nonce[3],
                                    uint32_t initial_counter) {
  static const uint32_t constants[4] = {0x61707865U, 0x3320646eU, 0x79622d32U, 0x6b206574U};
  memcpy(e->state, constants, sizeof constants);
  memcpy(e->state + 4, key, 8 * sizeof *key);
  e->state[12] = initial_counter;
  for (int i = 0; i < 3; ++i) e->state[13 + i] = nonce ? nonce[i] : 0U;
  memset(e->buffer, 0, sizeof e->buffer);
  e->buffer_index = 16;
  e->exhausted = 0;
}

datamunge_status datamunge_random_ChaCha20_next(datamunge_random_ChaCha20* e, uint64_t* out) {
  if (e->buffer_index == 16) {
    if (e->exhausted) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ChaCha20: fixed-nonce block counter exhausted");
    uint32_t work[16];
    memcpy(work, e->state, sizeof work);
    chacha_permute(work);
    for (int i = 0; i < 16; ++i) e->buffer[i] = work[i] + e->state[i];
    if (e->state[12] == UINT32_MAX)
      e->exhausted = 1;
    else
      ++e->state[12];
    e->buffer_index = 0;
  }
  const uint64_t low = e->buffer[e->buffer_index++];
  const uint64_t high = e->buffer[e->buffer_index++];
  *out = low | (high << 32U);
  return DATAMUNGE_OK;
}

uint64_t datamunge_random_ChaCha20_remaining(const datamunge_random_ChaCha20* e) {
  const uint64_t ungenerated = e->exhausted ? 0 : ((uint64_t)1 << 32) - e->state[12];
  return ungenerated * 8 + (16 - e->buffer_index) / 2;
}

/* ------------------------------------------------------------------ MT19937 (32-bit) */

/* Matsumoto and Nishimura (1998) with the standard initialisation (same stream as std::mt19937). */
void datamunge_random_MersenneTwister32_seed(datamunge_random_MersenneTwister32* e, uint32_t seed) {
  e->state[0] = seed;
  for (uint32_t i = 1; i < 624; ++i) e->state[i] = 1812433253u * (e->state[i - 1] ^ (e->state[i - 1] >> 30)) + i;
  e->index = 624;
}

uint32_t datamunge_random_MersenneTwister32_next(datamunge_random_MersenneTwister32* e) {
  if (e->index >= 624) {
    for (size_t i = 0; i < 624; ++i) {
      const uint32_t y = (e->state[i] & 0x80000000u) | (e->state[(i + 1) % 624] & 0x7fffffffu);
      e->state[i] = e->state[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
    }
    e->index = 0;
  }
  uint32_t y = e->state[e->index++];
  y ^= y >> 11;
  y ^= (y << 7) & 0x9d2c5680u;
  y ^= (y << 15) & 0xefc60000u;
  y ^= y >> 18;
  return y;
}

static datamunge_status mt32_source_next(void* engine, uint64_t* out) {
  datamunge_random_MersenneTwister32* e = (datamunge_random_MersenneTwister32*)engine;
  const uint64_t low = datamunge_random_MersenneTwister32_next(e);
  const uint64_t high = datamunge_random_MersenneTwister32_next(e);
  *out = low | high << 32;
  return DATAMUNGE_OK;
}

datamunge_random_Source datamunge_random_MersenneTwister32_source(datamunge_random_MersenneTwister32* e) {
  return datamunge_random_source(mt32_source_next, e);
}

static datamunge_status mt64_source_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

datamunge_random_Source datamunge_random_MersenneTwister64_source(datamunge_random_MersenneTwister64* e) {
  return datamunge_random_source(mt64_source_next, e);
}
