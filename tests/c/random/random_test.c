/** @file random_test.c
 *  @brief C engines (reference outputs) and samplers (validation, cache, callback errors). */
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static datamunge_status failing_next(void* engine, uint64_t* out) {
  (void)engine;
  (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "engine broke");
}

int main(void) {
  datamunge_random_SplitMix64 sm;
  datamunge_random_SplitMix64_seed(&sm, 42);
  CHECK(datamunge_random_SplitMix64_next(&sm) == 13679457532755275413ULL);

  datamunge_random_Sfc64 sfc;
  datamunge_random_Sfc64_seed(&sfc, 0xC0FFEEULL);
  CHECK(datamunge_random_Sfc64_next(&sfc, NULL, NULL) == 13215376215447164276ULL);

  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, 5489);
  CHECK(datamunge_random_MersenneTwister64_next(&mt) == 14514284786278117030ULL); /* std::mt19937_64 default */
  for (int i = 1; i < 9999; ++i) (void)datamunge_random_MersenneTwister64_next(&mt);
  CHECK(datamunge_random_MersenneTwister64_next(&mt) == 9981545732273789042ULL); /* the standard's 10000th value */

  /* RFC 8439 section 2.3.2: first keystream word of the test block */
  uint32_t key[8];
  for (uint32_t i = 0; i < 8; ++i) key[i] = (4 * i) | (4 * i + 1) << 8 | (4 * i + 2) << 16 | (4 * i + 3) << 24;
  const uint32_t nonce[3] = {0x09000000u, 0x4a000000u, 0u};
  datamunge_random_ChaCha20 chacha;
  datamunge_random_ChaCha20_init(&chacha, key, nonce, 1);
  uint64_t word = 0;
  CHECK_OK(datamunge_random_ChaCha20_next(&chacha, &word));
  CHECK((uint32_t)word == 0xe4e7f110u && (uint32_t)(word >> 32) == 0x15593bd1u);
  datamunge_random_ChaCha20_init(&chacha, key, NULL, UINT32_MAX);
  for (int i = 0; i < 8; ++i) CHECK_OK(datamunge_random_ChaCha20_next(&chacha, &word));
  CHECK(datamunge_random_ChaCha20_remaining(&chacha) == 0);
  CHECK_STATUS(datamunge_random_ChaCha20_next(&chacha, &word), DATAMUNGE_LENGTH_ERROR);

  datamunge_random_BlumBlumShub bbs;
  CHECK_STATUS(datamunge_random_BlumBlumShub_seed(&bbs, 5, 7, 7), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_random_BlumBlumShub_seed(&bbs, 3, 7, 11));
  CHECK(bbs.state == 9 && datamunge_random_BlumBlumShub_next_bit(&bbs) == (81 % 77 & 1));

  uint64_t ring[55];
  size_t index = 0;
  CHECK_STATUS(datamunge_random_lagged_fibonacci_seed(1, 55, 55, ring), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_random_lagged_fibonacci_seed(1, 24, 55, ring));
  datamunge_random_LaggedFibonacciStep step;
  const uint64_t first = datamunge_random_lagged_fibonacci_step(ring, 55, 24, &index, &step);
  CHECK(step.write_index == 0 && step.short_index == 31 && step.next_index == 1 && first == step.value);

  uint64_t acorn[4], copy[4];
  CHECK_OK(datamunge_random_acorn64_seed(7, 3, acorn));
  CHECK(acorn[0] & 1);
  memcpy(copy, acorn, sizeof acorn);
  for (int i = 0; i < 1000; ++i) (void)datamunge_random_acorn64_next(acorn, 4);
  CHECK_OK(datamunge_random_acorn64_discard(copy, 4, 1000));
  CHECK(memcmp(acorn, copy, sizeof acorn) == 0);

  datamunge_random_Xoshiro256StarStar xo, jumped;
  datamunge_random_Xoshiro256StarStar_seed(&xo, 1);
  jumped = xo;
  datamunge_random_Xoshiro256StarStar_jump(&jumped, 0);
  CHECK(memcmp(&xo, &jumped, sizeof xo) != 0);
  const uint64_t zero[4] = {0, 0, 0, 0};
  CHECK_STATUS(datamunge_random_Xoshiro256StarStar_set(&xo, zero), DATAMUNGE_INVALID_ARGUMENT);

  /* samplers */
  datamunge_random_SplitMix64_seed(&sm, 42);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&sm);
  uint64_t u = 0;
  CHECK_OK(datamunge_random_uniform_u64(&source, 7, 7, &u));
  CHECK(u == 7);
  CHECK_STATUS(datamunge_random_uniform_u64(&source, 8, 7, &u), DATAMUNGE_INVALID_ARGUMENT);
  double x = 0;
  CHECK_OK(datamunge_random_uniform(&source, -2, 5, &x));
  CHECK(x >= -2 && x < 5);
  CHECK_OK(datamunge_random_uniform(&source, 1.0, nextafter(1.0, 2.0), &x));
  CHECK(x == 1.0);
  CHECK_STATUS(datamunge_random_uniform(&source, 1, 1, &x), DATAMUNGE_INVALID_ARGUMENT);
  int b = 0;
  CHECK_OK(datamunge_random_bernoulli(&source, 1.0, &b));
  CHECK(b == 1);
  CHECK_STATUS(datamunge_random_bernoulli(&source, NAN, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_random_exponential(&source, 0, &x), DATAMUNGE_INVALID_ARGUMENT);
  const uint64_t before = sm.state;
  double z1 = 0, z2 = 0;
  CHECK_OK(datamunge_random_normal(&source, &z1));
  CHECK(source.has_spare && sm.state != before);
  const uint64_t after = sm.state;
  CHECK_OK(datamunge_random_normal(&source, &z2));
  CHECK(!source.has_spare && sm.state == after); /* the spare consumes no raw word */
  CHECK_STATUS(datamunge_random_normal_scaled(&source, 0, -1, &x), DATAMUNGE_INVALID_ARGUMENT);
  int overflowed = 0;
  for (int i = 0; i < 100 && !overflowed; ++i)
    overflowed = datamunge_random_normal_scaled(&source, 1.7e308, 1.7e308, &x) == DATAMUNGE_OVERFLOW;
  CHECK(overflowed);

  datamunge_random_Source broken = datamunge_random_source(failing_next, NULL);
  CHECK_STATUS(datamunge_random_uniform01(&broken, &x), DATAMUNGE_RUNTIME_ERROR);
  CHECK(strcmp(datamunge_last_error(), "engine broke") == 0);
  CHECK_STATUS(datamunge_random_normal(&broken, &x), DATAMUNGE_RUNTIME_ERROR);
  return check_finish();
}
