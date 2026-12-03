/* C tests for private helpers added with the random port: the u64 hash map, OS entropy, the
 * 128-bit arithmetic fallbacks and the long double kernels in random/kernels.h. */
#include <datamunge/random/random.h>

#include <float.h>

#include "../../../src/datamunge/base/platform/entropy.h"
#include "../../../src/datamunge/base/platform/int128.h"
#include "../../../src/datamunge/base/u64map.h"
#include "../../../src/datamunge/random/kernels.h"
#include "../check.h"

static void test_u64map(void) {
  datamunge_u64map m;
  datamunge_u64map_init(&m);
  size_t value = 0;
  int inserted = 0;
  CHECK(!datamunge_u64map_find(&m, 5, &value));
  for (uint64_t k = 0; k < 10000; ++k) {
    CHECK_OK(datamunge_u64map_emplace(&m, k * 0x9E3779B97F4A7C15ULL, (size_t)k, &value, &inserted));
    CHECK(inserted && value == k);
  }
  CHECK_OK(datamunge_u64map_emplace(&m, 7 * 0x9E3779B97F4A7C15ULL, 99, &value, &inserted));
  CHECK(!inserted && value == 7); /* first insertion wins */
  CHECK(datamunge_u64map_find(&m, 9999 * 0x9E3779B97F4A7C15ULL, &value) && value == 9999);
  CHECK(m.size == 10000);
  datamunge_u64map_free(&m);
  CHECK(m.capacity == 0);
}

static void test_int128_and_entropy(void) {
  uint64_t low = 0;
  CHECK(datamunge_mul64(UINT64_MAX, UINT64_MAX, &low) == UINT64_MAX - 1 && low == 1);
  CHECK(datamunge_mulmod64(UINT64_MAX - 1, UINT64_MAX - 2, UINT64_MAX) == 2);
  CHECK(datamunge_mod128(1, 0, 3) == 1); /* 2^64 mod 3 */
  const uint64_t a = datamunge_entropy64(), b = datamunge_entropy64();
  CHECK(a != b); /* 2^-64 false-failure chance */
}

static void test_kernels(void) {
  CHECK(datamunge_midpointl(LDBL_MAX, LDBL_MAX) == LDBL_MAX);
  CHECK(datamunge_midpointl(-3, 5) == 1);
  CHECK(datamunge_lerpl(2, 10, 0.25L) == 4);
  CHECK(datamunge_lerpl(2, 10, 1) == 10);
  /* log Gamma(x + 1/2) - log Gamma(x) ~ log(x) / 2 for large x */
  CHECK_NEAR((double)datamunge_random_gamma_increment(1e6L, 0.5L), 0.5 * log(1e6), 1e-6);
  CHECK_NEAR((double)datamunge_random_count_log_beta(2, 3), log(1.0 / 12), 1e-15);
  CHECK_NEAR((double)datamunge_random_exponential_deviance(1e-3L), (double)(1e-6L / 2 + 1e-9L / 6 + 1e-12L / 24 + 1e-15L / 120 + 1e-18L / 720), 1e-21);
  /* gamma_draw_log over a source: mean of exp(draw) ~ shape */
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, 3);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&engine);
  double sum = 0;
  for (int i = 0; i < 20000; ++i) {
    long double draw = 0;
    CHECK_OK(datamunge_random_gamma_draw_log(&source, 0.5L, 1.0L, &draw));
    sum += exp((double)draw);
  }
  CHECK_NEAR(sum / 20000, 0.5, 0.02);
}

int main(void) {
  test_u64map();
  test_int128_and_entropy();
  test_kernels();
  return check_finish();
}
