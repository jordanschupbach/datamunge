/** @file selection_rng_test.c
 *  @brief The C selection xorshift stream: seeding, closed-form first words and ranges. */
#include <datamunge/algorithms/selection_rng.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  /* Zero seed falls back to the golden-ratio constant. */
  datamunge_algorithms_SelRng z = datamunge_algorithms_SelRng_init(0);
  CHECK(z.s == 0x9E3779B97F4A7C15ULL);
  datamunge_algorithms_SelRng r = datamunge_algorithms_SelRng_init(1);
  CHECK(r.s == 1);
  /* xorshift 13/7/17 from state 1, computed by hand. */
  uint64_t x = 1;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  CHECK(datamunge_algorithms_SelRng_next(&r) == x);
  CHECK(x == 0x0000000040822041ULL);
  CHECK(r.s == x);
  /* uniform is the top 53 bits of the next word. */
  datamunge_algorithms_SelRng a = datamunge_algorithms_SelRng_init(12345);
  datamunge_algorithms_SelRng b = a;
  const uint64_t w = datamunge_algorithms_SelRng_next(&b);
  const double u = datamunge_algorithms_SelRng_uniform(&a);
  CHECK(u == (double)(w >> 11) / 9007199254740992.0);
  CHECK(a.s == b.s);
  /* below stays in range and never yields the zero state. */
  for (int i = 0; i < 1000; ++i) {
    CHECK(datamunge_algorithms_SelRng_below(&a, 7) < 7);
    const double v = datamunge_algorithms_SelRng_uniform(&a);
    CHECK(v >= 0.0 && v < 1.0);
    CHECK(a.s != 0);
  }
  CHECK(datamunge_algorithms_SelRng_below(&a, 1) == 0);
  return check_finish();
}
