/* MT19937 (32-bit): the C++ standard's conformance value and the Source word layout. */
#include <datamunge/random/random.h>

#include "../check.h"

int main(void) {
  datamunge_random_MersenneTwister32 e;
  datamunge_random_MersenneTwister32_seed(&e, 5489u);
  uint32_t value = 0;
  for (int i = 0; i < 10000; ++i) value = datamunge_random_MersenneTwister32_next(&e);
  CHECK(value == 4123659995u); /* [rand.predef]: 10000th output of default-seeded mt19937 */

  datamunge_random_MersenneTwister32 a, b;
  datamunge_random_MersenneTwister32_seed(&a, 7);
  datamunge_random_MersenneTwister32_seed(&b, 7);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(&b);
  for (int i = 0; i < 1000; ++i) {
    const uint64_t low = datamunge_random_MersenneTwister32_next(&a);
    const uint64_t high = datamunge_random_MersenneTwister32_next(&a);
    uint64_t word = 0;
    CHECK_OK(datamunge_random_next_u64(&source, &word));
    CHECK(word == (low | high << 32));
  }
  datamunge_random_MersenneTwister64 c, d;
  datamunge_random_MersenneTwister64_seed(&c, 11);
  datamunge_random_MersenneTwister64_seed(&d, 11);
  datamunge_random_Source source64 = datamunge_random_MersenneTwister64_source(&d);
  for (int i = 0; i < 1000; ++i) {
    uint64_t word = 0;
    CHECK_OK(datamunge_random_next_u64(&source64, &word));
    CHECK(word == datamunge_random_MersenneTwister64_next(&c));
  }
  return check_finish();
}
