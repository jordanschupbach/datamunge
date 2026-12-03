/** @file checksums_test.c
 *  @brief C tests for the Adler-32 kernels (datamunge/algorithms/checksums.h). */
#include <datamunge/algorithms/checksums.h>

#include "../check.h"

int main(void) {
  const unsigned char* wiki = (const unsigned char*)"Wikipedia";
  CHECK(datamunge_algorithms_adler32(wiki, 9) == 0x11E60398U);
  CHECK(datamunge_algorithms_adler32(NULL, 0) == 1U);
  CHECK(datamunge_algorithms_adler32_update(datamunge_algorithms_adler32(wiki, 4), wiki + 4, 5) == 0x11E60398U);
  CHECK(datamunge_algorithms_adler32_combine(datamunge_algorithms_adler32(wiki, 4), datamunge_algorithms_adler32(wiki + 4, 5),
                                             5) == 0x11E60398U);

  /* Long runs exercise the NMAX reduction. */
  static unsigned char big[20000];
  for (size_t i = 0; i < sizeof big; ++i) big[i] = 0xFF;
  uint32_t step = 1;
  for (size_t i = 0; i < sizeof big; ++i) step = datamunge_algorithms_adler32_update(step, big + i, 1);
  CHECK(datamunge_algorithms_adler32(big, sizeof big) == step);

  const unsigned char* abr = (const unsigned char*)"abracadabra";
  uint32_t sums[8];
  size_t count = 99;
  CHECK_OK(datamunge_algorithms_adler32_windows(abr, 11, 4, sums, &count));
  CHECK(count == 8);
  for (size_t s = 0; s < 8; ++s) CHECK(sums[s] == datamunge_algorithms_adler32(abr + s, 4));
  CHECK_OK(datamunge_algorithms_adler32_windows(abr, 3, 4, sums, &count));
  CHECK(count == 0);
  CHECK_STATUS(datamunge_algorithms_adler32_windows(abr, 11, 0, sums, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adler32_windows: window must be at least 1");

  double p = 0.0;
  CHECK_OK(datamunge_algorithms_adler32_collision_probability(1000000, 65535.0 / 12.0, &p));
  CHECK_NEAR(p * 65521.0 * 65521.0, 1.0, 1e-6);
  CHECK_OK(datamunge_algorithms_adler32_collision_probability(3, 65535.0 / 12.0, &p));
  CHECK(p > 1.0 / (65521.0 * 65521.0));
  CHECK_STATUS(datamunge_algorithms_adler32_collision_probability(2, 1.0, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adler32_collision_probability: length must be at least 3");
  CHECK_STATUS(datamunge_algorithms_adler32_collision_probability(5, 0.0, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adler32_collision_probability: byte_variance must be positive");
  return check_finish();
}
