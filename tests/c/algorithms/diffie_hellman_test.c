/** @file diffie_hellman_test.c
 *  @brief C tests for datamunge/algorithms/diffie_hellman.h.
 */
#include "../check.h"

#include <datamunge/algorithms/diffie_hellman.h>

int main(void) {
  uint64_t v = 0;
  CHECK_OK(datamunge_algorithms_dh_public_key(5, 6, 23, &v));
  CHECK(v == 8);
  CHECK_OK(datamunge_algorithms_dh_shared_secret(19, 6, 23, &v));
  CHECK(v == 2);
  CHECK_OK(datamunge_algorithms_dh_public_key(5, 6, 1, &v));
  CHECK(v == 0);
  CHECK_STATUS(datamunge_algorithms_dh_public_key(5, 6, 0, &v), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_DhExchange x;
  CHECK_OK(datamunge_algorithms_dh_exchange(5, 6, 15, 23, &x));
  CHECK(x.generator == 5 && x.modulus == 23);
  CHECK(x.alice_public == 8 && x.bob_public == 19 && x.alice_shared == 2 && x.bob_shared == 2);
  CHECK_OK(datamunge_algorithms_dh_exchange(7, 123456, 987654, 2147483647u, &x));
  CHECK(x.alice_public == 744111946u && x.bob_public == 1598667707u && x.alice_shared == 490982923u);
  CHECK(x.alice_shared == x.bob_shared);
  CHECK_STATUS(datamunge_algorithms_dh_exchange(5, 6, 15, 0, &x), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_DhPowerCycle c;
  CHECK_OK(datamunge_algorithms_dh_power_cycle(4, 23, 1000000, &c));
  const uint64_t expected[11] = {1, 4, 16, 18, 3, 12, 2, 8, 9, 13, 6};
  CHECK(c.order == 11 && c.value_count == 11 && c.modulus == 23 && c.generator == 4);
  for (size_t i = 0; i < 11 && i < c.value_count; ++i) CHECK(c.values[i] == expected[i]);
  datamunge_algorithms_DhPowerCycle_free(&c);
  CHECK(c.values == NULL);
  CHECK_OK(datamunge_algorithms_dh_power_cycle(5, 23, 22, &c));
  CHECK(c.order == 22 && c.values[0] == 1 && c.values[21] == 14);
  datamunge_algorithms_DhPowerCycle_free(&c);
  CHECK_OK(datamunge_algorithms_dh_power_cycle(1, 2, 0, &c));
  CHECK(c.order == 1 && c.values[0] == 1);
  datamunge_algorithms_DhPowerCycle_free(&c);
  datamunge_algorithms_DhPowerCycle_free(NULL);

  CHECK_STATUS(datamunge_algorithms_dh_power_cycle(5, 23, 21, &c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "dh_power_cycle: actual order cap or capacity");
  CHECK_STATUS(datamunge_algorithms_dh_power_cycle(2, 21, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dh_power_cycle: prime p and 1<=g<p required");
  CHECK_STATUS(datamunge_algorithms_dh_power_cycle(0, 23, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_dh_power_cycle(23, 23, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
