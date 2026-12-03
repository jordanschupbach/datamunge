/* C tests for datamunge/algorithms/integer_arithmetic.h */
#include "../check.h"
#include <datamunge/algorithms/integer_arithmetic.h>

int main(void) {
  char buf[DATAMUNGE_ALGORITHMS_INT128_TEXT_SIZE];
  datamunge_algorithms_uint128 max = ~(datamunge_algorithms_uint128)0;
  datamunge_algorithms_int128 min = (datamunge_algorithms_int128)((datamunge_algorithms_uint128)1 << 127);
  uint64_t k;
  CHECK(datamunge_algorithms_integer_sqrt_u64(0) == 0);
  CHECK(datamunge_algorithms_integer_sqrt_u64(1) == 1);
  CHECK(datamunge_algorithms_integer_sqrt_u64(15) == 3);
  CHECK(datamunge_algorithms_integer_sqrt_u64(16) == 4);
  CHECK(datamunge_algorithms_integer_sqrt_u64(UINT64_MAX) == 4294967295u);
  CHECK(datamunge_algorithms_integer_sqrt_u128(0) == 0);
  CHECK(datamunge_algorithms_integer_sqrt_u128(max) == UINT64_MAX);
  CHECK(datamunge_algorithms_integer_sqrt_u128((datamunge_algorithms_uint128)1 << 64) == (uint64_t)1 << 32);
  for (k = 1; k < 2000000000u; k = k * 3 + 1) {
    datamunge_algorithms_uint128 sq = (datamunge_algorithms_uint128)k * k;
    CHECK(datamunge_algorithms_integer_sqrt_u128(sq) == k);
    CHECK(datamunge_algorithms_integer_sqrt_u128(sq - 1) == k - 1);
  }
  CHECK(datamunge_algorithms_uint128_text(0, buf) == 1);
  CHECK_STR(buf, "0");
  datamunge_algorithms_uint128_text((datamunge_algorithms_uint128)1 << 100, buf);
  CHECK_STR(buf, "1267650600228229401496703205376");
  CHECK(datamunge_algorithms_uint128_text(max, buf) == 39);
  CHECK_STR(buf, "340282366920938463463374607431768211455");
  CHECK(datamunge_algorithms_int128_text(-1, buf) == 2);
  CHECK_STR(buf, "-1");
  CHECK(datamunge_algorithms_int128_text(min, buf) == 40);
  CHECK_STR(buf, "-170141183460469231731687303715884105728");
  datamunge_algorithms_int128_text(12345, buf);
  CHECK_STR(buf, "12345");
  return check_finish();
}
