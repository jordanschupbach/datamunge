/* C tests for datamunge/algorithms/integer_arithmetic.h */
#include "../../../src/datamunge/base/platform/wide_integer.h"
#include "../check.h"
#include <datamunge/algorithms/integer_arithmetic.h>

int main(void) {
  char buf[DATAMUNGE_ALGORITHMS_INT128_TEXT_SIZE];
  datamunge_algorithms_uint128 max = datamunge_algorithms_uint128_from_words(UINT64_MAX, UINT64_MAX);
  datamunge_algorithms_int128 min = datamunge_algorithms_int128_from_bits(datamunge_algorithms_uint128_from_words(UINT64_C(1) << 63, 0));
  uint64_t k;
  CHECK(datamunge_algorithms_integer_sqrt_u64(0) == 0);
  CHECK(datamunge_algorithms_integer_sqrt_u64(1) == 1);
  CHECK(datamunge_algorithms_integer_sqrt_u64(15) == 3);
  CHECK(datamunge_algorithms_integer_sqrt_u64(16) == 4);
  CHECK(datamunge_algorithms_integer_sqrt_u64(UINT64_MAX) == 4294967295u);
  CHECK(datamunge_algorithms_integer_sqrt_u128(dm_u128_word(0)) == 0);
  CHECK(datamunge_algorithms_integer_sqrt_u128(max) == UINT64_MAX);
  CHECK(datamunge_algorithms_integer_sqrt_u128(datamunge_algorithms_uint128_from_words(1, 0)) == (uint64_t)1 << 32);
  for (k = 1; k < 2000000000u; k = k * 3 + 1) {
    datamunge_algorithms_uint128 sq = dm_u128_word(k * k);
    CHECK(datamunge_algorithms_integer_sqrt_u128(sq) == k);
    CHECK(datamunge_algorithms_integer_sqrt_u128(dm_u128_word(k * k - 1)) == k - 1);
  }
  CHECK(datamunge_algorithms_uint128_text(dm_u128_word(0), buf) == 1);
  CHECK_STR(buf, "0");
  datamunge_algorithms_uint128_text(datamunge_algorithms_uint128_from_words(UINT64_C(1) << 36, 0), buf);
  CHECK_STR(buf, "1267650600228229401496703205376");
  CHECK(datamunge_algorithms_uint128_text(max, buf) == 39);
  CHECK_STR(buf, "340282366920938463463374607431768211455");
  CHECK(datamunge_algorithms_int128_text(dm_i128_word(-1), buf) == 2);
  CHECK_STR(buf, "-1");
  CHECK(datamunge_algorithms_int128_text(min, buf) == 40);
  CHECK_STR(buf, "-170141183460469231731687303715884105728");
  datamunge_algorithms_int128_text(dm_i128_word(12345), buf);
  CHECK_STR(buf, "12345");
  return check_finish();
}
