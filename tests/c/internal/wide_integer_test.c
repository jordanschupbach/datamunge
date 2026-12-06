/** @file wide_integer_test.c
 *  @brief Exercise two-word carries, products and signed and unsigned division. */
#include "../../../src/datamunge/base/platform/wide_integer.h"

#include "../check.h"

#if defined(__SIZEOF_INT128__)
__extension__ typedef unsigned __int128 native_unsigned;
__extension__ typedef __int128 native_signed;

static native_unsigned native_bits(dm_u128 value) {
  return ((native_unsigned)datamunge_algorithms_uint128_high(value) << 64) |
         datamunge_algorithms_uint128_low(value);
}

static uint64_t next_word(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}
#endif

int main(void) {
  const dm_u128 max = datamunge_algorithms_uint128_from_words(UINT64_MAX, UINT64_MAX);
  const dm_u128 high = datamunge_algorithms_uint128_from_words(1, 0);
  const dm_u128 one = dm_u128_word(1);
  CHECK(dm_u128_cmp(dm_u128_add(dm_u128_word(UINT64_MAX), one), high) == 0);
  CHECK(dm_u128_cmp(dm_u128_sub(dm_u128_word(0), one), max) == 0);
  const dm_u128 product = dm_u128_product(UINT64_MAX, UINT64_MAX);
  CHECK(datamunge_algorithms_uint128_high(product) == UINT64_MAX - 1);
  CHECK(datamunge_algorithms_uint128_low(product) == 1);

  dm_u128 remainder;
  const dm_u128 quotient = dm_u128_divrem(max, high, &remainder);
  CHECK(dm_u128_cmp(quotient, dm_u128_word(UINT64_MAX)) == 0);
  CHECK(dm_u128_cmp(remainder, dm_u128_word(UINT64_MAX)) == 0);
  const dm_u128 half = datamunge_algorithms_uint128_from_words(UINT64_C(1) << 63, 0);
  CHECK(dm_u128_cmp(dm_u128_div(max, half), one) == 0);
  CHECK(dm_u128_cmp(dm_u128_mod(max, half), dm_u128_sub(half, one)) == 0);

  const dm_i128 minus_seven = dm_i128_word(-7), three = dm_i128_word(3);
  CHECK(dm_i128_cmp(dm_i128_div(minus_seven, three), dm_i128_word(-2)) == 0);
  CHECK(dm_i128_cmp(dm_i128_mod(minus_seven, three), dm_i128_word(-1)) == 0);
  CHECK(dm_u128_cmp(dm_i128_abs(datamunge_algorithms_int128_from_bits(half)), half) == 0);

#if defined(__SIZEOF_INT128__)
  uint64_t state = UINT64_C(0x3b710a9d99e712c5);
  for (int i = 0; i < 4096; ++i) {
    const uint64_t a_high = next_word(&state), a_low = next_word(&state);
    const uint64_t b_high = next_word(&state) >> (i & 63), b_low = next_word(&state) | 1u;
    const dm_u128 a = datamunge_algorithms_uint128_from_words(a_high, a_low);
    const dm_u128 b = datamunge_algorithms_uint128_from_words(b_high, b_low);
    const native_unsigned x = native_bits(a), y = native_bits(b);
    CHECK(native_bits(dm_u128_mul(a, b)) == x * y);
    CHECK(native_bits(dm_u128_add(a, b)) == x + y);
    CHECK(native_bits(dm_u128_sub(a, b)) == x - y);
    CHECK(native_bits(dm_u128_divrem(a, b, &remainder)) == x / y);
    CHECK(native_bits(remainder) == x % y);

    const dm_i128 negative = datamunge_algorithms_int128_from_bits(a);
    const dm_i128 other = datamunge_algorithms_int128_from_bits(i & 1 ? b : dm_u128_sub(dm_u128_word(0), b));
    const native_signed m = (native_signed)x;
    const native_signed n = (native_signed)native_bits(datamunge_algorithms_int128_bits(other));
    CHECK((native_signed)native_bits(datamunge_algorithms_int128_bits(dm_i128_div(negative, other))) == m / n);
    CHECK((native_signed)native_bits(datamunge_algorithms_int128_bits(dm_i128_mod(negative, other))) == m % n);
  }
#endif
  return check_finish();
}
