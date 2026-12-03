/* C tests for the private base-10^9 integers behind sqrt_digits and spigot
 * (src/datamunge/algorithms/detail/decimal_uint.h). */
#include <datamunge/base/alloc.h>
#include <string.h>

#include "../../../src/datamunge/algorithms/detail/decimal_uint.h"
#include "../check.h"

static int text_is(const datamunge_decimal_uint* x, const char* expected) {
  char* t = NULL;
  size_t n = 0;
  if (datamunge_decimal_uint_to_text(x, &t, &n) != DATAMUNGE_OK) return 0;
  const int ok = n == strlen(expected) && strcmp(t, expected) == 0;
  datamunge_free(t);
  return ok;
}

int main(void) {
  datamunge_decimal_uint a = {NULL, 0, 0}, b = {NULL, 0, 0}, c = {NULL, 0, 0};
  CHECK(text_is(&a, "0"));
  CHECK_OK(datamunge_decimal_uint_set_text(&a, "123456789012345678901234567890", 30));
  CHECK(a.size == 4 && text_is(&a, "123456789012345678901234567890"));
  CHECK_OK(datamunge_decimal_uint_set_u64(&b, 1000000000ULL));
  CHECK(b.size == 2 && b.words[0] == 0 && b.words[1] == 1);
  CHECK_OK(datamunge_decimal_uint_mul(&c, &a, &b));
  CHECK(text_is(&c, "123456789012345678901234567890000000000"));
  CHECK_OK(datamunge_decimal_uint_div(&b, &c, &a));
  CHECK(text_is(&b, "1000000000"));
  CHECK(datamunge_decimal_uint_compare(&a, &c) < 0 && datamunge_decimal_uint_compare(&c, &c) == 0);
  CHECK_OK(datamunge_decimal_uint_add(&a, &a));
  CHECK(text_is(&a, "246913578024691357802469135780"));
  CHECK_OK(datamunge_decimal_uint_mul_small(&a, 4000000000U));
  CHECK(text_is(&a, "987654312098765431209876543120000000000"));
  CHECK_OK(datamunge_decimal_uint_sub(&a, &c));
  CHECK(text_is(&a, "864197523086419752308641975230000000000"));
  CHECK_STATUS(datamunge_decimal_uint_sub(&b, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "decimal uint: negative subtraction");
  CHECK_OK(datamunge_decimal_uint_sub(&a, &a));
  CHECK(a.size == 0 && text_is(&a, "0"));
  CHECK_STATUS(datamunge_decimal_uint_div(&c, &b, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "decimal uint: zero division");
  CHECK_STATUS(datamunge_decimal_uint_set_text(&a, "", 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_decimal_uint_set_text(&a, "1x", 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "decimal uint: digit");
  CHECK_OK(datamunge_decimal_uint_set_text(&a, "000", 3));
  CHECK(a.size == 0);
  CHECK_OK(datamunge_decimal_uint_mul_small(&b, 0));
  CHECK(b.size == 0);
  datamunge_decimal_uint_free(&a);
  datamunge_decimal_uint_free(&b);
  datamunge_decimal_uint_free(&c);
  CHECK(c.words == NULL);
  return check_finish();
}
