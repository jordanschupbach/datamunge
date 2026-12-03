/** @file sqrt_digits_test.c
 *  @brief C tests for the paired-digit square root. */
#include <datamunge/algorithms/sqrt_digits.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_SqrtDigitsOptions o = datamunge_algorithms_SqrtDigitsOptions_default();
  CHECK(o.max_fractional_digits == 4096 && o.max_history_characters == 1000000);
  datamunge_algorithms_SqrtDigitsRun r;
  CHECK_OK(datamunge_algorithms_sqrt_digits_run(2, 10, &o, false, &r));
  CHECK_STR(r.digits, "1.4142135623");
  CHECK(r.digits_size == 12 && r.history == NULL);
  datamunge_algorithms_SqrtDigitsRun_free(&r);
  CHECK(r.digits == NULL);

  CHECK_OK(datamunge_algorithms_sqrt_digits_run(144, 0, &o, false, &r));
  CHECK_STR(r.digits, "12.");
  datamunge_algorithms_SqrtDigitsRun_free(&r);
  CHECK_OK(datamunge_algorithms_sqrt_digits_run(0, 2, &o, false, &r));
  CHECK_STR(r.digits, "0.00");
  CHECK(r.candidate_tests == 30);
  datamunge_algorithms_SqrtDigitsRun_free(&r);
  CHECK_OK(datamunge_algorithms_sqrt_digits_run(UINT64_MAX, 1, &o, false, &r));
  CHECK_STR(r.digits, "4294967295.9");
  datamunge_algorithms_SqrtDigitsRun_free(&r);

  CHECK_OK(datamunge_algorithms_sqrt_digits_run(152, 1, &o, true, &r));
  /* "0152": pairs 01, 52; root 1, 12, 123 */
  CHECK_STR(r.digits, "12.3");
  CHECK(r.history_count == 3);
  CHECK(r.history[0].pair == 1 && r.history[0].digit == 1);
  CHECK_STR(r.history[0].prefix, "1");
  CHECK_STR(r.history[0].remainder, "0");
  CHECK(r.history[1].pair == 52 && r.history[1].digit == 2);
  CHECK_STR(r.history[1].remainder, "8");
  CHECK(r.history[2].pair == 0 && r.history[2].digit == 3 && r.history[2].step == 2);
  CHECK_STR(r.history[2].prefix, "123");
  CHECK_STR(r.history[2].remainder, "71");
  datamunge_algorithms_SqrtDigitsRun_free(&r);
  datamunge_algorithms_SqrtDigitsRun_free(NULL);

  CHECK_STATUS(datamunge_algorithms_sqrt_digits_run(2, -1, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sqrt digits: negative count");
  CHECK_STATUS(datamunge_algorithms_sqrt_digits_run(2, 4097, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sqrt digits: count");
  datamunge_algorithms_SqrtDigitsOptions h = {0, 5};
  CHECK_STATUS(datamunge_algorithms_sqrt_digits_run(2, 5, &h, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sqrt digits: history");
  return check_finish();
}
