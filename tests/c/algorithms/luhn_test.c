/* C tests for datamunge/algorithms/luhn.h. */
#include "../check.h"

#include <datamunge/algorithms/luhn.h>

int main(void) {
  int d = -5;
  CHECK_OK(datamunge_algorithms_luhn_check_digit("7992739871", 10, &d));
  CHECK(d == 3);
  CHECK_OK(datamunge_algorithms_luhn_check_digit("", 0, &d));
  CHECK(d == 0);
  bool v = false;
  CHECK_OK(datamunge_algorithms_luhn_validate("79927398713", 11, &v));
  CHECK(v);
  CHECK_OK(datamunge_algorithms_luhn_validate("79927398710", 11, &v));
  CHECK(!v);
  CHECK_OK(datamunge_algorithms_luhn_validate("", 0, &v));
  CHECK(!v);
  CHECK_STATUS(datamunge_algorithms_luhn_validate("12a4", 4, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Luhn: only ASCII decimal bytes are accepted");

  datamunge_algorithms_LuhnAnalysis a;
  CHECK_OK(datamunge_algorithms_luhn_analyze("79927398713", 11, DATAMUNGE_ALGORITHMS_LUHN_FULL, &a));
  CHECK(a.valid && a.remainder == 0 && a.check_digit == -1 && a.digits == 11 && a.doubled == 5);
  CHECK_STATUS(datamunge_algorithms_luhn_analyze("1", 1, 9, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Luhn: invalid mode");

  datamunge_algorithms_LuhnTrace t;
  CHECK_OK(datamunge_algorithms_luhn_trace("59", 2, DATAMUNGE_ALGORITHMS_LUHN_FULL, 4, &t));
  CHECK(t.step_count == 2 && t.captured_entries == 4);
  CHECK(t.steps[0].index == 1 && !t.steps[0].doubled && t.steps[0].after == 9);
  CHECK(t.steps[1].doubled && t.steps[1].raw == 10 && t.steps[1].reduced && t.steps[1].contribution == 1);
  CHECK(t.analysis.valid);
  CHECK_STR(t.input, "59");
  datamunge_algorithms_LuhnTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_luhn_trace("59", 2, DATAMUNGE_ALGORITHMS_LUHN_FULL, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Luhn: trace quota");

  datamunge_algorithms_LuhnErrorStudy s;
  CHECK_OK(datamunge_algorithms_luhn_error_study("7992739871", 10, 0, &s));
  CHECK_STR(s.full, "79927398713");
  CHECK(s.substitutions == 99 && s.substitutions_detected == 99);
  CHECK(s.case_count == s.substitutions + s.swaps);
  CHECK(s.swaps_detected <= s.swaps);
  CHECK(s.captured_entries == 10 + 11 + s.case_count * 12);
  datamunge_algorithms_LuhnErrorStudy_free(&s);
  CHECK(s.cases == NULL);
  CHECK_STATUS(datamunge_algorithms_luhn_error_study("7992739871", 10, 100, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Luhn: complete error-study quota");
  return check_finish();
}
