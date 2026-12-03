/** @file division_test.c
 *  @brief C tests for integer division (datamunge/algorithms/division.h). */
#include <datamunge/algorithms/division.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_DivisionAnalysis a = datamunge_algorithms_restoring_division_analyze(100, 7);
  CHECK(a.valid_divisor && a.result.quotient == 14 && a.result.remainder == 2 && a.result.iterations == 64);
  CHECK(a.bit_steps == 64 && a.comparison_tests == 64 && a.subtractions + a.hypothetical_restores == 64);
  a = datamunge_algorithms_non_restoring_division_analyze(UINT64_MAX, 3);
  CHECK(a.result.quotient == UINT64_MAX / 3 && a.result.remainder == 0);
  CHECK(a.comparison_tests == 129 && a.subtractions + a.additions >= 64);
  CHECK_OK(datamunge_algorithms_integer_newton_division_analyze(UINT64_MAX, 7, &a));
  CHECK(a.result.quotient == UINT64_MAX / 7 && a.result.remainder == UINT64_MAX % 7 && a.reciprocal_updates == 5);
  CHECK_OK(datamunge_algorithms_integer_newton_division_analyze(3, 7, &a));
  CHECK(a.result.quotient == 0 && a.result.remainder == 3 && a.result.iterations == 0);
  a = datamunge_algorithms_restoring_division_analyze(5, 0);
  CHECK(!a.valid_divisor && a.result.quotient == 0 && a.bit_steps == 0);

  datamunge_algorithms_RestoringDivisionTrace rt;
  CHECK_OK(datamunge_algorithms_restoring_division_trace(217, 13, 0, &rt));
  CHECK(rt.step_count == 64 && rt.captured_entries == 69 && rt.steps[0].bit == 63 && rt.steps[63].bit == 0);
  CHECK(rt.steps[63].quotient_after == 16 && rt.steps[63].remainder_after == 9);
  CHECK_STATUS(datamunge_algorithms_restoring_division_trace(217, 13, 68, &rt), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "integer division: capture quota");
  CHECK_OK(datamunge_algorithms_restoring_division_trace(217, 0, 5, &rt));
  CHECK(rt.step_count == 0 && rt.captured_entries == 5);

  datamunge_algorithms_NonRestoringDivisionTrace nt;
  CHECK_OK(datamunge_algorithms_non_restoring_division_trace(217, 13, 0, &nt));
  CHECK(nt.step_count == 64 && nt.analysis.result.quotient == 16 && nt.analysis.result.remainder == 9);
  CHECK(nt.final_after.negative == false && nt.final_after.low == 9);

  datamunge_algorithms_IntegerNewtonDivisionTrace wt;
  CHECK_OK(datamunge_algorithms_integer_newton_division_trace(1000000, 999, 0, &wt));
  CHECK(wt.step_count == 5 && wt.check_count >= 2);
  CHECK(wt.captured_entries == 10 + wt.step_count + wt.check_count);
  CHECK(wt.analysis.result.quotient == 1001 && wt.analysis.result.remainder == 1);
  CHECK(wt.checks[wt.check_count - 1].downward == false && !wt.checks[wt.check_count - 1].changed);
  datamunge_algorithms_IntegerNewtonDivisionTrace_free(&wt);
  CHECK_STATUS(datamunge_algorithms_integer_newton_division_trace(1000000, 999, 12, &wt), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "integer division: capture quota");

  char text[DATAMUNGE_ALGORITHMS_DIVISION_DECIMAL_SIZE];
  datamunge_algorithms_DivisionWideValue w = {UINT64_MAX, UINT64_MAX, true};
  CHECK(datamunge_algorithms_division_wide_decimal(w, text) == 40);
  CHECK_STR(text, "-340282366920938463463374607431768211455");
  w.high = 0; w.low = 0;
  datamunge_algorithms_division_wide_decimal(w, text);
  CHECK_STR(text, "0");
  w.high = 1; w.low = 0; w.negative = false;
  CHECK(datamunge_algorithms_division_wide_approximation(w) == 0x1p64);
  w.high = 0x1FFFFFFFFFFFFFull; w.low = UINT64_MAX;
  CHECK(datamunge_algorithms_division_wide_approximation(w) == 0x1p117);

  size_t count = 0;
  const datamunge_algorithms_DivisionPair* p = datamunge_algorithms_integer_newton_demo_pairs(&count);
  CHECK(count == 4 && p[3].dividend == UINT64_MAX && p[3].divisor == 7);
  p = datamunge_algorithms_nonrestoring_demo_pairs(&count);
  CHECK(count == 4 && p[0].dividend == 217);
  const uint64_t* d = datamunge_algorithms_division_work_dividends(&count);
  CHECK(count == 6 && d[5] == 4294967295u);
  return check_finish();
}
