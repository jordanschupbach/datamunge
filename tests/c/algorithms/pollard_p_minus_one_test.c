/** @file pollard_p_minus_one_test.c
 *  @brief C tests for pollard_p_minus_one.h. */
#include "../check.h"
#include <datamunge/algorithms/pollard_p_minus_one.h>

int main(void) {
  uint64_t d = 0;
  datamunge_algorithms_PMinusOneRun r;
  datamunge_algorithms_PMinusOneTrace t;
  datamunge_algorithms_PMinusOneOptions o = datamunge_algorithms_p_minus_one_default_options();
  CHECK(o.max_stages == 1000000 && o.max_trace_records == 1000000);
  /* 299 = 13 * 23, 13-1 = 12 | 4! */
  CHECK_OK(datamunge_algorithms_pollard_p_minus_1(299, 10, &d));
  CHECK(d == 13);
  CHECK_OK(datamunge_algorithms_pollard_p_minus_1(10, 10, &d));
  CHECK(d == 2);
  CHECK_OK(datamunge_algorithms_pollard_p_minus_one_run(2, 10, o, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_PMINUSONE_SMALL_PRIME && r.divisor == 0);
  CHECK_OK(datamunge_algorithms_pollard_p_minus_one_run(299, 10, o, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_PMINUSONE_PROPER_FACTOR && r.stages == 3);
  CHECK_OK(datamunge_algorithms_pollard_p_minus_one_run(299, 2, o, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_PMINUSONE_BOUND_EXHAUSTED && r.stages == 1);
  CHECK_OK(datamunge_algorithms_pollard_p_minus_one_trace(299, 10, o, &t));
  CHECK(t.stage_count == 3 && t.stages[0].j == 2 && t.stages[0].after == 4 && t.stages[2].gcd == 13);
  datamunge_algorithms_PMinusOneTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_pollard_p_minus_1(1, 10, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "p-minus-one requires n>=2");
  o.max_trace_records = 2;
  CHECK_STATUS(datamunge_algorithms_pollard_p_minus_one_trace(299, 10, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "p-minus-one stage/history policy");
  return check_finish();
}
