/** @file nth_root_test.c
 *  @brief C tests for the Newton n-th root. */
#include <datamunge/algorithms/nth_root.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_NthRootOptions d = datamunge_algorithms_nth_root_default_options();
  CHECK(d.max_iterations == 100 && d.relative_tolerance == 1e-15 && d.max_trace_entries == 1000000);
  datamunge_algorithms_NthRootRun r;
  CHECK_OK(datamunge_algorithms_nth_root_run(27.0, 3, d, &r));
  CHECK_NEAR(r.value, 3.0, 1e-15);
  CHECK(r.converged && !r.log_seed && r.initial == 4.0); /* frexp(27) exponent 5 -> 2^2 */
  CHECK_OK(datamunge_algorithms_nth_root_run(1024.0, 10, d, &r));
  CHECK_NEAR(r.value, 2.0, 1e-15);
  CHECK_OK(datamunge_algorithms_nth_root_run(5.5, 1, d, &r));
  CHECK(r.value == 5.5 && r.identity_shortcut);
  CHECK_OK(datamunge_algorithms_nth_root_run(0.0, 4, d, &r));
  CHECK(r.value == 0 && r.zero_shortcut);
  CHECK_OK(datamunge_algorithms_nth_root_run(1e300, 100, d, &r));
  CHECK(r.log_seed && r.log_ratio_updates == r.updates);
  CHECK_NEAR(r.value, pow(10.0, 3.0), 1e-9);
  datamunge_algorithms_NthRootTrace t;
  CHECK_OK(datamunge_algorithms_nth_root_trace(50.0, 3, d, &t));
  CHECK(t.captured_entries == 4 + t.run.updates && t.steps[0].before == t.run.initial);
  CHECK_NEAR(t.run.value, cbrt(50.0), 1e-14);
  datamunge_algorithms_NthRootTrace_free(&t);
  datamunge_algorithms_NthRootOptions small = d;
  small.max_trace_entries = 5;
  CHECK_STATUS(datamunge_algorithms_nth_root_trace(50.0, 3, small, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "nth root: capture quota");
  small.max_trace_entries = 3;
  CHECK_STATUS(datamunge_algorithms_nth_root_trace(50.0, 3, small, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "nth root: capture base");
  CHECK_STATUS(datamunge_algorithms_nth_root_run(-1.0, 3, d, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nth root: complete finite nonnegative/positive controls required");
  CHECK_STATUS(datamunge_algorithms_nth_root_run(2.0, 0, d, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
