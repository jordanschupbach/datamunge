/* C tests for datamunge/algorithms/chudnovsky.h. */
#include "../check.h"

#include <datamunge/algorithms/chudnovsky.h>
#include <math.h>

int main(void) {
  const double pi = 3.14159265358979323846;
  double v = 0;
  CHECK_OK(datamunge_algorithms_chudnovsky_pi(1, &v));
  CHECK_NEAR(v, pi, 1e-13);
  CHECK_OK(datamunge_algorithms_chudnovsky_pi(3, &v));
  CHECK_NEAR(v, pi, 1e-15);
  CHECK_STATUS(datamunge_algorithms_chudnovsky_pi(0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "chudnovsky_pi: terms must be positive");
  CHECK_NEAR(datamunge_algorithms_chudnovsky_digits_per_term(), 14.18164746, 1e-7);
  CHECK_OK(datamunge_algorithms_chudnovsky_term_ratio(0, &v));
  CHECK(v < 0 && fabs(v) < 1e-13);
  CHECK_STATUS(datamunge_algorithms_chudnovsky_term_ratio(-1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "chudnovsky: ratio index must be nonnegative");
  double b1 = 0, b2 = 0;
  CHECK_OK(datamunge_algorithms_chudnovsky_log10_truncation_bound(1, &b1));
  CHECK_OK(datamunge_algorithms_chudnovsky_log10_truncation_bound(2, &b2));
  CHECK_NEAR(b1 - b2, datamunge_algorithms_chudnovsky_digits_per_term(), 1e-9);
  CHECK(b1 < -13);
  CHECK_STATUS(datamunge_algorithms_chudnovsky_log10_truncation_bound(0, &b1), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_ChudnovskyTrace t;
  CHECK_OK(datamunge_algorithms_chudnovsky_pi_trace(4, &t));
  CHECK(t.terms_requested == 4 && t.terms_evaluated == 4 && t.step_count == 4 && t.ratio_evaluations == 3);
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_CHUDNOVSKY_REQUESTED_TERMS);
  CHECK(t.steps[0].term == 13591409 && t.steps[0].sum_changed && t.steps[3].estimate == t.value);
  CHECK(t.first_unchanged_index == 2 || t.first_unchanged_index == 3);
  datamunge_algorithms_ChudnovskyTrace_free(&t);
  CHECK_OK(datamunge_algorithms_chudnovsky_pi_trace(1000000, &t));
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_CHUDNOVSKY_TERM_UNDERFLOW && t.steps[t.step_count - 1].term == 0);
  CHECK((size_t)t.terms_evaluated == t.step_count && t.step_count < 100);
  datamunge_algorithms_ChudnovskyTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_chudnovsky_pi_trace(-3, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(t.steps == NULL);
  return check_finish();
}
