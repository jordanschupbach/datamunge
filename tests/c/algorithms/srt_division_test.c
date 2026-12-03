/* C tests for datamunge/algorithms/srt_division.h */
#include <datamunge/algorithms/srt_division.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SRTRun r;
  CHECK_OK(datamunge_algorithms_srt_division_run(.5, 1., 4, NULL, &r));
  CHECK(r.digit_count == 4 && r.digits[0] == 1 && r.digits[1] == 0 && r.digits[3] == 0);
  CHECK(r.value == 0.5);
  CHECK(r.step_count == 0 && r.steps == NULL);
  CHECK(r.counts[0] == 0 && r.counts[1] == 3 && r.counts[2] == 1);
  CHECK(r.normalized_divisor == 0.5 && r.normalization_exponent == -1);
  CHECK(r.nominal_tail_bound == 1.0 / 16);
  datamunge_algorithms_SRTRun_free(&r);
  CHECK(r.digits == NULL);

  /* 1/3 converges to 53-bit accuracy. */
  CHECK_OK(datamunge_algorithms_srt_division_trace(1., 3., 53, NULL, &r));
  CHECK_NEAR(r.value, 1.0 / 3.0, 1e-15);
  CHECK(r.step_count == 53 && r.steps[52].value == r.value && r.steps[0].index == 0);
  double v = 0;
  CHECK_OK(datamunge_algorithms_srt_digits_to_value(r.digits, r.digit_count, &v));
  CHECK(v == r.value);
  datamunge_algorithms_SRTRun_free(&r);
  datamunge_algorithms_SRTRun_free(NULL);

  int d[3] = {1, 0, 0};
  CHECK_OK(datamunge_algorithms_srt_digits_to_value(d, 3, &v));
  CHECK(v == 0.5);
  d[1] = 2;
  CHECK_STATUS(datamunge_algorithms_srt_digits_to_value(d, 3, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SRT: redundant digit");
  CHECK_STATUS(datamunge_algorithms_srt_digits_to_value(d, 4097, &v), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SRT: digit policy");

  CHECK_STATUS(datamunge_algorithms_srt_division_run(1., 1., 4, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SRT: proper fraction/count");
  CHECK_STATUS(datamunge_algorithms_srt_division_run(.5, 1., -1, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_srt_division_run(.5, 1., 4097, NULL, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SRT: complete digit/history geometry");
  datamunge_algorithms_SRTOptions o = datamunge_algorithms_SRTOptions_default();
  CHECK(o.max_bits == 4096 && o.max_records == 1000000);
  o.max_records = 2;
  CHECK_OK(datamunge_algorithms_srt_division_run(.5, 1., 3, &o, &r));
  datamunge_algorithms_SRTRun_free(&r);
  CHECK_STATUS(datamunge_algorithms_srt_division_trace(.5, 1., 3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
