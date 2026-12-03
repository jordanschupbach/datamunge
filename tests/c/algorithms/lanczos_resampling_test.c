/** @file lanczos_resampling_test.c
 *  @brief C tests for Lanczos resampling. */
#include <datamunge/algorithms/lanczos_resampling.h>
#include <math.h>
#include "../check.h"

static const double PI = 3.14159265358979323846;

int main(void) {
  double w;
  CHECK_OK(datamunge_algorithms_lanczos_kernel_weight(0.0, 3, &w));
  CHECK(w == 1.0);
  CHECK_OK(datamunge_algorithms_lanczos_kernel_weight(2.0, 3, &w));
  CHECK(w == 0.0);
  CHECK_OK(datamunge_algorithms_lanczos_kernel_weight(3.0, 3, &w));
  CHECK(w == 0.0);
  CHECK_OK(datamunge_algorithms_lanczos_kernel_weight(0.5, 2, &w));
  CHECK_NEAR(w, (sin(PI * 0.5) / (PI * 0.5)) * (sin(PI * 0.25) / (PI * 0.25)), 1e-15);
  CHECK_STATUS(datamunge_algorithms_lanczos_kernel_weight(NAN, 3, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lanczos kernel finite distance/positive lobes");

  const double s[] = {1, 2, 3, 4, 5};
  const double ps[] = {0, 2, 4};
  double out[3];
  CHECK_OK(datamunge_algorithms_lanczos_resample(s, 5, ps, 3, 3, out));
  CHECK(out[0] == 1.0 && out[1] == 3.0 && out[2] == 5.0); /* integer positions reproduce samples */

  datamunge_algorithms_LanczosResampleAnalysis a;
  CHECK_OK(datamunge_algorithms_lanczos_resample_analyze(s, 5, -7.0, 2, false, &a));
  CHECK(a.effective_position == 0.0 && a.value == 1.0 && a.work.taps == 4 && a.work.clamped_taps == 1);
  CHECK_OK(datamunge_algorithms_lanczos_resample_analyze(s, 5, 2.5, 2, true, &a));
  CHECK_NEAR(a.value, 3.5, 1e-12);
  CHECK(a.normalized && a.value == a.raw_sum / a.weight_sum);

  datamunge_algorithms_LanczosResampleTrace t;
  CHECK_OK(datamunge_algorithms_lanczos_resample_trace(s, 5, 1.5, 2, false, 1000000, &t));
  CHECK(t.tap_count == 4 && t.captured_entries == 9 && t.taps[0].virtual_index == 0 && t.taps[3].virtual_index == 3);
  CHECK(t.taps[3].sum_after == t.analysis.raw_sum);
  datamunge_algorithms_LanczosResampleTrace_free(&t);
  CHECK(t.taps == NULL);
  CHECK_STATUS(datamunge_algorithms_lanczos_resample_trace(s, 5, 1.5, 2, false, 8, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Lanczos resampling trace quota");

  const double z[] = {0, 0};
  CHECK_STATUS(datamunge_algorithms_lanczos_resample_analyze(z, 1, 0.0, 1, true, &a), DATAMUNGE_OK);
  CHECK_STATUS(datamunge_algorithms_lanczos_resample_analyze(s, 5, 2.0, -1, true, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lanczos resampling samples/lobes");
  CHECK_STATUS(datamunge_algorithms_lanczos_resample_analyze(s, 5, INFINITY, 2, true, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lanczos resampling finite query");
  const double big[] = {1.7e308, 1.7e308, 1.7e308, 1.7e308};
  CHECK_STATUS(datamunge_algorithms_lanczos_resample_analyze(big, 4, 1.5, 2, false, &a), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Lanczos resampling nonfinite arithmetic");
  datamunge_algorithms_LanczosResampleTrace_free(NULL);
  return check_finish();
}
