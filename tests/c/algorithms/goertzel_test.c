/** @file goertzel_test.c
 *  @brief C tests for datamunge/algorithms/goertzel.h. */
#include <datamunge/algorithms/goertzel.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const double x[4] = {1, 0, -1, 0}; /* cosine at bin 1 of 4 */
  datamunge_algorithms_GoertzelRun r;
  CHECK_OK(datamunge_algorithms_goertzel_bin_run(x, 4, 1, &r));
  CHECK(r.bin_indexed && r.has_coefficient && fabs(r.power - 4) < 1e-12 && r.sample_updates == 4);
  CHECK_OK(datamunge_algorithms_goertzel_bin_run(x, 4, 0, &r));
  CHECK(fabs(r.power) < 1e-12);
  CHECK_OK(datamunge_algorithms_goertzel_run(x, 4, 2000, 8000, DATAMUNGE_ALGORITHMS_GOERTZEL_LEGACY_BIN, &r));
  CHECK(r.selected_bin == 1 && fabs(r.power - 4) < 1e-12);
  CHECK_OK(datamunge_algorithms_goertzel_run(NULL, 0, 2000, 8000, DATAMUNGE_ALGORITHMS_GOERTZEL_UNROUNDED, &r));
  CHECK(!r.has_coefficient && r.power == 0);
  CHECK_STATUS(datamunge_algorithms_goertzel_run(x, 4, 1, 0, DATAMUNGE_ALGORITHMS_GOERTZEL_LEGACY_BIN, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "signal: finite positive sample rate required");
  CHECK_STATUS(datamunge_algorithms_goertzel_run(x, 4, 1e308, 1e-10, DATAMUNGE_ALGORITHMS_GOERTZEL_LEGACY_BIN, &r),
               DATAMUNGE_OVERFLOW);

  datamunge_algorithms_GoertzelTrace t;
  CHECK_OK(datamunge_algorithms_goertzel_bin_trace(x, 4, 1, 0, &t));
  CHECK(t.event_count == 6 && t.events[0].kind == DATAMUNGE_ALGORITHMS_GOERTZEL_INITIAL);
  CHECK(t.events[5].kind == DATAMUNGE_ALGORITHMS_GOERTZEL_STOP && t.events[5].value == t.run.power && t.events[1].value == 1);
  datamunge_algorithms_GoertzelTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_goertzel_bin_trace(x, 4, 1, 5, &t), DATAMUNGE_LENGTH_ERROR);

  double* s = NULL;
  const datamunge_algorithms_Sinusoid tone = {1000, 2, 0};
  CHECK_OK(datamunge_algorithms_sinusoid_signal(8, 8000, &tone, 1, 0, &s));
  CHECK(s[0] == 0 && fabs(s[2] - 2) < 1e-12);
  datamunge_free(s);
  CHECK_STATUS(datamunge_algorithms_sinusoid_signal(8, 8000, &tone, 1, 7, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_dtmf_signal('x', 8, 8000, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DTMF: expected one of 0123456789*#ABCD");

  CHECK_OK(datamunge_algorithms_dtmf_signal('9', 205, 8000, 0, &s));
  datamunge_algorithms_DtmfPeaks p;
  CHECK_OK(datamunge_algorithms_dtmf_peaks(s, 205, 8000, DATAMUNGE_ALGORITHMS_GOERTZEL_UNROUNDED, &p));
  CHECK(p.candidate == '9' && p.row == 2 && p.column == 2 && p.sample_updates == 8 * 205);
  datamunge_free(s);
  return check_finish();
}
