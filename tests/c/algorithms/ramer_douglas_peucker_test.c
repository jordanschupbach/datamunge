/** @file ramer_douglas_peucker_test.c
 *  @brief C tests for RDP simplification (ramer_douglas_peucker.h). */
#include <datamunge/algorithms/ramer_douglas_peucker.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double d = -1;
  CHECK_OK(datamunge_algorithms_rdp_segment_distance(1, 1, 0, 0, 2, 0, &d));
  CHECK(d == 1.0);
  CHECK_OK(datamunge_algorithms_rdp_segment_distance(3, 0, 0, 0, 2, 0, &d)); /* clamped to endpoint */
  CHECK(d == 1.0);
  CHECK_OK(datamunge_algorithms_rdp_segment_distance(3, 4, 0, 0, 0, 0, &d));
  CHECK(d == 5.0);
  CHECK_STATUS(datamunge_algorithms_rdp_segment_distance(NAN, 0, 0, 0, 1, 1, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RDP: nonfinite coordinate");
  CHECK_STATUS(datamunge_algorithms_rdp_segment_distance(1.7e308, 0, -1.7e308, 0, -1.7e308, 0, &d),
               DATAMUNGE_OVERFLOW);

  const datamunge_algorithms_RDPOptions o = {0, 0, 0};
  datamunge_algorithms_RDPResult r;
  const double tri[] = {0, 0, 1, 1, 2, 0};
  CHECK_OK(datamunge_algorithms_ramer_douglas_peucker_run(tri, 3, 0.5, &o, true, &r));
  CHECK(r.count == 3 && r.indices[1] == 1 && r.points[2] == 1.0 && r.points[3] == 1.0);
  CHECK(r.step_count == 1 && r.steps[0].split && r.steps[0].farthest == 1 && r.distance_tests == 1);
  datamunge_algorithms_RDPResult_free(&r);

  /* A vertex overshooting the chord uses the finite-segment distance. */
  const double line[] = {0, 0, 2, 0, 1, 0};
  CHECK_OK(datamunge_algorithms_ramer_douglas_peucker_run(line, 3, 0.5, &o, false, &r));
  CHECK(r.count == 3 && r.max_segment_error == 0.0);
  datamunge_algorithms_RDPResult_free(&r);
  CHECK_OK(datamunge_algorithms_ramer_douglas_peucker_run(line, 3, 1.5, &o, false, &r));
  CHECK(r.count == 2 && r.indices[1] == 2 && r.max_segment_error == 1.0);
  datamunge_algorithms_RDPResult_free(&r);

  CHECK_OK(datamunge_algorithms_ramer_douglas_peucker_run(line, 0, 1, &o, false, &r));
  CHECK(r.count == 0 && r.points == NULL);
  CHECK_STATUS(datamunge_algorithms_ramer_douglas_peucker_run(line, 3, -1, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RDP: invalid tolerance");
  const datamunge_algorithms_RDPOptions hist = {0, 0, 1};
  double* wave = NULL;
  CHECK_OK(datamunge_algorithms_rdp_waveform(201, 0.05, 1000000, &wave));
  CHECK(wave[0] == 0.0 && wave[2] == 0.05 && wave[3] == sin(0.05) + 0.3 * sin(3.1 * 0.05));
  CHECK_STATUS(datamunge_algorithms_ramer_douglas_peucker_run(wave, 201, 0.0, &hist, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RDP: history policy");
  CHECK_OK(datamunge_algorithms_ramer_douglas_peucker_run(wave, 201, 0.05, &o, false, &r));
  CHECK(r.count > 2 && r.count < 201 && r.max_segment_error <= 0.05);
  datamunge_algorithms_RDPResult_free(&r);
  datamunge_free(wave);
  CHECK_STATUS(datamunge_algorithms_rdp_waveform(5, 0, 0, &wave), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_rdp_waveform(5, 1, 4, &wave), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "rdp_waveform: allocation policy");
  return check_finish();
}
