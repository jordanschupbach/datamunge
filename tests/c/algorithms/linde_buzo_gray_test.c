/* C tests for datamunge/algorithms/linde_buzo_gray.h. */
#include "../check.h"

#include <datamunge/algorithms/linde_buzo_gray.h>
#include <math.h>

int main(void) {
  /* Two tight one-dimensional groups. */
  const double x[6] = {1, 1.1, 0.9, 10, 10.1, 9.9};
  datamunge_algorithms_LBGAnalysis a;
  CHECK_OK(datamunge_algorithms_linde_buzo_gray_analyze(x, 6, 1, 2, .01, 100, 1e-6, &a));
  CHECK(a.rounded_size == 2 && a.requested_size == 2 && a.result.codewords == 2 && a.result.history_count == 2);
  CHECK(fabs(a.result.codebook[0] - 1) < 1e-12 && fabs(a.result.codebook[1] - 10) < 1e-12);
  CHECK(a.result.assignment[0] == 0 && a.result.assignment[5] == 1);
  CHECK(a.result.distortion < a.result.distortion_history[0] && a.work.lloyd_iterations > 0);
  datamunge_algorithms_LBGAnalysis_free(&a);

  CHECK_OK(datamunge_algorithms_linde_buzo_gray_analyze(x, 6, 1, 3, .01, 100, 1e-6, &a));
  CHECK(a.rounded_size == 4 && a.result.codewords == 4);
  datamunge_algorithms_LBGAnalysis_free(&a);
  CHECK_OK(datamunge_algorithms_linde_buzo_gray_analyze(x, 6, 1, 0, .01, 100, 1e-6, &a));
  CHECK(a.rounded_size == 0 && a.result.codewords == 0 && a.result.codebook == NULL);
  datamunge_algorithms_LBGAnalysis_free(&a);
  CHECK_STATUS(datamunge_algorithms_linde_buzo_gray_analyze(x, 6, 1, 2, -1, 100, 1e-6, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LBG split/iteration/tolerance contract");
  const double bad[2] = {1, NAN};
  CHECK_STATUS(datamunge_algorithms_linde_buzo_gray_analyze(bad, 2, 1, 2, .01, 100, 1e-6, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LBG finite data");

  datamunge_algorithms_LBGTrace t;
  CHECK_OK(datamunge_algorithms_linde_buzo_gray_trace(x, 6, 1, 2, .01, 100, 1e-6, 0, &t));
  CHECK(t.rows == 6 && t.stage_count == 2 && t.stages[1].size == 2 && t.iteration_count >= 2);
  CHECK(t.stages[0].initial[0] == t.stages[0].final_codebook[0]);
  CHECK(t.iterations[0].counts[0] == 6);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_LBGTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_linde_buzo_gray_trace(x, 6, 1, 2, .01, 100, 1e-6, exact - 1, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LBG actual capture quota");

  datamunge_algorithms_LBGQuantization q;
  const double cb[2] = {0, 9};
  CHECK_OK(datamunge_algorithms_lbg_quantize(x, 6, 1, cb, 2, 1, &q));
  CHECK(q.point_count == 6 && q.assignment[0] == 0 && q.assignment[3] == 1 && q.work.distance_evaluations == 12);
  datamunge_algorithms_LBGQuantization_free(&q);
  CHECK_STATUS(datamunge_algorithms_lbg_quantize(x, 6, 1, cb, 1, 2, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LBG matched nonempty codebook required");

  static double mix[1200];
  CHECK_OK(datamunge_algorithms_lbg_demo_mixture(mix));
  double mean = 0;
  for (int i = 0; i < 120; ++i) mean += mix[2 * i];
  CHECK(fabs(mean / 120) < 0.2);
  return check_finish();
}
