/** @file fuzzy_c_means_test.c
 *  @brief C tests for datamunge/algorithms/fuzzy_c_means.h. */
#include <datamunge/algorithms/fuzzy_c_means.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* Two 1-D clusters around 0 and 10. */
  const double pts[6] = {-0.5, 0.0, 0.5, 9.5, 10.0, 10.5};
  const double* rows[6];
  size_t widths[6];
  for (int i = 0; i < 6; ++i) {
    rows[i] = &pts[i];
    widths[i] = 1;
  }
  datamunge_algorithms_FuzzyCMeansRows data = {rows, widths, 6};
  datamunge_algorithms_FuzzyCMeansRun run;
  CHECK_OK(datamunge_algorithms_fuzzy_c_means_work(data, 2, 2.0, 100, 1e-9, 7, &run));
  const double lo = fmin(run.result.centers[0], run.result.centers[1]);
  const double hi = fmax(run.result.centers[0], run.result.centers[1]);
  CHECK(fabs(lo) < 0.05 && fabs(hi - 10) < 0.05 && run.stopped_by_tolerance);
  CHECK(run.work.initial_draws == 12 && run.work.final_objective_pairs == 12);
  int sums = 1;
  for (int i = 0; i < 6; ++i) sums &= fabs(run.result.membership[2 * i] + run.result.membership[2 * i + 1] - 1) < 1e-12;
  CHECK(sums);

  /* Membership query and objective at the fitted centers agree with the fit. */
  const double* crow[2] = {&run.result.centers[0], &run.result.centers[1]};
  const size_t cw[2] = {1, 1};
  datamunge_algorithms_FuzzyCMeansRows centers = {crow, cw, 2};
  double* u = NULL;
  size_t r = 0, c = 0;
  CHECK_OK(datamunge_algorithms_fuzzy_c_means_membership(data, centers, 2.0, &u, &r, &c));
  CHECK(r == 6 && c == 2);
  const double* urow[6];
  size_t uw[6];
  for (int i = 0; i < 6; ++i) {
    urow[i] = u + 2 * i;
    uw[i] = 2;
  }
  datamunge_algorithms_FuzzyCMeansRows ur = {urow, uw, 6};
  double J = 0;
  CHECK_OK(datamunge_algorithms_fuzzy_c_means_objective(data, centers, ur, 2.0, &J));
  CHECK(J > 0 && fabs(J - run.result.objective) < 1e-6);
  datamunge_algorithms_FuzzyCMeansPartition p;
  CHECK_OK(datamunge_algorithms_fuzzy_c_means_partition(ur, &p));
  CHECK(p.coefficient > 0.9 && p.coefficient <= 1 && p.entropy_nats >= 0);
  datamunge_free(u);
  datamunge_algorithms_FuzzyCMeansRun_free(&run);

  /* Trace from a supplied start: frames, initial objective, no draws. */
  const double start[12] = {1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1};
  for (int i = 0; i < 6; ++i) urow[i] = start + 2 * i;
  datamunge_algorithms_FuzzyCMeansTrace t;
  CHECK_OK(datamunge_algorithms_fuzzy_c_means_trace_from(data, ur, 2.0, 5, 0, 0, &t));
  CHECK(t.frame_count == 5 && !t.run.stopped_by_tolerance && t.run.work.initial_draws == 0);
  CHECK(t.frames[0].centers[0] == 0 && t.frames[0].centers[1] == 10 && t.frames[0].denominators[0] == 3);
  CHECK(t.initial_objective > 0 && t.frames[4].iteration == 4 && t.frames[0].objective_before == t.initial_objective);
  datamunge_algorithms_FuzzyCMeansTrace_free(&t);

  /* Underflow of a cluster with only tiny memberships. */
  const double tiny[6] = {1e-200, 1, 1e-200, 1, 1e-200, 1};
  for (int i = 0; i < 3; ++i) urow[i] = tiny + 2 * i;
  datamunge_algorithms_FuzzyCMeansRows ut = {urow, uw, 3};
  datamunge_algorithms_FuzzyCMeansRows d3 = {rows, widths, 3};
  CHECK_STATUS(datamunge_algorithms_fuzzy_c_means_trace_from(d3, ut, 40, 3, 0, 0, &t), DATAMUNGE_UNDERFLOW_ERROR);
  CHECK_STR(datamunge_last_error(), "FCM all positive cluster weights underflow");

  /* Validation. */
  CHECK_STATUS(datamunge_algorithms_fuzzy_c_means_work(data, 7, 2.0, 10, 0, 1, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FCM needs 0<c<=n");
  CHECK_STATUS(datamunge_algorithms_fuzzy_c_means_work(data, 2, 1.0, 10, 0, 1, &run), DATAMUNGE_INVALID_ARGUMENT);
  widths[3] = 2;
  CHECK_STATUS(datamunge_algorithms_fuzzy_c_means_work(data, 2, 2.0, 10, 0, 1, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FCM ragged matrix");
  size_t entries = 0;
  CHECK_OK(datamunge_algorithms_fuzzy_c_means_trace_entries(6, 1, 2, 100, &entries));
  CHECK(entries == (12 + 2 + 6 + 12 + 2) + 100 * (1 + 6 + 12 + 4 + 24));
  CHECK_STATUS(datamunge_algorithms_fuzzy_c_means_trace(data, 2, 2.0, 100, 0, 1, 50, &t), DATAMUNGE_INVALID_ARGUMENT);

  double ex[DATAMUNGE_ALGORITHMS_FUZZY_C_MEANS_EXAMPLE_POINTS];
  datamunge_algorithms_fuzzy_c_means_example_data(ex);
  double m0 = 0, m1 = 0;
  for (int i = 0; i < 80; ++i) {
    m0 += ex[i] / 80;
    m1 += ex[80 + i] / 80;
  }
  CHECK(fabs(m0) < 1 && fabs(m1 - 10) < 1);
  return check_finish();
}
