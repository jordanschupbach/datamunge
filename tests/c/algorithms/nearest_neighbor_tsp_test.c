/* C tests for datamunge/algorithms/nearest_neighbor_tsp.h. */
#include <datamunge/algorithms/nearest_neighbor_tsp.h>
#include <datamunge/base/alloc.h>

#include <float.h>

#include "../check.h"

int main(void) {
  const double r0[] = {0, 1, 2}, r1[] = {1, 0, 1}, r2[] = {2, 1, 0};
  const double* rows[] = {r0, r1, r2};
  const size_t widths[] = {3, 3, 3};
  datamunge_algorithms_TourResult r;
  CHECK_OK(datamunge_algorithms_nearest_neighbor_tsp(rows, widths, 3, 0, &r));
  CHECK(r.tour_size == 4 && r.tour[0] == 0 && r.tour[1] == 1 && r.tour[2] == 2 && r.tour[3] == 0 && r.cost == 4);
  datamunge_algorithms_TourResult_free(&r);
  CHECK(r.tour == NULL);
  CHECK_OK(datamunge_algorithms_nearest_neighbor_tsp(NULL, NULL, 0, 99, &r));
  CHECK(r.tour_size == 0 && r.cost == 0);

  datamunge_algorithms_NearestTSPAnalysis a;
  CHECK_OK(datamunge_algorithms_nearest_neighbor_tsp_analyze(rows, widths, 3, 0, &a));
  CHECK(a.result.cost == 4 && a.candidate_checks == 6 && a.distance_comparisons == 1 && a.edges_summed == 3);
  datamunge_algorithms_TourResult_free(&a.result);

  datamunge_algorithms_NearestTSPTrace t;
  CHECK_OK(datamunge_algorithms_nearest_neighbor_tsp_trace(rows, widths, 3, 0, 1000000, &t));
  CHECK(t.captured_entries == 25 && t.input_size == 3 && t.input[5] == 1);
  CHECK(t.trial_count == 3 && t.trials[0].candidate == 1 && t.trials[0].first && !t.trials[1].improved);
  CHECK(t.choice_count == 2 && t.choices[0].to == 1 && t.choices[0].trial_count == 2 && t.choices[1].first_trial == 2);
  CHECK(t.edge_count == 3 && t.edges[2].cumulative == 4 && t.edges[2].to == 0);
  datamunge_algorithms_NearestTSPTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_tsp_trace(rows, widths, 3, 0, 24, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "nearest TSP: capture quota exceeded");
  CHECK(t.trials == NULL && t.captured_entries == 0);

  double adv[9];
  CHECK_OK(datamunge_algorithms_nearest_neighbor_tsp_adversary(100, adv));
  const double* arows[] = {adv, adv + 3, adv + 6};
  CHECK_OK(datamunge_algorithms_nearest_neighbor_tsp(arows, widths, 3, 0, &r));
  CHECK(r.cost == 102);
  datamunge_algorithms_TourResult_free(&r);
  CHECK_OK(datamunge_algorithms_enumerate_tsp(arows, widths, 3, 0, 10, &r));
  CHECK(r.cost == 4 && r.tour[1] == 2 && r.tour[2] == 1);
  datamunge_algorithms_TourResult_free(&r);
  CHECK_STATUS(datamunge_algorithms_enumerate_tsp(arows, widths, 3, 0, 2, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "enumerate_tsp: vertex cap exceeded");
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_tsp_adversary(1.5, adv), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nearest_neighbor_tsp_adversary: finite M>=2 required");

  double xy[12];
  datamunge_algorithms_nearest_neighbor_tsp_demo_points(xy);
  CHECK(xy[2] == 4 && xy[5] == 3 && xy[11] == 2);

  const size_t ragged[] = {3, 2, 3};
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_tsp(rows, ragged, 3, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nearest TSP: square matrix required");
  const double neg[] = {0, -1, 0, 0};
  const double* nrows[] = {neg, neg + 2};
  const size_t w2[] = {2, 2};
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_tsp(nrows, w2, 2, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nearest TSP: finite nonnegative distances required");
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_tsp(rows, widths, 3, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nearest TSP: invalid start");
  const double big[] = {0, DBL_MAX, DBL_MAX, 0};
  const double* brows[] = {big, big + 2};
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_tsp(brows, w2, 2, 0, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "nearest TSP: nonfinite accumulated cost");
  CHECK_STATUS(datamunge_algorithms_enumerate_tsp(brows, w2, 2, 0, 0, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "enumerate_tsp: every tour sum overflowed");
  return check_finish();
}
