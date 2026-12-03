/** @file optics_test.c
 *  @brief The C OPTICS ordering: two groups, traces, widened distances, extraction, summary and profile. */
#include <datamunge/algorithms/optics.h>
#include <datamunge/base/alloc.h>

#include <math.h>

#include "../check.h"

int main(void) {
  /* Two tight pairs far apart plus one isolated point. */
  const double pts[10] = {0, 0, 0, 1, 10, 10, 10, 11, 50, 50};
  datamunge_algorithms_OpticsRun r;
  CHECK_OK(datamunge_algorithms_optics_run(pts, 5, 2, 2, 2, 1, 1000000, &r));
  CHECK(r.n == 5 && r.ordering[0] == 0 && r.ordering[1] == 1 && r.ordering[2] == 2 && r.ordering[4] == 4);
  CHECK(r.core_distance[0] == 1 && r.reachability[1] == 1 && isinf(r.reachability[0]) && isinf(r.core_distance[4]));
  CHECK(r.work.neighborhood_queries == 5 && r.work.distance_calls == 25 && r.work.coordinate_differences == 50);
  CHECK(r.visits_size == 5 && r.visits[0].region_start && !r.visits[1].region_start && r.neighborhoods_size == 5);
  CHECK(r.selections_size == 2 && r.selections[0].point == 1 && r.updates_size == r.work.update_candidates);
  CHECK(r.captured_entries == 2 + 10 + 15 + (1 + 4) * 4 + (1 + 2) + r.updates_size + 3 * 2 + 5);

  int labels[5];
  CHECK_OK(datamunge_algorithms_optics_extract_dbscan(r.ordering, 5, r.reachability, 5, r.core_distance, 5, 1.5, labels));
  CHECK(labels[0] == 0 && labels[1] == 0 && labels[2] == 1 && labels[3] == 1 && labels[4] == -1);
  size_t* sizes = NULL;
  size_t clusters = 0, noise = 0;
  CHECK_OK(datamunge_algorithms_optics_cluster_summary(labels, 5, &sizes, &clusters, &noise));
  CHECK(clusters == 2 && sizes[0] == 2 && sizes[1] == 2 && noise == 1);
  datamunge_free(sizes);
  double position[5], displayed[5], height = 0;
  char undefined[5];
  CHECK_OK(datamunge_algorithms_optics_reachability_profile(r.ordering, 5, r.reachability, 5, r.core_distance, 5, 0,
                                                            position, displayed, undefined, &height));
  CHECK(height == 1.15 && undefined[0] && !undefined[1] && displayed[0] == 1.15 && position[4] == 4);
  CHECK_STATUS(datamunge_algorithms_optics_check_cut(r.eps, r.min_pts, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_optics_check_cut(r.eps, r.min_pts, 2));
  datamunge_algorithms_OpticsRun_free(&r);
  datamunge_algorithms_OpticsRun_free(NULL);

  const int bad[3] = {0, 2, -1};
  CHECK_STATUS(datamunge_algorithms_optics_cluster_summary(bad, 3, &sizes, &clusters, &noise), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "OPTICS summary: no missing cluster IDs allowed");

  const double wide[4] = {1e200, 0, 0, 0};
  CHECK_OK(datamunge_algorithms_optics_run(wide, 2, 2, 1.5e200, 2, 0, 0, &r));
  CHECK(r.work.widened_distances == 2 && r.core_distance[0] == 1e200 && r.neighborhoods == NULL);
  datamunge_algorithms_OpticsRun_free(&r);
  double dist = 0;
  const double far1[1] = {1.7e308}, far2[1] = {-1.7e308};
  CHECK_STATUS(datamunge_algorithms_optics_euclidean(far1, far2, 1, &dist), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "OPTICS: finite double distance required");

  static double demo[264];
  CHECK_OK(datamunge_algorithms_optics_demo_data(demo));
  CHECK(fabs(demo[0]) < 1.5 && demo[263] >= -2 && demo[263] < 10);
  CHECK_STATUS(datamunge_algorithms_optics_run(pts, 5, 2, 2, 2, 1, 20, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "OPTICS: actual capture quota");
  CHECK_STATUS(datamunge_algorithms_optics_run(pts, 5, 2, -1, 2, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
