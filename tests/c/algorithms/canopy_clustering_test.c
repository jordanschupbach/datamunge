/* C tests for datamunge/algorithms/canopy_clustering.h. */
#include "../check.h"

#include <datamunge/algorithms/canopy_clustering.h>

int main(void) {
  const double x[4][1] = {{0}, {1}, {2}, {3}};
  const double* rows[4] = {x[0], x[1], x[2], x[3]};
  const size_t sizes[4] = {1, 1, 1, 1};
  datamunge_algorithms_CanopyTrace t;
  CHECK_OK(datamunge_algorithms_canopy_clustering(rows, sizes, 4, 2.5, 1.5, &t));
  CHECK(t.canopy_count == 2 && t.steps == NULL && t.visits == NULL);
  CHECK(t.canopies[0].center == 0 && t.canopies[0].member_count == 3 && t.canopies[0].members[2] == 2);
  CHECK(t.canopies[1].center == 2 && t.canopies[1].member_count == 4 && t.canopies[1].members[0] == 0);
  CHECK(t.distance_evaluations == 8 && t.total_memberships == 7);
  size_t centers[2];
  CHECK_OK(datamunge_algorithms_canopy_centers(4, t.canopies, t.canopy_count, centers));
  CHECK(centers[0] == 0 && centers[1] == 2);
  CHECK_STATUS(datamunge_algorithms_canopy_centers(2, t.canopies, t.canopy_count, centers), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "canopy_centers: invalid centre index");

  datamunge_algorithms_CanopyCoverage c;
  CHECK_OK(datamunge_algorithms_canopy_coverage(5, t.canopies, t.canopy_count, 0, &c));
  CHECK(c.point_count == 5 && c.uncovered_points == 1 && c.overlapping_points == 3 && c.total_memberships == 7);
  CHECK(c.point_canopy_offsets[2] - c.point_canopy_offsets[1] == 2);
  CHECK(c.pair_visits == 9 && c.shared_pair_count == 6);
  CHECK(c.shared_pairs[0] == 0 && c.shared_pairs[1] == 1 && c.shared_pairs[10] == 2 && c.shared_pairs[11] == 3);
  datamunge_algorithms_CanopyCoverage_free(&c);
  CHECK_STATUS(datamunge_algorithms_canopy_coverage(5, t.canopies, t.canopy_count, 4, &c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "canopy_coverage: pair budget exceeded");
  CHECK(c.shared_pairs == NULL);
  datamunge_algorithms_CanopyTrace_free(&t);

  CHECK_OK(datamunge_algorithms_canopy_clustering_trace(rows, sizes, 4, 2.5, 1.5, 0, &t));
  CHECK(t.step_count == 2 && t.visit_count == 8 && t.steps[0].newly_removed_count == 2 && t.steps[0].remaining_after == 2);
  CHECK(t.visits[1].member && t.visits[1].within_tight && t.visits[1].newly_removed);
  datamunge_algorithms_CanopyTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_canopy_clustering_trace(rows, sizes, 4, 2.5, 1.5, 5, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "canopy: distance budget exceeded");
  CHECK(t.canopies == NULL);

  CHECK_STATUS(datamunge_algorithms_canopy_clustering(rows, sizes, 4, 1, 2, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "canopy: invalid radii");
  const size_t ragged[4] = {1, 0, 1, 1};
  CHECK_STATUS(datamunge_algorithms_canopy_clustering(rows, ragged, 4, 2, 1, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "canopy: ragged points");
  CHECK_OK(datamunge_algorithms_canopy_clustering(NULL, NULL, 0, 2, 1, &t));
  CHECK(t.canopy_count == 0);
  datamunge_algorithms_CanopyTrace_free(&t);
  return check_finish();
}
