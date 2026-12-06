/** @file closest_pair_test.c
 *  @brief Exercise native geometry, caps, range handling and seeded cloud parity. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/closest_pair.h>
#include <float.h>

/** @brief Check the record stride, ordering, coordinate copies and observed counters. */
static void check_trace(void) {
  struct {
    datamunge_geometry_Point2D point;
    double unrelated;
  } records[] = {{{0, 0}, 7}, {{3, 4}, 9}, {{0, 1}, 13}, {{0.25, 1}, 19}};
  datamunge_geometry_ClosestPairPoints points = {records, 4, sizeof records[0]};
  datamunge_geometry_ClosestPairTrace trace = {0};
  CHECK_OK(datamunge_geometry_closest_pair_trace(points, NULL, &trace));
  CHECK(trace.result.first == 2 && trace.result.second == 3 && trace.result.distance == 0.25L);
  records[2].point.x = 91.0;
  CHECK(trace.result.a.x == 0.0 && trace.result.a.y == 1.0);
  CHECK(trace.work.validated_points == 4 && trace.work.pair_visits == 6);
  CHECK(trace.work.distance_evaluations == 6 && trace.work.improvements == 3 && trace.work.zero_pairs == 0);
  if (trace.work.improvements == 3) {
    CHECK(trace.improvements[0].comparison == 1 && trace.improvements[0].distance == 5.0L);
    CHECK(trace.improvements[1].comparison == 2 && trace.improvements[1].distance == 1.0L);
    CHECK(trace.improvements[2].comparison == 6 && trace.improvements[2].distance == 0.25L);
  }
  datamunge_geometry_ClosestPairTrace_free(&trace);
  CHECK(trace.improvements == NULL && trace.work.improvements == 0);
}

/** @brief Check matrix-free trace growth, cap ordering, and no partial result on failure. */
static void check_contract(void) {
  datamunge_geometry_Point2D xy[25];
  xy[0] = (datamunge_geometry_Point2D){0, 0};
  for (size_t i = 1; i < 25; ++i) xy[i] = (datamunge_geometry_Point2D){(double)(25 - i), 0};
  const datamunge_geometry_ClosestPairPoints points = {xy, 25, sizeof xy[0]};
  datamunge_geometry_ClosestPairTrace trace = {0};
  const datamunge_geometry_ClosestPairOptions exact = {300, 24};
  CHECK_OK(datamunge_geometry_closest_pair_trace(points, &exact, &trace));
  CHECK(trace.work.pair_visits == 300 && trace.work.ties == 23 && trace.work.improvements == 24);
  if (trace.work.improvements == 24)
    CHECK(trace.improvements[23].comparison == 24 && trace.improvements[23].second == 24);
  datamunge_geometry_ClosestPairTrace_free(&trace);
  trace.result.first = 123;
  const datamunge_geometry_ClosestPairOptions short_trace = {300, 11};
  CHECK_STATUS(datamunge_geometry_closest_pair_trace(points, &short_trace, &trace), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "closest_pair: actual improvement-record cap exceeded");
  CHECK(trace.improvements == NULL && trace.result.first == 123 && trace.work.pair_visits == 0);
  datamunge_geometry_ClosestPairSelection selected;
  CHECK_OK(datamunge_geometry_closest_pair_indexed(points, &short_trace, &selected));
  CHECK(selected.first == 0 && selected.second == 24);
  const datamunge_geometry_ClosestPairOptions short_scan = {299, 0};
  CHECK_STATUS(datamunge_geometry_closest_pair_trace(points, &short_scan, &trace), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "closest_pair: complete pair-work cap exceeded");
  xy[24].x = NAN;
  CHECK_STATUS(datamunge_geometry_closest_pair_trace(points, &short_scan, &trace), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "closest_pair: nonfinite coordinate");

  const datamunge_geometry_Point2D duplicates[] = {{2, 3}, {2, 3}, {2, 3}};
  CHECK_OK(datamunge_geometry_closest_pair_trace(
      (datamunge_geometry_ClosestPairPoints){duplicates, 3, sizeof duplicates[0]}, NULL, &trace));
  CHECK(trace.result.first == 0 && trace.result.second == 1 && trace.result.distance == 0);
  CHECK(trace.work.zero_pairs == 3 && trace.work.ties == 2 && trace.work.improvements == 1);
  datamunge_geometry_ClosestPairTrace_free(&trace);
}

/** @brief Check widened arithmetic, legacy double overflow and nonzero subnormal distances. */
static void check_range(void) {
  const datamunge_geometry_Point2D huge[] = {{-DBL_MAX, 0}, {DBL_MAX, 0}};
  const datamunge_geometry_ClosestPairPoints wide = {huge, 2, sizeof huge[0]};
  datamunge_geometry_ClosestPairSelection selected;
  if (LDBL_MAX > DBL_MAX) {
    CHECK_OK(datamunge_geometry_closest_pair_indexed(wide, NULL, &selected));
    CHECK(selected.distance > DBL_MAX);
  } else {
    CHECK_STATUS(datamunge_geometry_closest_pair_indexed(wide, NULL, &selected), DATAMUNGE_OVERFLOW);
  }
  datamunge_geometry_ClosestPairResult result = {{0, 0}, {0, 0}, 12.0};
  CHECK_STATUS(datamunge_geometry_closest_pair(wide, &result), DATAMUNGE_OVERFLOW);
  CHECK(result.distance == 12.0);
  const double smallest = nextafter(0.0, 1.0);
  const datamunge_geometry_Point2D little[] = {{0, 0}, {smallest, 0}, {0, 10}};
  CHECK_OK(datamunge_geometry_closest_pair(
      (datamunge_geometry_ClosestPairPoints){little, 3, sizeof little[0]}, &result));
  CHECK(result.distance == smallest);
}

/** @brief Compare reference draws, finite half-open bounds and zero-count validation. */
static void check_sampling(void) {
  datamunge_geometry_Point2D* xy = NULL;
  CHECK_OK(datamunge_geometry_uniform_rectangle_points(2, 424242, 0, 10, 0, 10, &xy));
  if (xy) {
    CHECK(xy[0].x == 0x1.aedd8f14f7e34p+0 && xy[0].y == 0x1.2a851eadef47ap-2);
    CHECK(xy[1].x == 0x1.3e3b72c2cd8a8p+2 && xy[1].y == 0x1.6096e6ef0d9adp+2);
  }
  datamunge_free(xy);
  xy = NULL;
  const double next = nextafter(1.0, 2.0);
  CHECK_OK(datamunge_geometry_uniform_rectangle_points(32, 0, 1.0, next, -9.0, -2.0, &xy));
  if (xy)
    for (size_t i = 0; i < 32; ++i) CHECK(xy[i].x == 1.0 && xy[i].y >= -9.0 && xy[i].y < -2.0);
  CHECK_STATUS(datamunge_geometry_uniform_rectangle_points(0, 0, 1, 1, 0, 1, &xy), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_free(xy);
  CHECK_OK(datamunge_geometry_uniform_rectangle_points(0, 0, 0, 1, 0, 1, &xy));
  CHECK(xy == NULL);
}

int main(void) {
  check_trace();
  check_contract();
  check_range();
  check_sampling();
  return check_finish();
}
