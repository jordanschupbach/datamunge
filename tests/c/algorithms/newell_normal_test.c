/** @file newell_normal_test.c
 *  @brief C tests for Newell's polygon normal. */
#include <datamunge/algorithms/newell_normal.h>

#include "../check.h"

int main(void) {
  const double square[12] = {0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0};
  datamunge_algorithms_NewellAnalysis a;
  double dist[4];
  CHECK_OK(datamunge_algorithms_newell_analyze(square, 4, 0, NULL, dist, NULL, NULL, &a));
  CHECK(a.raw[0] == 0 && a.raw[1] == 0 && a.raw[2] == 8);
  CHECK(a.unit[2] == 1 && a.vector_area == 4 && a.has_direction && a.edges == 4);
  CHECK(a.max_plane_distance == 0 && dist[3] == 0);
  CHECK((double)a.plane_origin[0] == 1 && (double)a.plane_origin[1] == 1);

  datamunge_algorithms_NewellEdge edges[4];
  long double origin[3];
  size_t captured = 0;
  const double shifted[12] = {5, 5, 5, 7, 5, 5, 7, 7, 5, 5, 7, 5};
  CHECK_OK(datamunge_algorithms_newell_analyze(shifted, 4, 0, edges, NULL, origin, &captured, &a));
  CHECK(captured == 23 && (double)origin[0] == 5);
  CHECK((double)edges[1].from[0] == 2 && edges[3].next == 0 && (double)edges[3].sum_after[2] == 8);
  CHECK_STATUS(datamunge_algorithms_newell_analyze(shifted, 4, 22, edges, NULL, origin, &captured, &a),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Newell: complete capture policy");

  /* collinear: no direction */
  const double line[9] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
  CHECK_OK(datamunge_algorithms_newell_analyze(line, 3, 0, NULL, dist, NULL, NULL, &a));
  CHECK(!a.has_direction && a.unit[0] == 0 && a.vector_area == 0);
  CHECK_OK(datamunge_algorithms_newell_analyze(NULL, 0, 0, NULL, NULL, NULL, NULL, &a));
  CHECK(a.edges == 0);

  const double bad[3] = {0, NAN, 0};
  CHECK_STATUS(datamunge_algorithms_newell_analyze(bad, 1, 0, NULL, NULL, NULL, NULL, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Newell: finite complete coordinates required");

  CHECK(datamunge_algorithms_newell_demo_count() == 4);
  const char* name;
  double c[12];
  size_t n;
  CHECK_OK(datamunge_algorithms_newell_demo_polygon(1, &name, c, &n));
  CHECK_STR(name, "original triangle");
  CHECK(n == 3 && c[5] == 1);
  CHECK_STATUS(datamunge_algorithms_newell_demo_polygon(4, &name, c, &n), DATAMUNGE_OUT_OF_RANGE);
  return check_finish();
}
