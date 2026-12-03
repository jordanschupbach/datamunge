/** @file polygon_triangulation_test.c
 *  @brief C tests for geometry/polygon_triangulation.h: ear clipping, trace and validation errors. */
#include "../check.h"

#include <datamunge/geometry/polygon_triangulation.h>
#include <math.h>

int main(void) {
  const datamunge_geometry_Point2D sq[4]    = {{0, 0}, {2, 0}, {2, 2}, {0, 2}};
  const datamunge_geometry_Point2D cw[4]    = {{0, 0}, {0, 2}, {2, 2}, {2, 0}};
  const datamunge_geometry_Point2D arrow[5] = {{0, 0}, {4, 0}, {4, 4}, {2, 1}, {0, 4}};
  const datamunge_geometry_Point2D bow[4]   = {{0, 0}, {2, 2}, {2, 0}, {0, 2}};
  const datamunge_geometry_Point2D dup[4]   = {{0, 0}, {1, 0}, {0, 0}, {0, 1}};
  const datamunge_geometry_Point2D line[3]  = {{0, 0}, {1, 0}, {2, 0}};
  const datamunge_geometry_Point2D nonf[3]  = {{0, 0}, {NAN, 0}, {0, 1}};
  datamunge_geometry_PolygonTriangulationOptions o = datamunge_geometry_PolygonTriangulationOptions_default();
  datamunge_geometry_PolygonTriangulationTrace   t;
  datamunge_geometry_Point2D                     p = {0.5, 0.5}, a = {0, 0}, b = {1, 0}, c = {0, 1}, q = {1, 1};

  CHECK(datamunge_geometry_point_in_triangle(p, a, b, c) == 1);
  CHECK(datamunge_geometry_point_in_triangle(q, a, b, c) == 0);
  CHECK(o.max_predicates == 1000000 && o.max_trace_entries == 1000000);

  CHECK_OK(datamunge_geometry_triangulate_polygon_run(sq, 4, NULL, 1, &t));
  CHECK(t.triangle_count == 2 && t.reversed == 0);
  CHECK(t.triangles[0].a == 3 && t.triangles[0].b == 0 && t.triangles[0].c == 1);
  CHECK(t.initial_ring_count == 4 && t.candidate_log_count == 1 && t.candidate_log[0].clipped == 1);
  CHECK(t.clip_count == 1 && t.clips[0].remaining_count == 3 && t.clips[0].remaining[0] == 1);
  datamunge_geometry_PolygonTriangulationTrace_free(&t);
  CHECK(t.triangles == NULL);

  CHECK_OK(datamunge_geometry_triangulate_polygon_run(cw, 4, NULL, 0, &t));
  CHECK(t.triangle_count == 2 && t.reversed == 1 && t.initial_ring == NULL);
  datamunge_geometry_PolygonTriangulationTrace_free(&t);

  /* Reflex vertex (2, 1): 3 faces, the vertex-0 ear is blocked or reflex candidates are skipped. */
  CHECK_OK(datamunge_geometry_triangulate_polygon_run(arrow, 5, NULL, 1, &t));
  CHECK(t.triangle_count == 3 && t.candidates >= 2 && t.orientations > 0);
  datamunge_geometry_PolygonTriangulationTrace_free(&t);

  CHECK_OK(datamunge_geometry_triangulate_polygon_run(sq, 2, NULL, 0, &t));
  CHECK(t.triangle_count == 0);
  CHECK_STATUS(datamunge_geometry_triangulate_polygon_run(nonf, 3, NULL, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "triangulation finite coordinates required");
  CHECK_STATUS(datamunge_geometry_triangulate_polygon_run(dup, 4, NULL, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "triangulation duplicate vertex");
  CHECK_STATUS(datamunge_geometry_triangulate_polygon_run(bow, 4, NULL, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "triangulation self-intersection/touch");
  CHECK_STATUS(datamunge_geometry_triangulate_polygon_run(line, 3, NULL, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "triangulation overlapping adjacent edges");
  o.max_predicates = 3;
  CHECK_STATUS(datamunge_geometry_triangulate_polygon_run(sq, 4, &o, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "triangulation predicate policy");
  o.max_predicates    = 0;
  o.max_trace_entries = 3;
  CHECK_STATUS(datamunge_geometry_triangulate_polygon_run(sq, 4, &o, 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "polygon triangulation history policy");
  CHECK(t.triangles == NULL && t.initial_ring == NULL);
  return check_finish();
}
