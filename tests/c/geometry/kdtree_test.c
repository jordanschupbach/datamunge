/** @file kdtree_test.c
 *  @brief C tests for datamunge/geometry/kdtree.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/kdtree.h>
#include <stdint.h>

int main(void) {
  const datamunge_geometry_Point2D pts[6] = {{0, 0}, {2, 0}, {0, 2}, {2, 2}, {1, 1}, {1, 1}};
  datamunge_geometry_KDTree2D* t = NULL;
  CHECK_OK(datamunge_geometry_KDTree2D_create(pts, 6, 0, &t));
  CHECK(datamunge_geometry_KDTree2D_size(t) == 6);
  datamunge_geometry_Point2D q = {1.1, 0.9}, p;
  CHECK_OK(datamunge_geometry_KDTree2D_nearest(t, q, &p));
  CHECK(p.x == 1 && p.y == 1);

  datamunge_geometry_Point2D* out = NULL;
  size_t n = 0;
  q.x = 0.1;
  q.y = 0.0;
  CHECK_OK(datamunge_geometry_KDTree2D_k_nearest(t, q, 3, &out, &n));
  CHECK(n == 3 && out[0].x == 0 && out[0].y == 0 && out[1].x == 1 && out[2].x == 1);
  datamunge_free(out);
  CHECK_OK(datamunge_geometry_KDTree2D_k_nearest(t, q, 99, &out, &n));
  CHECK(n == 6 && out[5].x == 2 && out[5].y == 2);
  datamunge_free(out);
  CHECK_OK(datamunge_geometry_KDTree2D_k_nearest(t, q, 0, &out, &n));
  CHECK(n == 0 && out == NULL);

  q.x = 1;
  q.y = 1;
  CHECK_OK(datamunge_geometry_KDTree2D_points_in_radius(t, q, 0.0, &out, &n));
  CHECK(n == 2);
  datamunge_free(out);
  CHECK_OK(datamunge_geometry_KDTree2D_points_in_radius(t, q, INFINITY, &out, &n));
  CHECK(n == 6);
  datamunge_free(out);
  CHECK_STATUS(datamunge_geometry_KDTree2D_points_in_radius(t, q, -1, &out, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KDTree radius");

  datamunge_geometry_KDNearestTrace tr;
  CHECK_OK(datamunge_geometry_KDTree2D_nearest_trace(t, q, 0, &tr));
  CHECK(tr.original_index == 4 && tr.distance == 0.0L && tr.point_count == 6 && tr.points[3].x == 2);
  CHECK(tr.probe_count >= 1 && tr.probes[0].action == DATAMUNGE_GEOMETRY_KD_PROBE_VISIT);
  CHECK(tr.probes[0].best_index_before == SIZE_MAX);
  CHECK(tr.work.visited_nodes + tr.work.plane_tests == tr.probe_count);
  datamunge_geometry_KDNearestTrace_free(&tr);
  CHECK(tr.probes == NULL);
  datamunge_geometry_KDNearestTrace_free(NULL);
  CHECK_STATUS(datamunge_geometry_KDTree2D_nearest_trace(t, q, 1, &tr), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "KDTree actual record ceiling");
  CHECK(tr.probes == NULL);

  q.x = NAN;
  CHECK_STATUS(datamunge_geometry_KDTree2D_nearest(t, q, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KDTree finite point");
  q.x = 1.7e308;
  q.y = 1.7e308;
  const datamunge_geometry_Point2D far_pts[1] = {{-1.7e308, -1.7e308}};
  datamunge_geometry_KDTree2D* f = NULL;
  CHECK_OK(datamunge_geometry_KDTree2D_create(far_pts, 1, 0, &f));
  CHECK_OK(datamunge_geometry_KDTree2D_nearest(f, q, &p));
  datamunge_geometry_KDTree2D_free(f);
  datamunge_geometry_KDTree2D_free(t);
  datamunge_geometry_KDTree2D_free(NULL);

  datamunge_geometry_KDTree2D* e = NULL;
  CHECK_OK(datamunge_geometry_KDTree2D_create(NULL, 0, 0, &e));
  q.x = q.y = 0;
  CHECK_STATUS(datamunge_geometry_KDTree2D_nearest(e, q, &p), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "KDTree nearest on empty");
  CHECK_OK(datamunge_geometry_KDTree2D_points_in_radius(e, q, 1, &out, &n));
  CHECK(n == 0);
  datamunge_geometry_KDTree2D_free(e);
  CHECK_STATUS(datamunge_geometry_KDTree2D_create(pts, 6, 5, &e), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "KDTree complete points");
  const datamunge_geometry_Point2D bad[1] = {{0, INFINITY}};
  CHECK_STATUS(datamunge_geometry_KDTree2D_create(bad, 1, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
