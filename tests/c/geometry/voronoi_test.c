/** @file voronoi_test.c
 *  @brief C tests for geometry/voronoi.h: circumcentres and the Delaunay-dual diagram. */
#include "../check.h"

#include <datamunge/geometry/voronoi.h>
#include <math.h>

int main(void) {
  const datamunge_geometry_Point2D  sq[5] = {{0, 0}, {4, 0}, {4, 4}, {0, 4}, {2, 2}};
  const datamunge_geometry_Point2D  bad[3] = {{0, 0}, {1, NAN}, {2, 0}};
  datamunge_geometry_VoronoiDiagram d;
  datamunge_geometry_Point2D        c;
  datamunge_geometry_Point2D        a = {0, 0}, b = {2, 0}, e = {0, 2};
  size_t                            k;

  c = datamunge_geometry_circumcenter(a, b, e);
  CHECK(c.x == 1.0 && c.y == 1.0);

  CHECK_OK(datamunge_geometry_voronoi_diagram(sq, 5, &d));
  CHECK(d.vertex_count == 4 && d.cell_count == 5);
  /* The centre's cell is the closed diamond (2,0) (4,2) (2,4) (0,2) in angular order. */
  CHECK(d.cell_offsets[5] - d.cell_offsets[4] == 4);
  k = d.cell_offsets[4];
  CHECK(d.cell_points[k].x == 2.0 && d.cell_points[k].y == 0.0);     /* angle -pi/2 */
  CHECK(d.cell_points[k + 1].x == 4.0 && d.cell_points[k + 1].y == 2.0); /* 0 */
  CHECK(d.cell_points[k + 2].x == 2.0 && d.cell_points[k + 2].y == 4.0); /* pi/2 */
  CHECK(d.cell_points[k + 3].x == 0.0 && d.cell_points[k + 3].y == 2.0); /* pi */
  /* Each corner touches two faces. */
  CHECK(d.cell_offsets[1] - d.cell_offsets[0] == 2);
  datamunge_geometry_VoronoiDiagram_free(&d);
  CHECK(d.vertices == NULL && d.cell_count == 0);
  datamunge_geometry_VoronoiDiagram_free(NULL);

  CHECK_OK(datamunge_geometry_voronoi_diagram(sq, 2, &d));
  CHECK(d.vertex_count == 0 && d.cell_count == 2 && d.cell_offsets[2] == 0);
  datamunge_geometry_VoronoiDiagram_free(&d);

  CHECK_STATUS(datamunge_geometry_voronoi_diagram(bad, 3, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Delaunay requires finite coordinates");
  return check_finish();
}
