/** @file shoelace_test.c
 *  @brief C tests for datamunge/geometry/shoelace.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/shoelace.h>

int main(void) {
  const datamunge_geometry_Point2D sq[4] = {{0, 0}, {2, 0}, {2, 3}, {0, 3}};
  datamunge_geometry_ShoelaceRun r;
  CHECK_OK(datamunge_geometry_shoelace_run(sq, 4, NULL, 1, &r));
  CHECK(r.signed_area == 6.0 && r.area == 6.0 && r.edge_terms == 4);
  CHECK(r.edge_count == 4 && r.edges[0].from == 3 && r.edges[0].to == 0);
  CHECK(r.edges[3].signed_partial_area == 6.0L);
  datamunge_geometry_ShoelaceRun_free(&r);
  CHECK(r.edges == NULL);
  datamunge_geometry_ShoelaceRun_free(NULL);

  const datamunge_geometry_Point2D cw[3] = {{0, 0}, {0, 1}, {1, 0}};
  CHECK_OK(datamunge_geometry_shoelace_run(cw, 3, NULL, 0, &r));
  CHECK(r.signed_area == -0.5 && r.area == 0.5 && r.edges == NULL);
  CHECK_OK(datamunge_geometry_shoelace_run(cw, 2, NULL, 0, &r));
  CHECK(r.signed_area == 0 && r.edge_terms == 0);

  /* Far translation: anchoring keeps the area exact. */
  const datamunge_geometry_Point2D far[3] = {{1e15, 1e15}, {1e15 + 2, 1e15}, {1e15, 1e15 + 2}};
  CHECK_OK(datamunge_geometry_shoelace_run(far, 3, NULL, 0, &r));
  CHECK(r.signed_area == 2.0);

  datamunge_geometry_Point2D* reg = NULL;
  CHECK_OK(datamunge_geometry_shoelace_regular_polygon(4, &reg));
  CHECK(reg[0].x == 1.0 && reg[0].y == 0.0);
  CHECK_NEAR(reg[1].y, 1.0, 1e-15);
  CHECK_OK(datamunge_geometry_shoelace_run(reg, 4, NULL, 0, &r));
  CHECK_NEAR(r.area, 2.0, 1e-15);
  datamunge_free(reg);
  CHECK_STATUS(datamunge_geometry_shoelace_regular_polygon(2, &reg), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "shoelace: regular n");
  CHECK_STATUS(datamunge_geometry_shoelace_regular_polygon(1000001, &reg), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shoelace: regular vertices");

  const datamunge_geometry_Point2D bad[3] = {{0, 0}, {NAN, 1}, {1, 0}};
  CHECK_STATUS(datamunge_geometry_shoelace_run(bad, 3, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "shoelace: finite coordinates");
  datamunge_geometry_ShoelaceOptions o = datamunge_geometry_ShoelaceOptions_default();
  CHECK(o.max_vertices == 1000000);
  o.max_vertices = 3;
  CHECK_STATUS(datamunge_geometry_shoelace_run(sq, 4, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shoelace: vertices");
  o = datamunge_geometry_ShoelaceOptions_default();
  o.max_records = 3;
  CHECK_STATUS(datamunge_geometry_shoelace_run(sq, 4, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shoelace: history");
  const datamunge_geometry_Point2D huge[3] = {{-1e308, -1e308}, {1e308, -1e308}, {1e308, 1e308}};
  CHECK_STATUS(datamunge_geometry_shoelace_run(huge, 3, NULL, 0, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "shoelace: area range");
  return check_finish();
}
