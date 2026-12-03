/** @file jump_and_walk_test.c
 *  @brief C tests for geometry/jump_and_walk.h: incidence table, walk, trace and errors. */
#include "../check.h"

#include <datamunge/geometry/jump_and_walk.h>
#include <math.h>

int main(void) {
  /* Square split along the diagonal 0-2: faces 0 = (0,1,2), 1 = (0,2,3). */
  const datamunge_geometry_Point2D  p[4]  = {{0, 0}, {4, 0}, {4, 4}, {0, 4}};
  const datamunge_geometry_Triangle t[2]  = {{0, 1, 2}, {0, 2, 3}};
  const datamunge_geometry_Triangle cw[1] = {{0, 2, 1}};
  const datamunge_geometry_Triangle nm[3] = {{0, 1, 2}, {0, 2, 3}, {2, 0, 1}};
  const datamunge_geometry_Triangle dir[2] = {{0, 1, 2}, {1, 2, 3}};
  datamunge_geometry_LocatorTable   tab;
  datamunge_geometry_LocateTrace    tr;
  datamunge_geometry_LocateOptions  o = {0, 1000000};
  datamunge_geometry_Point2D        in1 = {3, 1}, in0 = {1, 3}, outside = {9, 9}, bad = {NAN, 0};
  uint64_t                          key = 0;
  int                               f = -5, faces[2] = {4, 7};
  size_t                            i, located_tests = 0;

  CHECK_OK(datamunge_geometry_locator_edge_key(5, 2, &key));
  CHECK(key == (((uint64_t)2 << 32) | 5));
  CHECK_STATUS(datamunge_geometry_locator_edge_key((size_t)UINT32_MAX + 1, 0, &key), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "locator packed endpoint");
  CHECK_OK(datamunge_geometry_locator_other_face(faces, 9, 7, &f));
  CHECK(f == 4);
  CHECK_STATUS(datamunge_geometry_locator_other_face(faces, 9, 3, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "locator edge not incident to from");

  CHECK_OK(datamunge_geometry_locator_build(p, 4, t, 2, 1000000, &tab));
  CHECK(tab.edge_count == 5 && tab.triangle_count == 2 && tab.max_abs == 4.0);
  CHECK_OK(datamunge_geometry_locator_table_neighbor(&tab, 2, 0, 0, &f));
  CHECK(f == 1);
  CHECK_OK(datamunge_geometry_locator_table_neighbor(&tab, 0, 1, 0, &f));
  CHECK(f == -1);
  CHECK_STATUS(datamunge_geometry_locator_table_neighbor(&tab, 0, 1, 2, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "locator from face");

  CHECK_OK(datamunge_geometry_locator_execute(p, t, 2, tab.max_abs, in1, 1, o, 1,
                                              datamunge_geometry_locator_table_neighbor, &tab, &tr));
  CHECK(tr.analysis.stop == DATAMUNGE_GEOMETRY_LOCATE_LOCATED && tr.analysis.triangle == 0);
  CHECK(tr.sample_count == 2 && tr.analysis.work.samples == 2); /* ceil(cbrt(2)) = 2 */
  CHECK(tr.step_count == tr.analysis.work.steps && tr.test_count == tr.analysis.work.edge_tests);
  for (i = 0; i < tr.test_count; ++i) located_tests += tr.tests[i].step + 1 == tr.step_count;
  CHECK(located_tests == 3);
  datamunge_geometry_LocateTrace_free(&tr);

  CHECK_OK(datamunge_geometry_locate_triangle(p, 4, t, 2, in0, 0, &f));
  CHECK(f == 1);
  CHECK_OK(datamunge_geometry_locate_triangle(p, 4, t, 2, outside, 3, &f));
  CHECK(f == -1);
  CHECK_OK(datamunge_geometry_locator_execute(p, t, 0, 1.0, in0, 1, o, 0, datamunge_geometry_locator_table_neighbor,
                                              &tab, &tr));
  CHECK(tr.analysis.stop == DATAMUNGE_GEOMETRY_LOCATE_EMPTY && tr.analysis.start_triangle == -1);
  o.max_events = 2;
  CHECK_STATUS(datamunge_geometry_locator_execute(p, t, 2, tab.max_abs, in1, 1, o, 1,
                                                  datamunge_geometry_locator_table_neighbor, &tab, &tr),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "locator actual record ceiling");
  CHECK(tr.samples == NULL);
  CHECK_STATUS(datamunge_geometry_locator_execute(p, t, 2, tab.max_abs, bad, 1, o, 0,
                                                  datamunge_geometry_locator_table_neighbor, &tab, &tr),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "locator nonfinite query");
  datamunge_geometry_LocatorTable_free(&tab);
  datamunge_geometry_LocatorTable_free(NULL);

  CHECK_STATUS(datamunge_geometry_locator_build(p, 4, cw, 1, 0, &tab), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "locator requires strict CCW faces");
  CHECK_STATUS(datamunge_geometry_locator_build(p, 4, nm, 3, 0, &tab), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "locator nonmanifold edge"); /* third face on edge 0-2 */
  CHECK_STATUS(datamunge_geometry_locator_build(p, 4, dir, 2, 0, &tab), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "locator shared edge direction"); /* 1->2 used twice */
  CHECK_STATUS(datamunge_geometry_locator_build(p, 3, t, 2, 0, &tab), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "locator face index");
  CHECK_STATUS(datamunge_geometry_locator_build(p, 4, t, 2, 5, &tab), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "locator complete mesh ceiling");
  return check_finish();
}
