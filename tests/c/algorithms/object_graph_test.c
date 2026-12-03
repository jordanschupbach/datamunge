/** @file object_graph_test.c
 *  @brief C tests for object-graph validation and size lookup. */
#include <datamunge/algorithms/object_graph.h>

#include "../check.h"

int main(void) {
  const int r0[] = {1, 1}, r1[] = {2};
  const datamunge_algorithms_ObjectGraphRow rows[3] = {{r0, 2}, {r1, 1}, {NULL, 0}};
  const int roots[] = {0, 0}, sizes[] = {2};
  datamunge_algorithms_ObjectGraph g = {3, rows, 3, roots, 2, sizes, 1};
  datamunge_algorithms_ObjectGraphWork w;
  CHECK_OK(datamunge_algorithms_validate_object_graph(&g, true, &w));
  CHECK(w.rows == 3 && w.references == 3 && w.roots == 2 && w.sizes == 1);
  CHECK_OK(datamunge_algorithms_validate_object_graph(&g, false, &w));
  CHECK(w.sizes == 0);
  int s;
  CHECK_OK(datamunge_algorithms_object_size(3, sizes, 1, 0, &s));
  CHECK(s == 2);
  CHECK_OK(datamunge_algorithms_object_size(3, sizes, 1, 2, &s));
  CHECK(s == 1);
  CHECK_STATUS(datamunge_algorithms_object_size(3, sizes, 1, 3, &s), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "ObjectGraph: size id outside graph");
  const int zero[] = {0};
  CHECK_STATUS(datamunge_algorithms_object_size(3, zero, 1, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ObjectGraph: selected size must be positive");
  g.row_count = 2;
  CHECK_STATUS(datamunge_algorithms_validate_object_graph(&g, false, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ObjectGraph: expected nonnegative count and one reference row per object");
  g.row_count = 3;
  const int bad_roots[] = {3};
  g.roots = bad_roots;
  g.root_count = 1;
  CHECK_STATUS(datamunge_algorithms_validate_object_graph(&g, false, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ObjectGraph: root id outside graph");
  g.root_count = 0;
  g.sizes = zero;
  CHECK_STATUS(datamunge_algorithms_validate_object_graph(&g, true, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ObjectGraph: object sizes must be positive");
  return check_finish();
}
