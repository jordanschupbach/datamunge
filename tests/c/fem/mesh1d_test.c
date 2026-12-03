/** @file mesh1d_test.c
 *  @brief C tests for datamunge/fem/mesh1d.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/fem/mesh1d.h>

#include "../check.h"

int main(void) {
  double* nodes = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_fem_make_uniform_mesh1d(0.0, 1.0, 4, &nodes, &count));
  CHECK(count == 5);
  CHECK(nodes[0] == 0.0 && nodes[1] == 0.25 && nodes[2] == 0.5 && nodes[3] == 0.75 && nodes[4] == 1.0);
  datamunge_free(nodes);

  CHECK_OK(datamunge_fem_make_uniform_mesh1d(0.1, 0.7, 3, &nodes, &count));
  CHECK(count == 4 && nodes[3] == 0.7); /* last node is exactly b */
  for (size_t i = 1; i < count; ++i) CHECK(nodes[i] > nodes[i - 1]);
  datamunge_free(nodes);

  CHECK_STATUS(datamunge_fem_make_uniform_mesh1d(0.0, 1.0, 0, &nodes, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "make_uniform_mesh1d: num_elements must be positive");
  CHECK_STATUS(datamunge_fem_make_uniform_mesh1d(1.0, 1.0, 2, &nodes, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "make_uniform_mesh1d: b must be greater than a");
  CHECK_STATUS(datamunge_fem_make_uniform_mesh1d(0.0, NAN, 2, &nodes, &count), DATAMUNGE_OK);
  datamunge_free(nodes);
  return check_finish();
}
