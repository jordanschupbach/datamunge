/** @file best_bin_first_test.c
 *  @brief C tests for datamunge/geometry/best_bin_first.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/best_bin_first.h>

int main(void) {
  datamunge_geometry_Point2D grid[25];
  for (int i = 0; i < 25; ++i) {
    grid[i].x = i % 5 + 0.01 * i;
    grid[i].y = i / 5 - 0.003 * i;
  }
  datamunge_geometry_BestBinFirst* t = NULL;
  CHECK_OK(datamunge_geometry_BestBinFirst_create(grid, 25, &t));
  const datamunge_geometry_Point2D q = {2.1, 2.0};
  int index = 0, examined = 0;
  CHECK_OK(datamunge_geometry_BestBinFirst_nearest_counted(t, q, 1000, &index, &examined));
  CHECK(index == 12 && examined >= 1 && examined <= 25);
  CHECK_OK(datamunge_geometry_BestBinFirst_nearest_counted(t, q, 1, &index, &examined));
  CHECK(examined == 1 && index >= 0);
  datamunge_geometry_BestBinFirst_free(t);
  CHECK_OK(datamunge_geometry_BestBinFirst_create(NULL, 0, &t));
  CHECK_OK(datamunge_geometry_BestBinFirst_nearest_counted(t, q, 10, &index, &examined));
  CHECK(index == -1 && examined == 0);
  datamunge_geometry_BestBinFirst_free(t);
  datamunge_geometry_BestBinFirst_free(NULL);

  double data[40][3];
  const double* rows[40];
  size_t sizes[40];
  for (int i = 0; i < 40; ++i) {
    data[i][0] = (i * 7) % 11;
    data[i][1] = (i * 5) % 13 + 0.001 * i;
    data[i][2] = i * 0.25;
    rows[i] = data[i];
    sizes[i] = 3;
  }
  datamunge_geometry_BestBinFirstKd* kd = NULL;
  CHECK_OK(datamunge_geometry_BestBinFirstKd_create(rows, sizes, 40, 4, DATAMUNGE_GEOMETRY_BIN_PRIORITY_CELL, &kd));
  CHECK(datamunge_geometry_BestBinFirstKd_dimension(kd) == 3);
  CHECK(datamunge_geometry_BestBinFirstKd_leaf_count(kd) >= 10);
  datamunge_geometry_BestBinFirstResult r;
  CHECK_OK(datamunge_geometry_BestBinFirstKd_knn(kd, data[17], 3, 3, 0, &r));
  CHECK(r.exact && r.count == 3 && r.indices[0] == 17 && r.distances[0] == 0.0);
  CHECK(r.distances[1] <= r.distances[2] && r.examined <= 40 && r.leaves >= 1);
  int* bf = NULL;
  size_t nbf = 0;
  CHECK_OK(datamunge_geometry_knn_brute_force(rows, 40, data[17], 3, 3, &bf, &nbf));
  CHECK(nbf == 3 && bf[0] == r.indices[0] && bf[1] == r.indices[1] && bf[2] == r.indices[2]);
  datamunge_free(bf);
  datamunge_geometry_BestBinFirstResult_free(&r);
  CHECK(r.indices == NULL);
  CHECK_OK(datamunge_geometry_BestBinFirstKd_knn(kd, data[3], 3, 2, 5, &r));
  CHECK(!r.exact && r.examined == 5);
  datamunge_geometry_BestBinFirstResult_free(&r);
  CHECK_STATUS(datamunge_geometry_BestBinFirstKd_knn(kd, data[3], 3, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BestBinFirstKd::knn: k must be at least 1");
  CHECK_STATUS(datamunge_geometry_BestBinFirstKd_knn(kd, data[3], 2, 1, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BestBinFirstKd::knn: the query has the wrong dimension");
  datamunge_geometry_BestBinFirstKd_free(kd);
  datamunge_geometry_BestBinFirstKd_free(NULL);
  CHECK_STATUS(datamunge_geometry_BestBinFirstKd_create(rows, sizes, 40, 0, DATAMUNGE_GEOMETRY_BIN_PRIORITY_CELL, &kd),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BestBinFirstKd: leaf_size must be at least 1");
  sizes[5] = 2;
  CHECK_STATUS(
      datamunge_geometry_BestBinFirstKd_create(rows, sizes, 40, 4, DATAMUNGE_GEOMETRY_BIN_PRIORITY_HYPERPLANE, &kd),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BestBinFirstKd: all points must have the same dimension");
  sizes[5] = 3;
  CHECK_OK(datamunge_geometry_BestBinFirstKd_create(rows, sizes, 0, 4, DATAMUNGE_GEOMETRY_BIN_PRIORITY_HYPERPLANE, &kd));
  CHECK_OK(datamunge_geometry_BestBinFirstKd_knn(kd, data[0], 7, 2, 0, &r));
  CHECK(r.exact && r.count == 0);
  datamunge_geometry_BestBinFirstResult_free(&r);
  datamunge_geometry_BestBinFirstKd_free(kd);

  int* lists = NULL;
  size_t* counts = NULL;
  CHECK_OK(datamunge_geometry_knn_lists(rows, sizes, 40, 2, &lists, &counts));
  CHECK(counts[0] == 2 && lists[0] != 0 && lists[1] != 0);
  datamunge_free(lists);
  datamunge_free(counts);
  CHECK_STATUS(datamunge_geometry_knn_lists(rows, sizes, 40, 40, &lists, &counts), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knn_lists: k must be at least 1 and below the number of points");
  CHECK_OK(datamunge_geometry_knn_brute_force(rows, 40, data[0], 3, -2, &bf, &nbf));
  CHECK(nbf == 0);
  datamunge_free(bf);
  return check_finish();
}
