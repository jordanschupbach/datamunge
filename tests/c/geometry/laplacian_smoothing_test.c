/** @file laplacian_smoothing_test.c
 *  @brief C tests for datamunge/geometry/laplacian_smoothing.h. */
#include "../check.h"

#include <datamunge/geometry/laplacian_smoothing.h>

int main(void) {
  /* Path 0 - 1 - 2 with the middle vertex displaced; ends pinned. */
  const datamunge_geometry_Point2D v[3] = {{0, 0}, {1, 2}, {2, 0}};
  const int r0[1] = {1}, r1[2] = {0, 2}, r2[1] = {1};
  const int* rows[3] = {r0, r1, r2};
  const size_t sizes[3] = {1, 2, 1};
  const char fixed[3] = {1, 0, 1};
  datamunge_geometry_LaplacianAnalysis a;
  CHECK_OK(datamunge_geometry_laplacian_smooth_analyze(v, 3, rows, sizes, 3, fixed, 3, 0.5, 1, &a));
  CHECK(a.vertex_count == 3 && a.vertices[1].x == 1.0 && a.vertices[1].y == 1.0);
  CHECK(a.vertices[0].x == 0.0 && a.vertices[2].x == 2.0);
  CHECK(a.work.sweeps == 1 && a.work.updated_vertices == 1 && a.work.pinned_skips == 2);
  CHECK(a.work.neighbor_reads == 2 && a.work.energy_edges == 0);
  datamunge_geometry_LaplacianAnalysis_free(&a);
  CHECK(a.vertices == NULL);
  datamunge_geometry_LaplacianAnalysis_free(NULL);
  /* lambda = 1 moves straight to the centroid. */
  CHECK_OK(datamunge_geometry_laplacian_smooth_analyze(v, 3, rows, sizes, 3, fixed, 1, 1.0, 1, &a));
  CHECK(a.vertices[1].y == 0.0 && a.vertices[2].x == 1.0 && a.vertices[2].y == 2.0);
  datamunge_geometry_LaplacianAnalysis_free(&a);

  double e = 0;
  CHECK_OK(datamunge_geometry_dirichlet_energy(v, 3, rows, sizes, 3, &e));
  CHECK(e == 10.0);

  datamunge_geometry_LaplacianTrace t;
  CHECK_OK(datamunge_geometry_laplacian_smooth_trace(v, 3, rows, sizes, 3, fixed, 3, 0.5, 2, 0, &t));
  CHECK(t.state_count == 3 && t.update_count == 2 && t.vertex_count == 3);
  CHECK(t.energies[0] == 10.0L && t.energies[1] == 4.0L);
  CHECK(t.states[3 + 1].y == 1.0 && t.result[1].y == 0.5);
  CHECK(t.updates[1].iteration == 1 && t.updates[1].vertex == 1 && t.updates[1].before.y == 1.0);
  CHECK(t.captured_entries == 3 + 3 + 4 + 1 + 2 * (3 + 1 + 1));
  CHECK(t.work.energy_edges == 6);
  datamunge_geometry_LaplacianTrace_free(&t);
  CHECK(t.states == NULL);
  datamunge_geometry_LaplacianTrace_free(NULL);
  CHECK_STATUS(datamunge_geometry_laplacian_smooth_trace(v, 3, rows, sizes, 3, fixed, 3, 0.5, 2, 20, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Laplacian trace quota");

  const size_t bad_sizes[3] = {1, 1, 1};
  CHECK_STATUS(datamunge_geometry_laplacian_smooth_analyze(v, 3, rows, bad_sizes, 3, fixed, 3, 0.5, 1, &a),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Laplacian reciprocal multiplicity");
  CHECK_STATUS(datamunge_geometry_laplacian_smooth_analyze(v, 3, rows, sizes, 2, fixed, 3, 0.5, 1, &a),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Laplacian shape/parameters");
  CHECK_STATUS(datamunge_geometry_laplacian_smooth_analyze(v, 3, rows, sizes, 3, fixed, 3, 1.5, 1, &a),
               DATAMUNGE_INVALID_ARGUMENT);
  const int bad_row[1] = {7};
  const int* bad_rows[3] = {bad_row, r1, r2};
  CHECK_STATUS(datamunge_geometry_laplacian_smooth_analyze(v, 3, bad_rows, sizes, 3, fixed, 3, 0.5, 1, &a),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Laplacian neighbor id");
  const datamunge_geometry_Point2D nan_v[3] = {{0, 0}, {NAN, 2}, {2, 0}};
  CHECK_STATUS(datamunge_geometry_dirichlet_energy(nan_v, 3, rows, sizes, 3, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Laplacian finite vertices");
  /* Overflowing double sums use the widened centroid. */
  const datamunge_geometry_Point2D big[3] = {{1.5e308, 0}, {0, 0}, {1.5e308, 0}};
  CHECK_OK(datamunge_geometry_laplacian_smooth_trace(big, 3, rows, sizes, 3, fixed, 3, 1.0, 1, 0, &t));
  CHECK(t.updates[0].widened_centroid && t.result[1].x == 1.5e308);
  datamunge_geometry_LaplacianTrace_free(&t);
  return check_finish();
}
