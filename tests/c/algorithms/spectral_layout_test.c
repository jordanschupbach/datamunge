/** @file spectral_layout_test.c
 *  @brief C tests for datamunge/algorithms/spectral_layout.h. */
#include "../check.h"

#include <datamunge/algorithms/spectral_layout.h>
#include <datamunge/base/alloc.h>

int main(void) {
  datamunge_algorithms_SpectralEdge* e = NULL;
  size_t m = 0;
  CHECK_OK(datamunge_algorithms_spectral_path_edges(4, &e, &m));
  CHECK(m == 3 && e[2].first == 2 && e[2].second == 3);

  datamunge_algorithms_SpectralLayoutRun r;
  CHECK_OK(datamunge_algorithms_spectral_layout_run(4, e, m, NULL, 1, &r));
  CHECK(r.converged && r.vertex_count == 4);
  CHECK(r.laplacian[0] == 1 && r.laplacian[1] == -1 && r.laplacian[5] == 2 && r.laplacian[3] == 0);
  /* Path P4 Laplacian eigenvalues: 2 - 2cos(k pi / 4). */
  for (int k = 0; k < 4; ++k) CHECK_NEAR(r.eigenvalues[k], 2 - 2 * cos(k * acos(-1.0) / 4), 1e-10);
  CHECK(r.rotations > 0 && r.history_count == r.rotations);
  CHECK(r.history[0].first < r.history[0].second);
  double maxr = 0, sx = 0;
  for (int i = 0; i < 4; ++i) {
    const double h = hypot(r.positions[i].x, r.positions[i].y);
    maxr = h > maxr ? h : maxr;
    sx += r.positions[i].x;
  }
  CHECK_NEAR(maxr, 1.0, 1e-15);
  CHECK_NEAR(sx, 0.0, 1e-12);
  CHECK(r.remaining_off_diagonal < 1e-12);
  datamunge_algorithms_SpectralLayoutRun_free(&r);
  CHECK(r.positions == NULL);
  datamunge_algorithms_SpectralLayoutRun_free(NULL);

  datamunge_algorithms_Point2D* pos = NULL;
  CHECK_OK(datamunge_algorithms_spectral_layout(4, e, m, &pos));
  CHECK(pos != NULL);
  datamunge_free(pos);
  datamunge_free(e);

  CHECK_OK(datamunge_algorithms_spectral_layout_run(0, NULL, 0, NULL, 0, &r));
  CHECK(r.converged && r.positions == NULL);

  const datamunge_algorithms_SpectralEdge bad[1] = {{0, 5}};
  CHECK_STATUS(datamunge_algorithms_spectral_layout_run(3, bad, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spectral: endpoint");
  datamunge_algorithms_SpectralLayoutOptions o = datamunge_algorithms_SpectralLayoutOptions_default();
  CHECK(o.max_vertices == 256 && o.tolerance == 1e-12);
  o.tolerance = 0;
  CHECK_STATUS(datamunge_algorithms_spectral_layout_run(3, NULL, 0, &o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spectral: tolerance");
  o = datamunge_algorithms_SpectralLayoutOptions_default();
  CHECK_STATUS(datamunge_algorithms_spectral_layout_run(257, NULL, 0, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "spectral: vertices/cells");
  const datamunge_algorithms_SpectralEdge tri[3] = {{0, 1}, {1, 2}, {2, 0}};
  o.max_scan_visits = 3;
  CHECK_STATUS(datamunge_algorithms_spectral_layout_run(3, tri, 3, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "spectral: scans");
  o = datamunge_algorithms_SpectralLayoutOptions_default();
  o.max_history_values = 3;
  CHECK_STATUS(datamunge_algorithms_spectral_layout_run(3, tri, 3, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "spectral: history");
  o = datamunge_algorithms_SpectralLayoutOptions_default();
  o.max_rotations = 1;
  CHECK_OK(datamunge_algorithms_spectral_layout_run(3, tri, 3, &o, 0, &r));
  CHECK(!r.converged && r.rotations == 1);
  datamunge_algorithms_SpectralLayoutRun_free(&r);
  CHECK_STATUS(datamunge_algorithms_spectral_path_edges(1000001, &e, &m), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "spectral: path fixture");
  return check_finish();
}
