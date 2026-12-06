/** @file laplacian_eigenmaps_test.c
 *  @brief C tests of datamunge/stats/laplacian_eigenmaps.h: validation, null rows, spectrum
 *         invariants and the embedding plot. */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/laplacian_eigenmaps.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_stats_LaplacianEigenmapsOptions o = datamunge_stats_laplacian_eigenmaps_defaults();
  CHECK(o.n_components == 2 && o.n_neighbors == 10 && o.heat_kernel_t == 1.0);
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_check(0, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LaplacianEigenmaps: feature_columns must not be empty");
  o.n_neighbors = 1;
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_check(1, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LaplacianEigenmaps: n_neighbors must be at least 2");
  o.n_neighbors = 3;
  o.heat_kernel_t = 0;
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_check(1, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LaplacianEigenmaps: heat_kernel_t must be positive");
  o.heat_kernel_t = 4.0;

  /* Twelve points on a curve, one null row. */
  double x[13], y[13];
  uint8_t vx[13];
  for (int i = 0; i < 13; ++i) {
    x[i] = 0.3 * i;
    y[i] = sin(0.3 * i);
    vx[i] = i != 5;
  }
  const double* values[2] = {x, y};
  const uint8_t* valid[2] = {vx, NULL};
  datamunge_stats_LaplacianEigenmapsResult r;
  CHECK_OK(datamunge_stats_laplacian_eigenmaps_fit(values, valid, 2, 13, &o, &r));
  CHECK(r.observations == 12 && r.n_components == 2);
  CHECK(r.kept_rows[4] == 4 && r.kept_rows[5] == 6 && r.kept_rows[11] == 12);
  CHECK(r.eigenvalues[0] >= -1e-12 && r.eigenvalues[0] <= r.eigenvalues[1] + 1e-12 && r.eigenvalues[1] <= 2.0);
  /* The first nontrivial coordinate of a path graph is monotone along the path. */
  int monotone = 1;
  const double s = r.embedding[1 * 2] > r.embedding[0] ? 1.0 : -1.0;
  for (size_t i = 1; i < 12; ++i) monotone &= s * (r.embedding[i * 2] - r.embedding[(i - 1) * 2]) > 0;
  CHECK(monotone);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  const datamunge_cmat_f64 e = datamunge_cmat_f64_of(r.embedding, 12, 2);
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_plot(&b, e, 2, 0, NULL, 0), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "LaplacianEigenmaps::plot_embedding dimension index out of range");
  datamunge_text labels[12];
  for (int i = 0; i < 12; ++i) labels[i] = datamunge_text_of(i % 3 == 0 ? "b" : "a");
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_plot(&b, e, 0, 1, labels, 11), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_stats_laplacian_eigenmaps_plot(&b, e, 0, 1, labels, 12));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 2);
  CHECK(v.series[0].nx == 8 && v.series[1].nx == 4);
  CHECK(v.series[0].label.size == 1 && v.series[0].label.data[0] == 'a');
  CHECK(v.series[1].marker_shape == DATAMUNGE_PLOT_MARKER_TRIANGLE);
  CHECK(v.title.size == 19 && memcmp(v.title.data, "Laplacian Eigenmaps", 19) == 0);
  CHECK(v.y_label.size == 4 && memcmp(v.y_label.data, "Dim2", 4) == 0);
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_LaplacianEigenmapsResult_free(&r);

  /* Too few complete rows for the neighbourhood. */
  o.n_neighbors = 12;
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_fit(values, valid, 2, 13, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "LaplacianEigenmaps: not enough complete observations for the requested n_neighbors");
  o.n_neighbors = 2;
  o.n_components = 12;
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_fit(values, valid, 2, 13, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  /* Far-apart pairs underflow the heat kernel: isolated points. */
  o.n_components = 1;
  o.heat_kernel_t = 1e-300;
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_fit(values, valid, 2, 13, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "LaplacianEigenmaps: isolated point in neighbor graph; increase n_neighbors or heat_kernel_t");

  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_check(1, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_fit(values, valid, 2, 13, &o, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_fit(NULL, valid, 2, 13, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!r.kept_rows && !r.eigenvalues && !r.embedding);
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_fit(values, valid, 2, SIZE_MAX, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_stats_laplacian_eigenmaps_plot(NULL, datamunge_cmat_f64_of(NULL, 12, 2),
      0, 1, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
