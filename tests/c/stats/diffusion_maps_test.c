/** @file diffusion_maps_test.c
 *  @brief C tests of datamunge/stats/diffusion_maps.h: validation, Markov invariants of the
 *         captured matrices, error paths and the embedding plot. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/diffusion_maps.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_stats_DiffusionMapsOptions o = datamunge_stats_diffusion_maps_defaults();
  CHECK(o.n_components == 2 && o.heat_kernel_epsilon == 1.0 && o.alpha == 0.5 && o.diffusion_time == 1.0);
  CHECK_STATUS(datamunge_stats_diffusion_maps_check(0, &o), DATAMUNGE_INVALID_ARGUMENT);
  o.alpha = 2;
  CHECK_STATUS(datamunge_stats_diffusion_maps_check(1, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DiffusionMaps: alpha must be in [0, 1]");
  o.alpha = 0.5;
  o.diffusion_time = -1;
  CHECK_STATUS(datamunge_stats_diffusion_maps_check(1, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DiffusionMaps: diffusion_time must be finite and nonnegative");
  o.diffusion_time = 1;
  o.heat_kernel_epsilon = 2.0;

  double x[10], y[10];
  uint8_t vy[10];
  for (int i = 0; i < 10; ++i) {
    x[i] = cos(0.5 * i);
    y[i] = sin(0.5 * i);
    vy[i] = i != 3;
  }
  const double* values[2] = {x, y};
  const uint8_t* valid[2] = {NULL, vy};
  datamunge_stats_DiffusionMapsResult r;
  CHECK_OK(datamunge_stats_diffusion_maps_fit(values, valid, 2, 10, &o, 1, 1000, &r));
  CHECK(r.observations == 9 && r.n_components == 2 && r.kept_rows[3] == 4);
  const size_t n = 9;
  double total = 0;
  for (size_t i = 0; i < n; ++i) {
    double row = 0;
    for (size_t j = 0; j < n; ++j) row += r.transition[i * n + j];
    CHECK_NEAR(row, 1.0, 1e-12);
    CHECK(r.kernel[i * n + i] == 1.0);
    total += r.stationary[i];
  }
  CHECK_NEAR(total, 1.0, 1e-12);
  CHECK_NEAR(r.eigenvalues[0], 1.0, 1e-10);
  for (size_t i = 1; i < n; ++i) CHECK(r.eigenvalues[i] <= r.eigenvalues[i - 1] && r.eigenvalues[i] >= 0);
  /* Embedding = lambda^t psi with t = 1. */
  CHECK_NEAR(r.embedding[0], r.eigenvalues[1] * r.right_eigenvectors[1], 1e-15);
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  const datamunge_cmat_f64 e = datamunge_cmat_f64_of(r.embedding, n, 2);
  CHECK_STATUS(datamunge_stats_diffusion_maps_plot(&b, e, 0, 5, NULL, 0), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "DiffusionMaps::plot_embedding dimension index out of range");
  CHECK_OK(datamunge_stats_diffusion_maps_plot(&b, e, 1, 0, NULL, 0));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 1 && v.series[0].nx == 9 && v.series[0].x[2] == r.embedding[2 * 2 + 1]);
  CHECK(v.x_label.size == 4 && memcmp(v.x_label.data, "Dim2", 4) == 0);
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_DiffusionMapsResult_free(&r);

  CHECK_OK(datamunge_stats_diffusion_maps_fit(values, valid, 2, 10, &o, 0, 0, &r));
  CHECK(r.kernel == NULL && r.embedding != NULL);
  datamunge_stats_DiffusionMapsResult_free(&r);
  CHECK_STATUS(datamunge_stats_diffusion_maps_fit(values, valid, 2, 10, &o, 1, 5, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DiffusionMaps: dense observation/capacity limit");
  o.heat_kernel_epsilon = 1e-300;
  CHECK_STATUS(datamunge_stats_diffusion_maps_fit(values, valid, 2, 10, &o, 0, 0, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "DiffusionMaps: floating-point kernel is disconnected");
  o.heat_kernel_epsilon = 1;
  o.n_components = 8;
  CHECK_STATUS(datamunge_stats_diffusion_maps_fit(values, valid, 2, 10, &o, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.n_components = 2;
  x[0] = NAN;
  CHECK_STATUS(datamunge_stats_diffusion_maps_fit(values, valid, 2, 10, &o, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DiffusionMaps: features must be finite");
  x[0] = 1e200;
  CHECK_STATUS(datamunge_stats_diffusion_maps_fit(values, valid, 2, 10, &o, 0, 0, &r), DATAMUNGE_OVERFLOW);
  CHECK(r.kept_rows == NULL);
  return check_finish();
}
