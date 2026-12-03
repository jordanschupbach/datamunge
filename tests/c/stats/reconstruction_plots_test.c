/* C tests for stats/reconstruction_plots.h. */
#include <datamunge/stats/reconstruction_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

/* Reconstruction keeping the first k columns of a 2 x 2 matrix, zero elsewhere. */
static double recon[4];
static const double data[4] = {1, 2, 3, 6};
static datamunge_status keep(void* user, size_t k, datamunge_cmat_f64* out) {
  size_t i;
  (void)user;
  if (k == 99) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
  for (i = 0; i < 4; ++i) recon[i] = (i % 2) < k ? data[i] : 0.0;
  *out = datamunge_cmat_f64_of(recon, 2, 2);
  return DATAMUNGE_OK;
}

int main(void) {
  const size_t ks[3] = {0, 1, 2}, bad_k[1] = {99};
  double err[3];
  const double e0[3] = {0.5, 0.05, 0.01}, img[4] = {0, 1, 2, 3};
  datamunge_stats_ReconstructionCurveView cv;
  datamunge_plot_RPlot *rp = NULL, *rq = NULL;
  datamunge_plot_PlotBuilder b, b2;
  datamunge_plot_PlotBuilder* panels[2];
  datamunge_plot_PlotView v;
  datamunge_cvec_f64 images[2];
  const datamunge_text titles[2] = {{"a", 1}, {"b", 1}};
  size_t lr = 0, lc = 0;
  /* column means 2 and 4; total = 2*1 + 2*4 = 10 */
  CHECK_OK(datamunge_stats_reconstruction_error_curve(datamunge_cmat_f64_of(data, 2, 2), keep, NULL, ks, 3, err));
  CHECK_NEAR(err[0], (1 + 9 + 4 + 36) / 10.0, 1e-15);
  CHECK_NEAR(err[1], (4 + 36) / 10.0, 1e-15);
  CHECK(err[2] == 0);
  CHECK_STATUS(datamunge_stats_reconstruction_error_curve(datamunge_cmat_f64_of(data, 2, 2), keep, NULL, bad_k, 1, err),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "callback failed");
  CHECK_STATUS(datamunge_stats_reconstruction_error_curve(datamunge_cmat_f64_of(data, 1, 2), keep, NULL, ks, 3, err),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reconstruction_error_curve: data are constant");
  CHECK_STATUS(datamunge_stats_reconstruction_error_curve(datamunge_cmat_f64_of(data, 2, 2), keep, NULL, ks, 0, err),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reconstruction_error_curve: no component counts");

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  cv.name = datamunge_text_of("train"), cv.components = ks, cv.n_components = 3, cv.relative_error = e0, cv.n_relative_error = 3;
  CHECK_OK(datamunge_stats_plot_reconstruction_error(&b, &cv, 1, 0.1));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.subtitle, "below 10%: train k = 1"));
  CHECK(v.n_series == 3 && v.settings->y_max == 1.25 * 0.5);
  cv.n_relative_error = 2;
  CHECK_STATUS(datamunge_stats_plot_reconstruction_error(&b, &cv, 1, 0.1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_reconstruction_error: empty or misaligned curve");
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  CHECK_OK(datamunge_plot_RPlot_create(&rq));
  b = datamunge_plot_RPlot_builder(rp), b2 = datamunge_plot_RPlot_builder(rq);
  panels[0] = &b, panels[1] = &b2;
  images[0] = datamunge_cvec_f64_of(img, 4), images[1] = datamunge_cvec_f64_of(img, 4);
  CHECK_OK(datamunge_stats_plot_image_grid(panels, images, 2, 2, titles, 2, 5, &lr, &lc));
  CHECK(lr == 1 && lc == 2);
  datamunge_plot_RPlot_view(rq, &v);
  CHECK(text_is(v.title, "b") && v.x_label.size == 0 && v.n_x_tick_labels == 1);
  CHECK(v.n_series >= 4);
  CHECK_STATUS(datamunge_stats_plot_image_grid(panels, images, 2, 3, titles, 2, 1, &lr, &lc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_image_grid: image length must be a multiple of width");
  CHECK_STATUS(datamunge_stats_plot_image_grid(panels, images, 2, 2, titles, 1, 1, &lr, &lc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_image_grid: one title per image");
  CHECK_STATUS(datamunge_stats_plot_image_grid(panels, images, 0, 2, titles, 0, 1, &lr, &lc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_image_grid: need images and a positive width");
  datamunge_plot_RPlot_free(rp);
  datamunge_plot_RPlot_free(rq);
  return check_finish();
}
