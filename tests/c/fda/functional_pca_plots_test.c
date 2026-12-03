/* C tests for fda/functional_pca_plots.h. */
#include <datamunge/fda/functional_pca_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double grid[3] = {0, 0.5, 1}, mean[3] = {1, 1, 1};
  const double phi_data[6] = {1, 0, 0, 1, 1, 0}; /* 3 x 2, row-major */
  const double ev[2] = {4, 1}, ex[2] = {0.75, 0.25}, neg[2] = {4, -1};
  const double scores_data[6] = {1, 2, -1, 0, 3, -2}; /* 3 subjects x 2 */
  const double curves_data[9] = {1, 2, 3, 0, 1, 0, 4, 4, 4};
  const datamunge_cmat_f64 phi = {phi_data, 3, 2, 2, 1}, scores = {scores_data, 3, 2, 2, 1},
                           curves = {curves_data, 3, 3, 3, 1};
  const size_t subjects[2] = {0, 2}, levels[2] = {0, 2}, too_many[1] = {3};
  const datamunge_text labels[3] = {{"a", 1}, {"b", 1}, {"c", 1}};
  datamunge_plot_RPlot* rp[2] = {NULL, NULL};
  datamunge_plot_PlotBuilder b[2];
  datamunge_plot_PlotView v;
  int i;
  for (i = 0; i < 2; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&rp[i]));
    b[i] = datamunge_plot_RPlot_builder(rp[i]);
  }

  CHECK_OK(datamunge_fda_plot_fpca_modes(b, 2, grid, 3, mean, 3, phi, ev, 2, ex, 2, 2.0));
  datamunge_plot_RPlot_view(rp[0], &v);
  CHECK(text_is(v.title, "component 1 (75% of variance)"));
  /* sd 2, multiplier 2: up = mean + 4 phi_1, largest change 4 at t = 0 (first). */
  CHECK(text_is(v.subtitle, "mean \xC2\xB1 2\xC2\xB7sd: largest change 4 at t = 0"));
  CHECK(v.n_series == 5 && v.series[1].y[0] == 5 && v.series[3].y[0] == -3);
  CHECK(text_is(v.series[1].label, "mean + 2\xC2\xB7sd\xC2\xB7\xCF\x86"));
  datamunge_plot_RPlot_view(rp[1], &v);
  CHECK(text_is(v.subtitle, "mean \xC2\xB1 2\xC2\xB7sd: largest change 2 at t = 0.5"));
  CHECK_STATUS(datamunge_fda_plot_fpca_modes(b, 2, grid, 3, mean, 3, phi, neg, 2, NULL, 0, 2.0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fpca_modes: eigenvalues must be nonnegative");
  CHECK_STATUS(datamunge_fda_plot_fpca_modes(b, 2, grid, 3, mean, 2, phi, ev, 2, NULL, 0, 2.0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fpca_modes: grid, mean and eigenfunctions disagree");
  CHECK_STATUS(datamunge_fda_plot_fpca_modes(b, 2, grid, 3, mean, 3, phi, ev, 1, NULL, 0, 2.0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fpca_modes: need one eigenvalue per component");
  for (i = 0; i < 2; ++i) datamunge_plot_RPlot_free(rp[i]);

  for (i = 0; i < 2; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&rp[i]));
    b[i] = datamunge_plot_RPlot_builder(rp[i]);
  }
  CHECK_OK(datamunge_fda_plot_fpca_scores(b, scores, labels, 3, 0, 1));
  datamunge_plot_RPlot_view(rp[0], &v);
  CHECK(text_is(v.title, "Functional PCA scores"));
  CHECK(text_is(v.subtitle, "3 subjects; score SD 2 and 2"));
  CHECK(text_is(v.x_label, "score on component 1"));
  CHECK(v.n_series == 6 && text_is(v.series[5].label, "c"));
  CHECK_NEAR(v.series[3].x[0], 1 + 0.02 * 4, 1e-15);
  CHECK_STATUS(datamunge_fda_plot_fpca_scores(b, scores, labels, 2, 0, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fpca_scores: one label per subject");
  CHECK_STATUS(datamunge_fda_plot_fpca_scores(b, scores, NULL, 0, 2, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fpca_scores: component out of range");
  for (i = 0; i < 2; ++i) datamunge_plot_RPlot_free(rp[i]);

  for (i = 0; i < 2; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&rp[i]));
    b[i] = datamunge_plot_RPlot_builder(rp[i]);
  }
  CHECK_OK(datamunge_fda_plot_fpca_reconstruction(b, 2, grid, 3, curves, mean, 3, phi, scores, subjects, 2, levels, 2));
  datamunge_plot_RPlot_view(rp[1], &v);
  CHECK(text_is(v.title, "subject 3"));
  /* Subject 3: scores (3, -2); k = 2 gives (4, -1, 4) against (4, 4, 4); k = 0 gives the mean. */
  CHECK(text_is(v.subtitle, "RMSE k=0: 3; k=2: 2.887"));
  CHECK(v.n_series == 3 && v.series[1].y[1] == -1 && text_is(v.series[2].label, "observed"));
  CHECK_STATUS(datamunge_fda_plot_fpca_reconstruction(b, 1, grid, 3, curves, mean, 3, phi, scores, too_many, 1, levels,
                                                      2),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fpca_reconstruction: subject out of range");
  CHECK_STATUS(datamunge_fda_plot_fpca_reconstruction(b, 1, grid, 3, curves, mean, 3, phi, scores, subjects, 1, too_many,
                                                      1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fpca_reconstruction: level exceeds the components");
  for (i = 0; i < 2; ++i) datamunge_plot_RPlot_free(rp[i]);
  return check_finish();
}
