/* C tests for algorithms/som_plots.h. */
#include <datamunge/algorithms/som_plots.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  /* 1 x 3 grid in one dimension: codebook 0, 3, 4. */
  const double w[3] = {0, 3, 4}, x[4] = {0.1, 2.9, 3.2, 4.5};
  const int labels[4] = {1, 2, 5, 5};
  datamunge_cvec_f64 rows[3], data[4];
  datamunge_algorithms_SOMCodebookView s;
  double* u = NULL;
  size_t* h = NULL;
  size_t i, lr = 0, lc = 0;
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  for (i = 0; i < 3; ++i) rows[i] = datamunge_cvec_f64_of(&w[i], 1);
  for (i = 0; i < 4; ++i) data[i] = datamunge_cvec_f64_of(&x[i], 1);
  s.rows = 1, s.cols = 3, s.dim = 1, s.weights = rows, s.n_weights = 3;
  CHECK_OK(datamunge_algorithms_som_u_matrix(&s, &u));
  CHECK(u[0] == 3 && u[1] == 2 && u[2] == 1);
  datamunge_free(u);
  CHECK_OK(datamunge_algorithms_som_hit_counts(&s, data, 4, &h));
  CHECK(h[0] == 1 && h[1] == 2 && h[2] == 1);
  datamunge_free(h);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_plot_som_u_matrix(&b, &s));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "U-matrix") && text_is(v.subtitle, "mean neighbour distance 1 to 3; median 2"));
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_plot_som_hits(&b, &s, data, 4, labels, 4));
  datamunge_plot_RPlot_view(rp, &v);
  /* unit 1 holds labels 2 and 5 once each: majority 2; purity (1 + 1 + 1) / 4 */
  CHECK(text_is(v.subtitle, "4 inputs on 3 of 3 units (0 empty); most hits 2; purity 75%"));
  CHECK_STATUS(datamunge_algorithms_plot_som_hits(&b, &s, data, 4, labels, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_som_hits: one label per input");
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_algorithms_som_component_grid(&s, 0, 0, &lr, &lc));
  CHECK(lr == 1 && lc == 1);
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_plot_som_component_plane(&b, &s, NULL, 0, 0));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "x1") && text_is(v.subtitle, "0 to 4") && text_is(v.y_label, "map row"));
  CHECK_STATUS(datamunge_algorithms_plot_som_component_plane(&b, &s, NULL, 0, 1), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_algorithms_som_component_grid(&s, 2, 0, &lr, &lc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_som_component_planes: one name per dimension");
  datamunge_plot_RPlot_free(rp);

  data[1] = datamunge_cvec_f64_of(x, 2);
  CHECK_STATUS(datamunge_algorithms_som_hit_counts(&s, data, 4, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SOM: ragged input");
  s.n_weights = 2;
  CHECK_STATUS(datamunge_algorithms_som_u_matrix(&s, &u), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "som plots: codebook size disagrees with the grid");
  s.n_weights = 3, s.dim = 2;
  CHECK_STATUS(datamunge_algorithms_som_u_matrix(&s, &u), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "som plots: codebook vector of the wrong dimension");
  s.dim = 1, s.cols = 1, s.n_weights = 1;
  CHECK_STATUS(datamunge_algorithms_som_u_matrix(&s, &u), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "som_u_matrix: need at least two units");
  return check_finish();
}
