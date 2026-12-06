/** @file fields_test.c
 *  @brief Checks field callbacks, scaled arrows, RK4 paths, and biplot labels.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/fields.h>
#include "../check.h"

/** @brief Callback instrumentation for a constant planar field. */
typedef struct Field {
  size_t calls; /**< Calls so far. */
  size_t fail; /**< Call on which to return an error, or zero. */
} Field;

/** @brief Returns (1, 0) except at the configured failure. */
static datamunge_plot_FieldVector constant(void* user, double x, double y, datamunge_status* status) {
  Field* f = user;
  (void)x;
  (void)y;
  if (++f->calls == f->fail) *status = datamunge_error(DATAMUNGE_LOGIC_ERROR, "field fixture failed");
  return (datamunge_plot_FieldVector){1.0, 0.0};
}

int main(void) {
  const double box[] = {-1, 1, -1, 1};
  const double origin[] = {0, 0}, outside[] = {2, 0};
  Field field = {0};
  datamunge_plot_Streamline path;
  CHECK_OK(datamunge_plot_streamline(constant, &field, origin, box, 0.25, 100, &path));
  CHECK(path.count == 5 && path.x[4] == 1.0 && path.y[4] == 0.0);
  CHECK(field.calls == 20);
  datamunge_free(path.x);
  CHECK_OK(datamunge_plot_streamline(constant, &field, outside, box, 0.25, 10, &path));
  CHECK(path.count == 1 && path.x[0] == 2.0 && field.calls == 20);
  datamunge_free(path.x);
  field = (Field){.fail = 3};
  CHECK_STATUS(datamunge_plot_streamline(constant, &field, origin, box, 0.25, 10, &path), DATAMUNGE_LOGIC_ERROR);
  CHECK(!path.x && !path.y && !path.count);
  CHECK_STR(datamunge_last_error(), "field fixture failed");

  datamunge_plot_RPlot* owned;
  CHECK_OK(datamunge_plot_RPlot_create(&owned));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owned);
  const datamunge_plot_RGB ink = {22, 40, 66, 1.0};
  double scale = 0.0;
  field = (Field){0};
  CHECK_OK(datamunge_plot_add_vector_field(&plot, constant, &field, box, 1, ink, 0.75, &scale));
  CHECK(scale == 0.75 && field.calls == 4);
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(owned, &scene);
  CHECK(scene.settings->has_x_limits && scene.settings->x_max == 1.0);
  CHECK(scene.n_series == 1 && scene.series[0].nx == 24);
  CHECK_NEAR(scene.series[0].x[1] - scene.series[0].x[0], 0.75, 1e-14);

  size_t drawn = 0;
  CHECK_OK(datamunge_plot_add_streamlines(&plot, constant, &field, box, 2, ink, &drawn));
  CHECK(drawn == 4);
  const double scores[] = {3, 4, 0, 1}, loads[] = {0.6, 0.8};
  const datamunge_cmat_f64 score_view = datamunge_cmat_f64_of(scores, 2, 2);
  const datamunge_cmat_f64 load_view = datamunge_cmat_f64_of(loads, 1, 2);
  CHECK(datamunge_plot_biplot_scale(score_view, load_view, 0.5) == 2.5);
  const datamunge_text name = datamunge_text_of("Loading");
  CHECK_OK(datamunge_plot_add_biplot_arrows(&plot, load_view, &name, 1, 2.5, ink));
  datamunge_plot_RPlot_view(owned, &scene);
  const datamunge_plot_DataSeriesView label = scene.series[scene.n_series - 1];
  CHECK(label.kind == DATAMUNGE_PLOT_KIND_TEXT && label.label.size == name.size);
  CHECK(!memcmp(label.label.data, name.data, name.size));
  CHECK_NEAR(label.x[0], 1.68, 1e-14);
  const size_t before_failure = scene.n_series;
  field = (Field){.fail = 450};
  CHECK_STATUS(datamunge_plot_add_streamlines(&plot, constant, &field, box, 2, ink, &drawn), DATAMUNGE_LOGIC_ERROR);
  datamunge_plot_RPlot_view(owned, &scene);
  CHECK(scene.n_series == before_failure + 1);
  CHECK_STR(datamunge_last_error(), "field fixture failed");
  datamunge_plot_RPlot_free(owned);
  return check_finish();
}
