/** @file trace_panels_test.c
 *  @brief Checks native trace panel callbacks, titles, series and grid geometry.
 */
#include <datamunge/plot/trace_panels.h>
#include "../check.h"

/** @brief Two caller-owned panels and their completion state. */
typedef struct Fixture {
  datamunge_plot_RPlot* plots[2]; /**< Destination panels. */
  size_t completed; /**< Number of completed panels. */
} Fixture;

/** @brief Resupplies the builder for the given panel. */
static datamunge_status acquire(void* context, size_t index, datamunge_plot_PlotBuilder* out) {
  Fixture* fixture = context;
  *out = datamunge_plot_RPlot_builder(fixture->plots[index]);
  return DATAMUNGE_OK;
}

/** @brief Checks that completion occurs after native layout and line construction. */
static datamunge_status complete(void* context, size_t index, datamunge_plot_PlotBuilder* builder) {
  Fixture* fixture = context;
  CHECK(index == fixture->completed);
  CHECK(datamunge_plot_settings(builder)->width == 430);
  CHECK(datamunge_plot_settings(builder)->height == 440);
  ++fixture->completed;
  return DATAMUNGE_OK;
}

int main(void) {
  Fixture fixture = {0};
  for (size_t i = 0; i < 2; ++i) CHECK_OK(datamunge_plot_RPlot_create(&fixture.plots[i]));
  const double x[] = {1, 2, 3}, a[] = {3, 2, 1}, b[] = {1, 1, 1};
  const datamunge_plot_TraceSeriesView lines[] = {{{"one", 3}, a, 3}, {{"two", 3}, b, 3}};
  datamunge_plot_TracePanelView panels[] = {{{"a", 1}, {"y", 1}, lines, 2}, {{"b", 1}, {"y", 1}, lines, 1}};
  datamunge_plot_SmallMultipleGrid grid;
  CHECK_OK(datamunge_plot_trace_panels(x, 3, panels, 2, datamunge_text_of("iteration"), acquire, complete, &fixture, &grid));
  CHECK(fixture.completed == 2 && grid.rows == 1 && grid.columns == 2 && grid.width == 860 && grid.height == 440);
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(fixture.plots[0], &view);
  CHECK(view.n_series == 2 && view.series[0].label.size == 3 && view.series[1].label.size == 3);
  CHECK(view.subtitle.size == 7 && !memcmp(view.subtitle.data, "3 → 1", 7));
  datamunge_plot_RPlot_view(fixture.plots[1], &view);
  CHECK(view.n_series == 1 && view.series[0].label.size == 0);

  CHECK_STATUS(datamunge_plot_trace_panels(x, 3, panels, 0, (datamunge_text){0}, acquire, complete, &fixture, &grid),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trace_panels: give 1 to 4 panels");
  panels[0].count = 0;
  CHECK_STATUS(datamunge_plot_trace_panels(x, 3, panels, 2, (datamunge_text){0}, acquire, complete, &fixture, &grid),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trace_panels: empty panel");
  CHECK(fixture.completed == 2);
  for (size_t i = 0; i < 2; ++i) datamunge_plot_RPlot_free(fixture.plots[i]);
  return check_finish();
}
