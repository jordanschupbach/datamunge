/** @file viewer_x11_test.c
 *  @brief Checks public native viewer validation without requiring an X11 display.
 */
#include <datamunge/plot/render.h>

#include "../check.h"

int main(void) {
  const datamunge_text automatic = {0};
  datamunge_plot_PlotSettings settings = DATAMUNGE_PLOT_PLOT_SETTINGS_INIT;
  const datamunge_plot_PlotView empty = {.settings = &settings};
  CHECK_STATUS(datamunge_plot_show(NULL, automatic), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_plot_show(&empty, datamunge_text_n(NULL, 1)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_plot_show(&empty, automatic), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "Plot::save: plot has no series");

  datamunge_plot_LayoutView layout = {.rows = 1, .cols = 1, .width = 480, .height = 280, .dpi = 96.0};
  CHECK_STATUS(datamunge_plot_show_layout(&layout, automatic), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RLayout::show: layout has no panels");
  const datamunge_plot_PlotView* panels[] = {&empty, NULL};
  layout.panels = panels;
  layout.count = 2;
  CHECK_STATUS(datamunge_plot_show_layout(&layout, automatic), DATAMUNGE_INVALID_ARGUMENT);
  layout.count = 1;
  CHECK_STATUS(datamunge_plot_show_layout(&layout, automatic), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "Plot::save: plot has no series");

  layout.panels = panels + 1;
  CHECK_STATUS(datamunge_plot_show_layout(&layout, automatic), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "missing plot view or settings");
  return check_finish();
}
