/** @file trace_panels.c
 *  @brief Native iteration trace panels with endpoint subtitles.
 */
#include <datamunge/plot/trace_panels.h>

#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

/** @brief Dimensions of each trace viewport in a one-row grid. */
enum {
  PANEL_WIDTH = 430,  /**< Logical columns per panel. */
  PANEL_HEIGHT = 440  /**< Logical rows per panel. */
};

/** @brief Adds one trace panel to a caller-owned builder. */
static datamunge_status build_panel(datamunge_plot_PlotBuilder* plot, const double* x, size_t n_x,
    const datamunge_plot_TracePanelView* panel, datamunge_text x_label,
    const datamunge_plot_RGB* palette, size_t palette_size) {
  size_t named = 0;
  for (size_t i = 0; i < panel->count; ++i) named += panel->series[i].name.size != 0;
  for (size_t i = 0; i < panel->count; ++i) {
    const datamunge_plot_TraceSeriesView* line = &panel->series[i];
    const datamunge_text label = named > 1 ? line->name : (datamunge_text){0};
    DATAMUNGE_TRY(datamunge_plot_line(plot, x, n_x, line->values, line->count,
        label, palette[i % palette_size], 2.0));
  }

  const char arrow[] = " → ";
  char subtitle[2 * DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + sizeof(arrow)];
  const double* first = panel->series[0].values;
  size_t size = datamunge_plot_format_value(first[0], 4, subtitle, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
  memcpy(subtitle + size, arrow, sizeof(arrow) - 1);
  size += sizeof(arrow) - 1;
  size += datamunge_plot_format_value(first[n_x - 1], 4, subtitle + size, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);

  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, panel->title));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(subtitle, size)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x_label));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, panel->y_label));
  datamunge_plot_PlotSettings_set_size(datamunge_plot_settings(plot), PANEL_WIDTH, PANEL_HEIGHT);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_trace_panels(const double* x, size_t n_x, const datamunge_plot_TracePanelView* panels,
    size_t count, datamunge_text x_label, datamunge_plot_FacetPanel acquire, datamunge_plot_FacetDraw complete,
    void* context, datamunge_plot_SmallMultipleGrid* grid) {
  if (!n_x || !x) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trace_panels: no x values");
  for (size_t i = 1; i < n_x; ++i)
    if (!(x[i] > x[i - 1])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trace_panels: x must increase");
  if (!count || count > 4 || !panels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trace_panels: give 1 to 4 panels");
  if (!acquire || !grid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trace_panels: missing panel callback or grid output");
  const datamunge_plot_RGB* palette;
  const size_t palette_size = datamunge_plot_class_palette(&palette);
  for (size_t i = 0; i < count; ++i) {
    const datamunge_plot_TracePanelView* panel = &panels[i];
    if (!panel->count || !panel->series)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trace_panels: empty panel");
    for (size_t j = 0; j < panel->count; ++j)
      if (panel->series[j].count != n_x || !panel->series[j].values)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trace_panels: each series needs one value per x");
    datamunge_plot_PlotBuilder plot = {0};
    DATAMUNGE_TRY(acquire(context, i, &plot));
    if (!plot.vt) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trace_panels: no builder for panel");
    DATAMUNGE_TRY(build_panel(&plot, x, n_x, panel, x_label, palette, palette_size));
    if (complete) DATAMUNGE_TRY(complete(context, i, &plot));
  }
  *grid = (datamunge_plot_SmallMultipleGrid){1, count, PANEL_WIDTH * count, PANEL_HEIGHT};
  return DATAMUNGE_OK;
}
