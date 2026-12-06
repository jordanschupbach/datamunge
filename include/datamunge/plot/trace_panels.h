/** @file trace_panels.h
 *  @brief Native multi-panel iteration traces over a shared x axis.
 *  C++: datamunge/plot/trace_panels.hpp.
 */
#ifndef DATAMUNGE_PLOT_TRACE_PANELS_H
#define DATAMUNGE_PLOT_TRACE_PANELS_H

#include <datamunge/plot/interval_layers.h>

DATAMUNGE_C_BEGIN

/** @brief One borrowed line's values and optional legend name. */
typedef struct datamunge_plot_TraceSeriesView {
  datamunge_text name; /**< Legend entry name, empty for an unlabeled line. */
  const double* values; /**< One value for every shared x sample. */
  size_t count; /**< Value count. */
} datamunge_plot_TraceSeriesView;

/** @brief One trace panel's borrowed titles and line views. */
typedef struct datamunge_plot_TracePanelView {
  datamunge_text title;    /**< Panel title. */
  datamunge_text y_label;  /**< Panel's vertical axis label. */
  const datamunge_plot_TraceSeriesView* series; /**< Lines in drawing order. */
  size_t count; /**< Number of lines, at least one. */
} datamunge_plot_TracePanelView;

/** @brief Builds one row of trace panels with a shared strictly increasing iteration axis.
 *  @param x Borrowed iteration values.
 *  @param n_x Number of iterations, at least one.
 *  @param panels Borrowed panel views.
 *  @param count Panel count, from one to four.
 *  @param x_label Shared horizontal axis label.
 *  @param acquire Provides an empty plot builder for each panel.
 *  @param complete Optional callback after each panel is configured, before the next is built.
 *  @param context Forwarded to both callbacks.
 *  @param grid Receives the figure dimensions (430 x 440 logical pixels per panel) on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input, or a callback or builder error.
 *          Earlier panels have already been emitted when a later panel fails.
 *  @par Example
 *  With a context that supplies two empty builders:
 *  @code{.c}
 *  datamunge_plot_SmallMultipleGrid grid;
 *  datamunge_plot_trace_panels(x, 3, panels, 2, datamunge_text_of("iteration"),
 *      acquire, complete, &fixture, &grid);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_trace_panels(const double* x, size_t n_x,
    const datamunge_plot_TracePanelView* panels, size_t count, datamunge_text x_label,
    datamunge_plot_FacetPanel acquire, datamunge_plot_FacetDraw complete, void* context,
    datamunge_plot_SmallMultipleGrid* grid);

DATAMUNGE_C_END
#endif
