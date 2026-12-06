/** @file viewer_x11.h
 *  @brief Private viewer entry points for independently configured C++ builds.
 */
#ifndef DATAMUNGE_PLOT_VIEWER_X11_H
#define DATAMUNGE_PLOT_VIEWER_X11_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

struct datamunge_plot_LayoutView;

/** @brief Shows one plot, with an optional per-build X11 library fallback. */
DATAMUNGE_C_API datamunge_status datamunge_plot_show_x11(const datamunge_plot_PlotView* plot,
    datamunge_text title_hint, const char* configured);

/** @brief Shows a layout, with an optional per-build X11 library fallback. */
DATAMUNGE_C_API datamunge_status datamunge_plot_show_layout_x11(const struct datamunge_plot_LayoutView* layout,
    datamunge_text title_hint, const char* configured);

DATAMUNGE_C_END
#endif
