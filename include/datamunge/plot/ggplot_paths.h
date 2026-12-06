#ifndef DATAMUNGE_PLOT_GGPLOT_PATHS_H
#define DATAMUNGE_PLOT_GGPLOT_PATHS_H

/** @file ggplot_paths.h
 *  @brief Coordinate assembly for sorted GGPlot layers. C++: ggplot.hpp.
 */
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Plots a line sorted by x, preserving input order for equal x.
 *  @param plot Destination builder.
 *  @param x Borrowed abscissas.
 *  @param y Borrowed ordinates in input order.
 *  @param count Number of points.
 *  @param label Optional legend text.
 *  @param color Line color.
 *  @param width Stroke width in pixels.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {2, 1}, y[] = {8, 4};
 *  datamunge_plot_gg_line(&builder, x, y, 2, datamunge_text_of("line"),
 *      (datamunge_plot_RGB){37,99,235,1}, 1.5);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gg_line(datamunge_plot_PlotBuilder* plot,
    const double* x, const double* y, size_t count, datamunge_text label, datamunge_plot_RGB color, double width);

/** @brief Draws an area from a curve sorted by x down to zero.
 *  @param plot Destination builder.
 *  @param x Borrowed abscissas.
 *  @param y Borrowed ordinates in input order.
 *  @param count Number of points.
 *  @param color Fill color.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {2, 1}, y[] = {8, 4};
 *  datamunge_plot_gg_area(&builder, x, y, 2, (datamunge_plot_RGB){37,99,235,1});
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gg_area(datamunge_plot_PlotBuilder* plot,
    const double* x, const double* y, size_t count, datamunge_plot_RGB color);

/** @brief Draws a ribbon using the same stable x ordering for both bounds.
 *  @param plot Destination builder.
 *  @param x Borrowed abscissas.
 *  @param lower Borrowed lower ordinates in input order.
 *  @param upper Borrowed upper ordinates in input order.
 *  @param count Number of points.
 *  @param color Fill color.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {2, 1}, lower[] = {1, 2}, upper[] = {3, 4};
 *  datamunge_plot_gg_ribbon(&builder, x, lower, upper, 2, (datamunge_plot_RGB){37,99,235,1});
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gg_ribbon(datamunge_plot_PlotBuilder* plot,
    const double* x, const double* lower, const double* upper, size_t count, datamunge_plot_RGB color);

DATAMUNGE_C_END
#endif
