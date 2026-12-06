#ifndef DATAMUNGE_PLOT_GGPLOT_DISTRIBUTION_H
#define DATAMUNGE_PLOT_GGPLOT_DISTRIBUTION_H

/** @file ggplot_distribution.h
 *  @brief Density and violin layers that share a Gaussian estimator.
 *  C++: ggplot.hpp and plot.hpp.
 */
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Adds a 200-point Gaussian density line using Silverman bandwidth.
 *  @param plot Destination builder.
 *  @param sample Borrowed finite sample with at least two values.
 *  @param label Optional legend text.
 *  @param color Line color.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double points[] = {-1, 0, 1};
 *  datamunge_plot_density(&builder, datamunge_cvec_f64_of(points, 3), datamunge_text_of("x"),
 *      (datamunge_plot_RGB){37,99,235,1});
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_density(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 sample, datamunge_text label, datamunge_plot_RGB color);

/** @brief Adds a Gaussian density fill followed by its outline.
 *  @param plot Destination builder.
 *  @param sample Borrowed finite sample with at least two values.
 *  @param color Fill and outline color.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double points[] = {-1, 0, 1};
 *  datamunge_plot_gg_density(&builder, datamunge_cvec_f64_of(points, 3), (datamunge_plot_RGB){37,99,235,1});
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gg_density(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 sample, datamunge_plot_RGB color);

/** @brief Adds a violin whose mirrored density reaches the requested width.
 *  @param plot Destination builder.
 *  @param position Finite center coordinate.
 *  @param sample Borrowed finite sample with at least two values.
 *  @param width Positive width, with finite endpoints.
 *  @param color Fill color.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double points[] = {-1, 0, 1};
 *  datamunge_plot_violin(&builder, 3, datamunge_cvec_f64_of(points, 3), 2,
 *      (datamunge_plot_RGB){37,99,235,1}); // x coordinates span [2, 4]
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_violin(datamunge_plot_PlotBuilder* plot,
    double position, datamunge_cvec_f64 sample, double width, datamunge_plot_RGB color);

DATAMUNGE_C_END
#endif
