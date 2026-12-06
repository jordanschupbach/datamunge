#ifndef DATAMUNGE_PLOT_CURVE_H
#define DATAMUNGE_PLOT_CURVE_H

/** @file curve.h
 *  @brief Sampled function curves. C++: RPlot::curve() in plot.hpp.
 */
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Computes one ordinate. A nonzero status stops sampling.
 *  @param x Current abscissa.
 *  @param user Opaque callback context.
 *  @param y Receives the ordinate on success.
 *  @return DATAMUNGE_OK or an error to propagate.
 */
typedef datamunge_status (*datamunge_plot_CurveFn)(double x, void* user, double* y);

/** @brief Samples a function into caller-provided coordinates.
 *  @param fn Callback, called once per sample until an error.
 *  @param user Opaque context passed to fn.
 *  @param from Lower endpoint.
 *  @param to Upper endpoint, strictly greater than from.
 *  @param count Number of equally spaced samples, including the endpoints. At least two.
 *  @param x Receives count abscissas on success.
 *  @param y Receives count ordinates on success. Either output can contain a partial prefix on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the callback error.
 *  @par Example
 *  @code{.c}
 *  double x[3], y[3];
 *  datamunge_plot_curve_samples(square, NULL, 0, 2, 3, x, y); // y is {0, 1, 4}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_curve_samples(datamunge_plot_CurveFn fn, void* user,
    double from, double to, size_t count, double* x, double* y);

/** @brief Samples a callback from left to right and adds one line to the plot.
 *  @param plot Destination builder.
 *  @param fn Called once per sample in index order, until an error.
 *  @param user Opaque context passed to fn.
 *  @param from Lower endpoint.
 *  @param to Upper endpoint, strictly greater than from.
 *  @param count Number of equally spaced samples, including the endpoints. At least two.
 *  @param label Borrowed legend text, optionally empty.
 *  @param color Line color.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or the callback or builder status. A failed callback adds no line.
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_curve(&builder, square, NULL, 0, 2, 3, datamunge_text_of("x²"),
 *      (datamunge_plot_RGB){37, 99, 235, 1}); // square writes x*x; ordinates 0, 1, 4
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_curve(datamunge_plot_PlotBuilder* plot, datamunge_plot_CurveFn fn,
    void* user, double from, double to, size_t count, datamunge_text label, datamunge_plot_RGB color);

DATAMUNGE_C_END
#endif
