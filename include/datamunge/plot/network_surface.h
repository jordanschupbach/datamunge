/** @file network_surface.h
 *  @brief Native probability surfaces and first-layer boundaries.
 *  C++: datamunge/plot/network_surface.hpp.
 */
#ifndef DATAMUNGE_PLOT_NETWORK_SURFACE_H
#define DATAMUNGE_PLOT_NETWORK_SURFACE_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Clips ax + by + c = 0 to a plotting rectangle.
 *  @param a Coefficient of x.
 *  @param b Coefficient of y.
 *  @param c Constant term.
 *  @param box Bounds {xmin, xmax, ymin, ymax}.
 *  @param segment Receives {x0, y0, x1, y1} when the line crosses.
 *  @return True when two distinct intersections were found.
 *  @par Example
 *  @code{.c}
 *  const double box[4] = {0, 1, 0, 1};
 *  double segment[4];
 *  datamunge_plot_clip_line_to_box(1, 0, -0.5, box, segment);
 *  // segment is {0.5, 0, 0.5, 1}.
 *  @endcode
 */
DATAMUNGE_C_API bool datamunge_plot_clip_line_to_box(double a, double b, double c,
    const double box[4], double segment[4]);

/** @brief Evaluates a binary classifier at raw coordinates (x, y).
 *  @param user Caller context.
 *  @param x First input.
 *  @param y Second input.
 *  @param status Leave the supplied DATAMUNGE_OK value intact or store an error to stop.
 *  @return Probability of class 1 on success.
 */
typedef double (*datamunge_plot_SurfaceProbability)(void* user, double x, double y, datamunge_status* status);

/** @brief First-layer hidden-unit parameters, with one weight pair and bias per unit. */
typedef struct datamunge_plot_FirstLayerView {
  datamunge_cvec_f64 w0; /**< Weights for the first input. */
  datamunge_cvec_f64 w1; /**< Weights for the second input. */
  datamunge_cvec_f64 bias; /**< Unit biases. */
  double shift[2]; /**< Input centering. */
  double scale[2]; /**< Input scaling. */
} datamunge_plot_FirstLayerView;

/** @brief Labels and sampling settings for a native probability surface. */
typedef struct datamunge_plot_NetworkSurfaceOptions {
  datamunge_text title; /**< Plot title. */
  datamunge_text class_names[2]; /**< Legend names for classes 0 and 1. */
  size_t grid; /**< Samples per axis, at least two. */
  double padding; /**< Fraction of the range added at both ends of an axis. */
  datamunge_text x_label; /**< First input axis label. */
  datamunge_text y_label; /**< Second input axis label. */
} datamunge_plot_NetworkSurfaceOptions;

/** @brief Draws a classifier probability surface, hidden-unit boundaries, and observations.
 *
 *  Keep the input views and options valid throughout the call, including during callbacks.
 *  Provide at least one observation per class. Predictor and label validation precede drawing.
 *  @param plot Destination builder, normally empty.
 *  @param x First coordinates.
 *  @param y Second coordinates.
 *  @param labels One zero or one per observation.
 *  @param count Number of labels, equal to both coordinate counts.
 *  @param probability Predictor in raw coordinates. Grid samples precede the observations.
 *  @param user Forwarded to the predictor.
 *  @param layer Borrowed hidden-unit parameters, possibly empty.
 *  @param options Borrowed options, required.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a predictor or builder error.
 *  @par Example
 *  @code{.c}
 *  // predictor is a datamunge_plot_SurfaceProbability over these raw coordinates.
 *  const double x[] = {1, 3}, y[] = {0, 1};
 *  const int labels[] = {0, 1};
 *  const datamunge_plot_FirstLayerView layer = {0};
 *  const datamunge_plot_NetworkSurfaceOptions options = {.grid = 2};
 *  datamunge_plot_network_surface(&builder, datamunge_cvec_f64_of(x, 2),
 *      datamunge_cvec_f64_of(y, 2), labels, 2, predictor, NULL, &layer, &options);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_network_surface(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, const int* labels, size_t count,
    datamunge_plot_SurfaceProbability probability, void* user, const datamunge_plot_FirstLayerView* layer,
    const datamunge_plot_NetworkSurfaceOptions* options);

DATAMUNGE_C_END
#endif
