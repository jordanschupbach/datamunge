/** @file attribution_plots.h
 *  @brief Attribution quantiles and shared signed overlays over grayscale inputs.
 *  C++: datamunge/plot/attribution_plots.hpp.
 */
#ifndef DATAMUNGE_PLOT_ATTRIBUTION_PLOTS_H
#define DATAMUNGE_PLOT_ATTRIBUTION_PLOTS_H

#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief A method's heading and its attribution maps in input order. */
typedef struct datamunge_plot_AttributionMethod {
  datamunge_text name; /**< Row heading. */
  const datamunge_cvec_f64* maps; /**< Borrowed maps in flattening order, one per input. */
  size_t count; /**< Number of maps. */
} datamunge_plot_AttributionMethod;

/** @brief How attribution methods and inputs are labelled and scaled. */
typedef struct datamunge_plot_AttributionOverlayOptions {
  const datamunge_text* input_labels; /**< Optional column labels. */
  size_t n_labels; /**< Zero for numbered columns, otherwise one label per input. */
  double quantile; /**< Magnitude quantile in (0, 1] used for each method independently. */
  datamunge_text title; /**< Optional sheet title. */
  size_t max_side; /**< Positive maximum side length after pooling. */
  datamunge_text value_label; /**< Name of the mapped quantity, used in the scale label. */
} datamunge_plot_AttributionOverlayOptions;

/** @brief Computes a linearly interpolated quantile of all the map magnitudes.
 *  @param method Borrowed maps with at least one finite value and no nonfinite values.
 *  @param quantile Quantile in (0, 1].
 *  @param out Receives the quantile, or 1 if the quantile is zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double values[] = {-4, 1, 2, 3};
 *  const datamunge_cvec_f64 map = datamunge_cvec_f64_of(values, 4);
 *  const datamunge_plot_AttributionMethod method = {datamunge_text_of("gradient"), &map, 1};
 *  double scale;
 *  datamunge_plot_attribution_scale(&method, 1, &scale); // 4
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_attribution_scale(const datamunge_plot_AttributionMethod* method,
    double quantile, double* out);

/** @brief Draws an input row and one red/blue overlay row per method.
 *  @param inputs Flattened row-major grayscale images, with values clamped to [0, 1].
 *  @param count Positive number of input images.
 *  @param height Positive image height.
 *  @param width Positive image width.
 *  @param methods Borrowed attribution methods, each with count maps of height times width values.
 *  @param n_methods Positive number of methods.
 *  @param options Settings, or NULL for the C++ defaults.
 *  @param out Receives the new diagram. Release it with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double intensities[] = {0, 1}, gradients[] = {1, -1};
 *  const datamunge_cvec_f64 image = datamunge_cvec_f64_of(intensities, 2);
 *  const datamunge_cvec_f64 map = datamunge_cvec_f64_of(gradients, 2);
 *  const datamunge_plot_AttributionMethod method = {datamunge_text_of("gradient"), &map, 1};
 *  datamunge_plot_Diagram* diagram;
 *  if (datamunge_plot_attribution_overlays(&image, 1, 1, 2, &method, 1, NULL, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_attribution_overlays(const datamunge_cvec_f64* inputs, size_t count,
    size_t height, size_t width, const datamunge_plot_AttributionMethod* methods, size_t n_methods,
    const datamunge_plot_AttributionOverlayOptions* options, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
