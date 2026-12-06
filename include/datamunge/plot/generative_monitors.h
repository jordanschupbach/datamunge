/** @file generative_monitors.h
 *  @brief Adversarial loss curves, moving averages, metrics and epoch sample sheets.
 *  C++: datamunge/plot/generative_monitors.hpp.
 */
#ifndef DATAMUNGE_PLOT_GENERATIVE_MONITORS_H
#define DATAMUNGE_PLOT_GENERATIVE_MONITORS_H

#include <datamunge/plot/image_sheet.h>

DATAMUNGE_C_BEGIN

/** @brief An optional metric series measured during training. */
typedef struct datamunge_plot_GanMetric {
  datamunge_text name; /**< Metric label. */
  const double* steps; /**< Contiguous step coordinates. */
  size_t n_steps; /**< Step count. */
  const double* values; /**< Contiguous metric samples. */
  size_t n_values; /**< Sample count, equal to n_steps. */
} datamunge_plot_GanMetric;

/** @brief A labelled epoch's grayscale images, in fixed sample order. */
typedef struct datamunge_plot_EpochSamples {
  const datamunge_plot_SheetImage* images; /**< Borrowed single-channel image descriptors. */
  size_t count; /**< Image count, the same for all epochs. */
  datamunge_text label; /**< Row label. */
} datamunge_plot_EpochSamples;

/** @brief Computes trailing means, using the available prefix before the window fills.
 *  @param values Borrowed series, possibly empty.
 *  @param window Positive trailing window length.
 *  @param out Receives values.size means and must not overlap the input values.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const double series[] = {1, 3, 5};
 *  double mean[3];
 *  datamunge_plot_moving_average(datamunge_cvec_f64_of(series, 3), 2, mean); // {1, 2, 4}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_moving_average(datamunge_cvec_f64 values, size_t window, double* out);

/** @brief Draws raw and smoothed losses against the balanced-game references, with an optional metric.
 *  @param loss Destination for the loss plot.
 *  @param metric_plot Destination for the metric, required only for a nonempty metric.
 *  @param discriminator Contiguous discriminator losses.
 *  @param n_d Discriminator loss count.
 *  @param generator Contiguous generator losses.
 *  @param n_g Generator loss count, positive and equal to n_d.
 *  @param window Positive smoothing window, capped at n_d.
 *  @param metric Borrowed metric, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code{.c}
 *  const double d[] = {1.4, 1.2}, g[] = {.7, .9};
 *  datamunge_plot_gan_losses(&left, NULL, d, 2, g, 2, 2, NULL);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gan_losses(datamunge_plot_PlotBuilder* loss,
    datamunge_plot_PlotBuilder* metric_plot, const double* discriminator, size_t n_d, const double* generator,
    size_t n_g, size_t window, const datamunge_plot_GanMetric* metric);

/** @brief Draws fixed-code grayscale samples and notes their diversity and change between epochs.
 *  @param epochs Borrowed image rows and labels.
 *  @param count Positive number of epochs.
 *  @param height Positive common image height.
 *  @param width Positive common image width.
 *  @param title Optional diagram title.
 *  @param out Receives the diagram on success. Release it with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double pixels[] = {0, 1};
 *  const datamunge_plot_SheetImage image = {1, 2, 1, pixels, 2, {0}};
 *  const datamunge_plot_EpochSamples epoch = {&image, 1, datamunge_text_of("epoch 0")};
 *  datamunge_plot_Diagram* diagram;
 *  if (datamunge_plot_samples_by_epoch(&epoch, 1, 1, 2, (datamunge_text){0}, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_samples_by_epoch(const datamunge_plot_EpochSamples* epochs,
    size_t count, size_t height, size_t width, datamunge_text title, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
