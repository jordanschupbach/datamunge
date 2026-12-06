/** @file reconstruction_plots.h
 *  @brief Native reconstruction errors, selection, and input/output/difference sheets.
 *  C++: datamunge/plot/reconstruction_plots.hpp.
 */
#ifndef DATAMUNGE_PLOT_RECONSTRUCTION_PLOTS_H
#define DATAMUNGE_PLOT_RECONSTRUCTION_PLOTS_H

#include <datamunge/plot/image_sheet.h>

DATAMUNGE_C_BEGIN

/** @brief Selects examples from the error ranking. */
typedef enum datamunge_plot_ReconstructionSelection {
  DATAMUNGE_PLOT_RECONSTRUCTION_FIRST = 0, /**< Input order. */
  DATAMUNGE_PLOT_RECONSTRUCTION_WORST, /**< Largest error first. */
  DATAMUNGE_PLOT_RECONSTRUCTION_BEST, /**< Smallest error first. */
  DATAMUNGE_PLOT_RECONSTRUCTION_BEST_AND_WORST /**< Best half followed by the worst half, worst last. */
} datamunge_plot_ReconstructionSelection;

/** @brief Display options for model reconstruction sheets. */
typedef struct datamunge_plot_ReconstructionOptions {
  const datamunge_text* labels; /**< Optional borrowed sample captions. */
  size_t n_labels; /**< Zero, or one caption per sample. */
  size_t count; /**< Maximum number of samples. */
  datamunge_plot_ReconstructionSelection selection; /**< Ranking rule for choosing samples. */
  datamunge_text title; /**< Optional sheet title. */
  double low; /**< Value displayed as black for input and output images. */
  double high; /**< Value displayed as white, greater than low. */
} datamunge_plot_ReconstructionOptions;

/** @brief Computes the mean squared error of each nonempty input/output pair.
 *  @param input Borrowed rows of finite inputs.
 *  @param count Positive number of input rows.
 *  @param output Borrowed rows of finite outputs, with lengths matching the corresponding inputs.
 *  @param n_output Number of output rows, equal to count.
 *  @param errors Receives count error values. Earlier pairs may be written on failure.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const double input[] = {0, 1}, output[] = {0, 0};
 *  const datamunge_cvec_f64 x = datamunge_cvec_f64_of(input, 2), y = datamunge_cvec_f64_of(output, 2);
 *  double error;
 *  datamunge_plot_reconstruction_errors(&x, 1, &y, 1, &error); // 0.5
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_reconstruction_errors(const datamunge_cvec_f64* input, size_t count,
    const datamunge_cvec_f64* output, size_t n_output, double* errors);

/** @brief Selects reconstruction indices in display order.
 *  @param errors Borrowed errors. NaNs follow numeric values in the ascending rank.
 *  @param count Maximum number requested.
 *  @param select Selection rule. Ascending ties use input order, and worst-first reverses that order.
 *  @param out Receives min(count, errors.size) indices.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double errors[] = {3, 1, 2};
 *  size_t chosen[2];
 *  datamunge_plot_select_reconstructions(datamunge_cvec_f64_of(errors, 3), 2,
 *      DATAMUNGE_PLOT_RECONSTRUCTION_BEST_AND_WORST, chosen); // {1, 0}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_select_reconstructions(datamunge_cvec_f64 errors, size_t count,
    datamunge_plot_ReconstructionSelection select, size_t* out);

/** @brief Draws selected grayscale inputs, reconstructions, and absolute errors.
 *  @param input Borrowed row-major grayscale inputs, one flattened image per row.
 *  @param count Positive number of input images.
 *  @param output Borrowed reconstructed images in the same order.
 *  @param n_output Number of reconstructions, equal to count.
 *  @param height Common positive image height.
 *  @param width Common positive image width.
 *  @param options Sheet settings, or NULL for defaults.
 *  @param out Receives the diagram. Release it with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {0, 1}, y[] = {0, 0};
 *  const datamunge_cvec_f64 original = datamunge_cvec_f64_of(x, 2), rebuilt = datamunge_cvec_f64_of(y, 2);
 *  datamunge_plot_Diagram* diagram;
 *  if (datamunge_plot_reconstructions(&original, 1, &rebuilt, 1, 1, 2, NULL, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_reconstructions(const datamunge_cvec_f64* input, size_t count,
    const datamunge_cvec_f64* output, size_t n_output, size_t height, size_t width,
    const datamunge_plot_ReconstructionOptions* options, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
