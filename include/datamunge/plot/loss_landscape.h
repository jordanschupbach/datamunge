/** @file loss_landscape.h
 *  @brief Native loss slices, filter-normalized directions and contour panels.
 *  C++: datamunge/plot/loss_landscape.hpp.
 */
#ifndef DATAMUNGE_PLOT_LOSS_LANDSCAPE_H
#define DATAMUNGE_PLOT_LOSS_LANDSCAPE_H

#include <datamunge/plot/plot.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A contiguous block of flattened model parameters. */
typedef struct datamunge_plot_ParameterGroup {
  size_t size; /**< Length of this block. */
  bool perturb; /**< Whether this block participates in the direction. */
} datamunge_plot_ParameterGroup;

/** @brief A synchronous evaluation of the supplied parameters.
 *  @param user Caller context.
 *  @param parameters Borrowed point, reused between calls.
 *  @param count Number of parameters.
 *  @param out Receives the loss on success.
 *  @return DATAMUNGE_OK or an error that stops sampling.
 */
typedef datamunge_status (*datamunge_plot_LossAtParameters)(void* user, const double* parameters, size_t count, double* out);

/** @brief A named one-dimensional loss curve. */
typedef struct datamunge_plot_LossCurve {
  datamunge_text name; /**< Legend label. */
  datamunge_cvec_f64 losses; /**< Loss at each alpha. */
} datamunge_plot_LossCurve;

/** @brief Display settings for the loss slices. */
typedef struct datamunge_plot_LossLandscapeOptions {
  datamunge_text loss_label; /**< Loss axis and color-bar label. */
  bool log_scale; /**< Plot log10(loss), requiring positive losses. */
  size_t levels; /**< Number of contour bands, with a minimum of two. */
} datamunge_plot_LossLandscapeOptions;

/** @brief Draws a seeded Gaussian direction with each perturbed block scaled to its weight norm.
 *  @param weights Trained parameters in block order.
 *  @param groups Borrowed blocks covering the weights.
 *  @param count Number of blocks.
 *  @param seed MT19937-64 seed for the polar normal sampler.
 *  @param out Receives weights.size direction values, with unperturbed and zero-norm blocks set to zero.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const double weights[] = {3, 4};
 *  const datamunge_plot_ParameterGroup block = {2, true};
 *  double direction[2];
 *  datamunge_plot_filter_normalized_direction(datamunge_cvec_f64_of(weights, 2), &block, 1, 7, direction);
 *  // The direction has norm 5.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_filter_normalized_direction(datamunge_cvec_f64 weights,
    const datamunge_plot_ParameterGroup* groups, size_t count, uint64_t seed, double* out);

/** @brief Samples loss at theta + alpha * direction in alpha order.
 *  @param loss Loss callback.
 *  @param user Caller context.
 *  @param theta Nonempty center parameter vector.
 *  @param direction Direction vector, equal in length to theta.
 *  @param alphas Step multiples.
 *  @param workspace Scratch array of theta.size doubles, disjoint from the inputs and output.
 *  @param out Receives alphas.size losses. Earlier samples remain written on callback failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or a callback error.
 *  @par Example
 *  @code{.c}
 *  const double theta[] = {1}, direction[] = {1}, alpha[] = {-1, 0, 1};
 *  double workspace[1], result[3];
 *  datamunge_plot_loss_slice(square_loss, NULL, datamunge_cvec_f64_of(theta, 1),
 *      datamunge_cvec_f64_of(direction, 1), datamunge_cvec_f64_of(alpha, 3), workspace, result);
 *  // With square_loss returning p[0] squared, result is {0, 1, 4}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_loss_slice(datamunge_plot_LossAtParameters loss, void* user,
    datamunge_cvec_f64 theta, datamunge_cvec_f64 direction, datamunge_cvec_f64 alphas, double* workspace, double* out);

/** @brief Samples a loss on the plane theta + alpha * first + beta * second.
 *  @param loss Loss callback.
 *  @param user Caller context.
 *  @param theta Nonempty center parameter vector.
 *  @param first First direction vector, equal in length to theta.
 *  @param second Second direction vector, equal in length to theta.
 *  @param alphas First-axis step multiples.
 *  @param betas Second-axis step multiples.
 *  @param workspace Scratch array of theta.size doubles, disjoint from the inputs and output.
 *  @param out Receives alphas.size times betas.size losses in row-major order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or a callback error.
 *  @par Example
 *  @code{.c}
 *  const double theta[] = {0}, direction[] = {1}, steps[] = {0, 1};
 *  const datamunge_cvec_f64 d = datamunge_cvec_f64_of(direction, 1), a = datamunge_cvec_f64_of(steps, 2);
 *  double workspace[1], result[4];
 *  datamunge_plot_loss_surface(square_loss, NULL, datamunge_cvec_f64_of(theta, 1), d, d, a, a, workspace, result);
 *  // With square_loss returning p[0] squared, result is {0, 1, 1, 4}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_loss_surface(datamunge_plot_LossAtParameters loss, void* user,
    datamunge_cvec_f64 theta, datamunge_cvec_f64 first, datamunge_cvec_f64 second,
    datamunge_cvec_f64 alphas, datamunge_cvec_f64 betas, double* workspace, double* out);

/** @brief Builds loss curves and filled contours in two fresh plot builders.
 *  @param left Destination for the 1-D curves.
 *  @param right Destination for the 2-D contours.
 *  @param alphas Contiguous curve coordinates, including zero.
 *  @param count Number of curve coordinates.
 *  @param curves Named curves, one value per alpha.
 *  @param n_curves Positive number of curves.
 *  @param grid_alphas Contiguous increasing first-axis grid values.
 *  @param rows Number of first-axis values, at least two.
 *  @param grid_betas Contiguous increasing second-axis grid values.
 *  @param cols Number of second-axis values, at least two.
 *  @param surface Borrowed grid rows, one per grid alpha and each of length cols.
 *  @param n_surface Number of surface rows, equal to rows. The grid must include (0, 0).
 *  @param options Display settings, or NULL for log scale with 12 bands and label "loss".
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE for a missing first-curve
 *          center, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a builder error. Failure can leave partial layers.
 *  @par Example
 *  @code{.c}
 *  const double axis[] = {0, 1}, values[] = {1, 2};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(values, 2);
 *  const datamunge_cvec_f64 grid[] = {row, row};
 *  const datamunge_plot_LossCurve curve = {datamunge_text_of("fit"), row};
 *  datamunge_plot_loss_landscape(&left, &right, axis, 2, &curve, 1, axis, 2, axis, 2, grid, 2, NULL);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_loss_landscape(datamunge_plot_PlotBuilder* left,
    datamunge_plot_PlotBuilder* right, const double* alphas, size_t count, const datamunge_plot_LossCurve* curves,
    size_t n_curves, const double* grid_alphas, size_t rows, const double* grid_betas, size_t cols,
    const datamunge_cvec_f64* surface, size_t n_surface, const datamunge_plot_LossLandscapeOptions* options);

DATAMUNGE_C_END
#endif
