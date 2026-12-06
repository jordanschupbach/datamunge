/** @file fields.h
 *  @brief Native vector fields, fixed-step streamlines and biplot arrows.
 *  C++: datamunge/plot/fields.hpp.
 */
#ifndef DATAMUNGE_PLOT_FIELDS_H
#define DATAMUNGE_PLOT_FIELDS_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief The horizontal and vertical components of a planar vector. */
typedef struct datamunge_plot_FieldVector {
  double u; /**< Horizontal component. */
  double v; /**< Vertical component. */
} datamunge_plot_FieldVector;

/** @brief Evaluates a planar field at (x, y).
 *  @param user Caller context.
 *  @param x Horizontal coordinate.
 *  @param y Vertical coordinate.
 *  @param status Points to DATAMUNGE_OK on entry. Leave it alone on success or set an error to stop sampling.
 *  @return The field vector on success. The result is ignored on failure.
 */
typedef datamunge_plot_FieldVector (*datamunge_plot_VectorField2D)(void* user, double x, double y,
    datamunge_status* status);

/** @brief Owned streamline with both coordinate arrays in one allocation. */
typedef struct datamunge_plot_Streamline {
  double* x; /**< Horizontal samples, freed with datamunge_free(). */
  const double* y; /**< Vertical samples, borrowed from the same allocation as x. */
  size_t count; /**< Samples per axis, including the start. */
} datamunge_plot_Streamline;

/** @brief Draws field arrows sampled at cell centers, dropping nonfinite vectors.
 *  @param plot Destination builder.
 *  @param field Field evaluator, called in row-major order.
 *  @param user Forwarded to the evaluator.
 *  @param box Four values {xmin, xmax, ymin, ymax}, making a finite increasing rectangle.
 *  @param n Cells per axis, with a minimum of two.
 *  @param color Arrow color.
 *  @param fill Fraction of a cell spanned by the longest arrow.
 *  @param out_scale Receives the applied scale on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or an error from the evaluator or builder.
 *  @par Example
 *  With a builder and a constant field callback:
 *  @code{.c}
 *  double scale = 0.0;
 *  datamunge_plot_add_vector_field(&plot, constant, &field, box, 1, ink, 0.75, &scale);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_vector_field(datamunge_plot_PlotBuilder* plot,
    datamunge_plot_VectorField2D field, void* user, const double box[4], size_t n,
    datamunge_plot_RGB color, double fill, double* out_scale);

/** @brief Traces a fixed-step fourth-order Runge–Kutta streamline.
 *  @param field Field evaluator, called four times per attempted step.
 *  @param user Forwarded to the evaluator.
 *  @param start Initial x and y coordinates.
 *  @param box Four values {xmin, xmax, ymin, ymax}. An outside start returns only the start.
 *  @param step Signed integration timestep.
 *  @param max_steps Maximum attempted steps. Leaving the box, stalling or nonfinite results stop early.
 *  @param out Receives the owned path, or an empty result on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing arguments, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or an evaluator error.
 *  @par Example
 *  With a constant field callback:
 *  @code{.c}
 *  datamunge_plot_Streamline path;
 *  if (datamunge_plot_streamline(constant, &field, origin, box, 0.25, 100, &path) == DATAMUNGE_OK)
 *    datamunge_free(path.x);
 *  @endcode
 *  @see datamunge::graphics::streamline()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_streamline(datamunge_plot_VectorField2D field, void* user,
    const double start[2], const double box[4], double step, size_t max_steps, datamunge_plot_Streamline* out);

/** @brief Draws streamlines and forward arrows from cell centers, tracing in both directions.
 *  @param plot Destination builder. Earlier lines remain on a later evaluator or builder error.
 *  @param field Field evaluator.
 *  @param user Forwarded to the evaluator.
 *  @param box Four values {xmin, xmax, ymin, ymax}, making a finite increasing rectangle.
 *  @param n Seeds per axis, with a minimum of one.
 *  @param color Line and arrow color.
 *  @param out_count Receives the number of drawn curves on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or an evaluator or builder error.
 *  @par Example
 *  @code{.c}
 *  size_t drawn = 0;
 *  datamunge_plot_add_streamlines(&plot, constant, &field, box, 2, ink, &drawn);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_streamlines(datamunge_plot_PlotBuilder* plot,
    datamunge_plot_VectorField2D field, void* user, const double box[4], size_t n,
    datamunge_plot_RGB color, size_t* out_count);

/** @brief Scales the longest loading to reach share of the largest score radius.
 *  @param scores Two-column score coordinates, one observation per row.
 *  @param loadings Two-column loading coordinates, one variable per row.
 *  @param share Desired fraction of the score radius.
 *  @return The scale, or one when either set has no positive radius.
 *  @par Example
 *  @code{.c}
 *  const double scores[] = {3, 4, 0, 1}, loads[] = {0.6, 0.8};
 *  const datamunge_cmat_f64 score_view = datamunge_cmat_f64_of(scores, 2, 2);
 *  const datamunge_cmat_f64 load_view = datamunge_cmat_f64_of(loads, 1, 2);
 *  double scale = datamunge_plot_biplot_scale(score_view, load_view, 0.5); // 2.5
 *  @endcode
 */
DATAMUNGE_C_API double datamunge_plot_biplot_scale(datamunge_cmat_f64 scores, datamunge_cmat_f64 loadings, double share);

/** @brief Draws labeled loading arrows from the origin.
 *  @param plot Destination builder.
 *  @param loadings Two-column loading coordinates, one per row.
 *  @param labels One label per loading.
 *  @param n_labels Number of labels.
 *  @param scale Multiplier for each loading.
 *  @param color Arrow and label color.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched input,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text name = datamunge_text_of("Loading");
 *  datamunge_plot_add_biplot_arrows(&plot, load_view, &name, 1, 2.5, ink);
 *  @endcode
 *  @see datamunge_plot_biplot_scale(), datamunge::graphics::add_biplot_arrows()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_biplot_arrows(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 loadings, const datamunge_text* labels, size_t n_labels, double scale, datamunge_plot_RGB color);

DATAMUNGE_C_END
#endif
