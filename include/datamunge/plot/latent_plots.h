/** @file latent_plots.h
 *  @brief Native latent code interpolation and image lattice diagrams.
 *  C++: datamunge/plot/latent_plots.hpp.
 */
#ifndef DATAMUNGE_PLOT_LATENT_PLOTS_H
#define DATAMUNGE_PLOT_LATENT_PLOTS_H

#include <datamunge/plot/diagram.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Interpolates equally spaced codes between two finite input vectors.
 *  @param from Nonempty starting code.
 *  @param to Ending code of the same length.
 *  @param steps Number of output codes including both endpoints, at least two.
 *  @param spherical Use spherical interpolation, with a linear fallback for degenerate angles.
 *  @param out Receives a row-major matrix of steps codes; release out->data with datamunge_free().
 *             Empty on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double a[] = {1.0, 0.0}, b[] = {0.0, 1.0};
 *  datamunge_mat_f64 codes;
 *  if (datamunge_plot_interpolate_codes(datamunge_cvec_f64_of(a, 2),
 *        datamunge_cvec_f64_of(b, 2), 3, true, &codes) == DATAMUNGE_OK)
 *    datamunge_free(codes.data);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_interpolate_codes(datamunge_cvec_f64 from,
    datamunge_cvec_f64 to, size_t steps, bool spherical, datamunge_mat_f64* out);

/** @brief Draws a labeled latent lattice of grayscale image tiles.
 *  @param images Row-major lattice order, bottom row first, with one row-major tile per entry.
 *  @param count Number of tiles, equal to x.size * y.size.
 *  @param height Pixel rows of each tile.
 *  @param width Pixel columns of each tile.
 *  @param x Horizontal labels, one per lattice column.
 *  @param y Vertical labels, one per lattice row.
 *  @param title Optional diagram title.
 *  @param axes Two axis labels.
 *  @param n_axes Axis label count, exactly two.
 *  @param levels Number of grayscale levels; zero and one select continuous shading.
 *  @param out Receives the owned diagram, released with datamunge_plot_Diagram_free(), or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  With two two-pixel images and their lattice coordinates:
 *  @code{.c}
 *  const datamunge_text names[] = {{"a", 1}, {"b", 1}};
 *  datamunge_plot_Diagram* diagram;
 *  if (datamunge_plot_latent_grid(images, 2, 1, 2, x, y, datamunge_text_of("lattice"),
 *        names, 2, 4, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode
 *  @see datamunge::graphics::plot_latent_grid()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_latent_grid(const datamunge_cvec_f64* images, size_t count,
    size_t height, size_t width, datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_text title,
    const datamunge_text* axes, size_t n_axes, size_t levels, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
