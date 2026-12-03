/** @file functional_boxplot.h
 *  @brief Modified band depth and the functional boxplot (Sun and Genton 2011) for curves on a
 *         shared grid, and its plot written into a plot builder.
 *
 *  Curves are the rows of a strided matrix view; grid points are its columns.
 *
 *  C++: datamunge/fda/functional_boxplot.hpp (modified_band_depth, FunctionalBoxplot,
 *  functional_boxplot, plot_functional_boxplot) wraps this API.
 */
#ifndef DATAMUNGE_FDA_FUNCTIONAL_BOXPLOT_H
#define DATAMUNGE_FDA_FUNCTIONAL_BOXPLOT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Modified band depth of each curve (C++ modified_band_depth()).
 *  @param curves n x m curves (rows) on a shared grid (columns).
 *  @param depth Receives n depths in (0, 1] (caller buffer of curves.rows elements).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("modified_band_depth: need at least two curves
 *          and one grid point") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_modified_band_depth(datamunge_cmat_f64 curves, double* depth);

/** @brief The parts of a functional boxplot (C++ FunctionalBoxplot); arrays are library-allocated
 *         and released by datamunge_fda_FunctionalBoxplot_clear(). */
typedef struct datamunge_fda_FunctionalBoxplot {
  size_t curve_count;     /**< Curves n (length of depth). */
  size_t grid_size;       /**< Grid points m (length of the pointwise arrays). */
  double* depth;          /**< Modified band depth of each curve. */
  size_t median;          /**< Index of the deepest curve. */
  size_t* central;        /**< Indices of the deepest curves, ascending. */
  size_t n_central;       /**< Number of central indices. */
  double* central_lower;  /**< Pointwise minimum of the central curves. */
  double* central_upper;  /**< Pointwise maximum of the central curves. */
  double* fence_lower;    /**< central_lower - factor (central_upper - central_lower). */
  double* fence_upper;    /**< central_upper + factor (central_upper - central_lower). */
  double* whisker_lower;  /**< Pointwise minimum of the non-outlying curves. */
  double* whisker_upper;  /**< Pointwise maximum of the non-outlying curves. */
  size_t* outliers;       /**< Curves crossing a fence somewhere, ascending. */
  size_t n_outliers;      /**< Number of outliers. */
} datamunge_fda_FunctionalBoxplot;

/** @brief Releases the arrays of a boxplot and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_fda_FunctionalBoxplot_clear(datamunge_fda_FunctionalBoxplot* b);

/** @brief Computes a functional boxplot (C++ functional_boxplot()).
 *  @param curves n x m curves.
 *  @param factor Fence inflation, nonnegative.
 *  @param central_fraction Share of deepest curves in the central region, in (0, 1].
 *  @param out Receives the parts (zeroed on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("functional_boxplot: factor must be nonnegative",
 *          "functional_boxplot: central_fraction must be in (0, 1]", or the modified_band_depth error)
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_functional_boxplot(datamunge_cmat_f64 curves, double factor,
                                                                 double central_fraction,
                                                                 datamunge_fda_FunctionalBoxplot* out);

/** @brief Draws a functional boxplot into a plot (C++ plot_functional_boxplot(), central fraction 0.5).
 *  @param p Builder (normally an empty plot).
 *  @param grid Grid points, one per column.
 *  @param ngrid Number of grid points.
 *  @param curves n x m curves.
 *  @param factor Fence inflation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_functional_boxplot: one grid point per column",
 *          or a functional_boxplot error), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_plot_functional_boxplot(datamunge_plot_PlotBuilder* p,
                                                                      const double* grid, size_t ngrid,
                                                                      datamunge_cmat_f64 curves, double factor);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_FUNCTIONAL_BOXPLOT_H */
