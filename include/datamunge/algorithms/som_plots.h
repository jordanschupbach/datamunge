/** @file som_plots.h
 *  @brief Self-organizing map graphics in C: the U-matrix (mean distance of each unit's codebook
 *         vector to its grid neighbours), hit counts, and their heatmaps, plus one heatmap per
 *         input dimension (component planes).
 *
 *  The codebook is passed as a datamunge_algorithms_SOMCodebookView: one row view per unit, so
 *  the C++ checks on its shape keep their order and messages.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, the errors of
 *  datamunge_algorithms_som_bmu() and datamunge_algorithms_som_check_model(), plot verb and
 *  colour-scale errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/algorithms/som_plots.hpp (som_u_matrix(), som_hit_counts(), plot_som_u_matrix(),
 *  plot_som_component_planes(), which lays the planes out in an RLayout, plot_som_hits()) wraps
 *  this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SOM_PLOTS_H
#define DATAMUNGE_ALGORITHMS_SOM_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed SOM codebook (C++ `SelfOrganizingMap`): unit r * cols + c holds the
 *         codebook vector of grid cell (r, c). */
typedef struct datamunge_algorithms_SOMCodebookView {
  size_t rows;                      /**< Grid rows. */
  size_t cols;                      /**< Grid columns. */
  size_t dim;                       /**< Input dimension. */
  const datamunge_cvec_f64* weights; /**< One codebook vector per unit. */
  size_t n_weights;                 /**< Number of codebook vectors (rows * cols when valid). */
} datamunge_algorithms_SOMCodebookView;

/** @brief Mean Euclidean distance of each unit to its 4-neighbours on the grid (som_u_matrix()).
 *  @param som The map.
 *  @param out Receives rows * cols values, row-major (library-allocated; release with
 *         datamunge_free()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("som plots: codebook size disagrees with the
 *          grid", "som plots: codebook vector of the wrong dimension", "som_u_matrix: need at
 *          least two units"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_u_matrix(const datamunge_algorithms_SOMCodebookView* som,
                                                                  double** out);

/** @brief Number of inputs whose best-matching unit is each grid cell (som_hit_counts()).
 *  @param som The map.
 *  @param data The inputs.  @param n Number of inputs.
 *  @param out Receives rows * cols counts, row-major (library-allocated; release with
 *         datamunge_free()).
 *  @return DATAMUNGE_OK, the shape errors of datamunge_algorithms_som_u_matrix(), the errors of
 *          datamunge_algorithms_som_bmu() (DATAMUNGE_INVALID_ARGUMENT "SOM: ragged input" for an
 *          input of the wrong length), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_hit_counts(const datamunge_algorithms_SOMCodebookView* som,
                                                                    const datamunge_cvec_f64* data, size_t n,
                                                                    size_t** out);

/** @brief The U-matrix as a heatmap with a "distance" colour bar (plot_som_u_matrix()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param som The map.
 *  @return DATAMUNGE_OK or an error of datamunge_algorithms_som_u_matrix(), colour-scale and
 *          heatmap errors. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_som_u_matrix(datamunge_plot_PlotBuilder* p,
                                                                       const datamunge_algorithms_SOMCodebookView* som);

/** @brief Validates the component-plane figure and returns its grid (plot_som_component_planes()):
 *         @p columns columns (all dimensions when 0, at most dim).
 *  @param som The map.
 *  @param n_names Number of dimension names (0 for "x1", "x2", ...).
 *  @param columns Requested columns.
 *  @param layout_rows Receives the grid rows (0 when dim is 0).
 *  @param layout_cols Receives the grid columns (0 when dim is 0).
 *  @return DATAMUNGE_OK, the shape errors, DATAMUNGE_INVALID_ARGUMENT ("plot_som_component_planes:
 *          one name per dimension"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_som_component_grid(const datamunge_algorithms_SOMCodebookView* som,
                                                                        size_t n_names, size_t columns,
                                                                        size_t* layout_rows, size_t* layout_cols);

/** @brief Component plane @p k: input dimension k of every codebook vector as a heatmap.
 *  @param p The plot to write into (normally an empty plot).
 *  @param som The map.
 *  @param names Dimension names (NULL / 0 for "x1", "x2", ...).  @param n_names Their number.
 *  @param k The dimension.
 *  @return DATAMUNGE_OK, the errors of datamunge_algorithms_som_component_grid(),
 *          DATAMUNGE_OUT_OF_RANGE ("plot_som_component_planes: dimension out of range"),
 *          colour-scale and heatmap errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_som_component_plane(
    datamunge_plot_PlotBuilder* p, const datamunge_algorithms_SOMCodebookView* som, const datamunge_text* names,
    size_t n_names, size_t k);

/** @brief Hit counts as an annotated heatmap; with labels, each used cell also shows its majority
 *         class (smallest label on ties) and the subtitle the purity (plot_som_hits()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param som The map.
 *  @param data The inputs.  @param n Number of inputs.
 *  @param labels One class per input (NULL / 0 for none).  @param n_labels Their number.
 *  @return DATAMUNGE_OK, the shape errors, DATAMUNGE_INVALID_ARGUMENT ("plot_som_hits: one label
 *          per input"), the errors of datamunge_algorithms_som_hit_counts(), colour-scale and
 *          heatmap errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_som_hits(datamunge_plot_PlotBuilder* p,
                                                                   const datamunge_algorithms_SOMCodebookView* som,
                                                                   const datamunge_cvec_f64* data, size_t n,
                                                                   const int* labels, size_t n_labels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SOM_PLOTS_H */
