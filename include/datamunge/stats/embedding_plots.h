/** @file embedding_plots.h
 *  @brief Annotated embedding scatter plots, neighbourhood and Shepard diagnostics, dimension
 *         selection, neighbour graphs, Procrustes alignment, optimisation traces, eigen spectra,
 *         projection contours and diffusion-map figures, written into plot builders.
 *
 *  C++: datamunge/stats/embedding_plots.hpp wraps this API. Figures that are a C++ `RLayout`
 *  take one builder per panel here; the C++ wrapper assembles the layout.
 */
#ifndef DATAMUNGE_STATS_EMBEDDING_PLOTS_H
#define DATAMUNGE_STATS_EMBEDDING_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ annotated embedding */

/** @brief Options of datamunge_stats_plot_embedding_annotated() (C++ `EmbeddingPlotOptions`);
 *         arrays are borrowed. */
typedef struct datamunge_stats_EmbeddingPlotOptions {
  const datamunge_text* groups;       /**< Categorical colouring, one per point (NULL / 0 for none). */
  size_t n_groups;                    /**< Number of groups entries. */
  const double* values;               /**< Continuous colouring, one per point (used when there are no groups). */
  size_t n_values;                    /**< Number of values. */
  datamunge_text value_label;         /**< Colour-bar title for values. */
  const datamunge_text* point_labels; /**< Text per point. */
  size_t n_point_labels;              /**< Number of point labels. */
  const size_t* label_points;         /**< Indices of points to label. */
  size_t n_label_points;              /**< Number of labelled points. */
  bool hulls;                         /**< Draw the convex hull of each group. */
  bool density_contours;              /**< Draw a kernel-density contour of each group at half its peak. */
  size_t column_x;                    /**< Embedding column on the x axis. */
  size_t column_y;                    /**< Embedding column on the y axis. */
  datamunge_text title;               /**< Plot title. */
  datamunge_text x_label;             /**< X-axis label; empty uses "dimension i". */
  datamunge_text y_label;             /**< Y-axis label; empty uses "dimension j". */
  const double* window;               /**< Fixed window {x0, x1, y0, y1}; NULL / 0 fits the data. */
  size_t n_window;                    /**< Number of window entries (0 or 4). */
} datamunge_stats_EmbeddingPlotOptions;

/** @brief Defaults: no annotations, columns 0 and 1, title "Embedding".
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_EmbeddingPlotOptions datamunge_stats_EmbeddingPlotOptions_default(void);

/** @brief Two columns of an embedding with group or value colouring, labels, hulls and density
 *         contours (C++ plot_embedding_annotated()).
 *  @param p Builder (normally an empty plot).
 *  @param embedding Points (rows) by dimensions.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_embedding_annotated: embedding column out
 *          of range", "... one group per point", "... one value per point", "... one label per
 *          point", "... labelled points need point_labels and valid indices", "... window needs {x0,
 *          x1, y0, y1}", "... values must be finite", hull, contour, limit or verb errors) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_embedding_annotated(
    datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 embedding, const datamunge_stats_EmbeddingPlotOptions* options);

/** @brief One named embedding (C++ `NamedEmbedding`), borrowed. */
typedef struct datamunge_stats_NamedEmbedding {
  datamunge_text name;          /**< Legend or panel name. */
  datamunge_cmat_f64 embedding; /**< Points in the same row order as the data. */
} datamunge_stats_NamedEmbedding;

/** @brief Trustworthiness and continuity against k = 1 ... max_k, one line per embedding (C++
 *         plot_neighbourhood_quality(), which places the two panels side by side).
 *  @param trust Receives the trustworthiness panel.
 *  @param cont Receives the continuity panel.
 *  @param data Original points.
 *  @param embeddings Embeddings to compare.
 *  @param n_embeddings Their number.
 *  @param max_k Largest neighbourhood size.
 *  @param report_k Neighbourhood size named in the subtitles (clamped to [1, max_k]).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_neighbourhood_quality: no embeddings",
 *          neighbourhood-quality errors), a builder error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_neighbourhood_quality(
    datamunge_plot_PlotBuilder* trust, datamunge_plot_PlotBuilder* cont, datamunge_cmat_f64 data,
    const datamunge_stats_NamedEmbedding* embeddings, size_t n_embeddings, size_t max_k, size_t report_k);

/** @brief Heatmap of log(1 + count) over the top-left block of a co-ranking matrix (C++
 *         plot_co_ranking()).
 *  @param p Builder (normally an empty plot).
 *  @param q Square co-ranking matrix.
 *  @param max_rank Ranks shown (1 ... rows of q).
 *  @param title Plot title.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_co_ranking: Q must be square",
 *          "plot_co_ranking: max_rank out of range", colour-scale or heatmap errors) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_co_ranking(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 q,
                                                                size_t max_rank, datamunge_text title);

/* ------------------------------------------------------------------ Shepard diagram */

/** @brief Pairwise distances behind a Shepard diagram (C++ `ShepardDiagram`). Release the arrays
 *         with datamunge_stats_ShepardDiagram_free(). */
typedef struct datamunge_stats_ShepardDiagram {
  double* data_distance;     /**< Distance in the data per pair (i < j, row-major); datamunge_alloc. */
  double* embedded_distance; /**< Distance in the embedding, same pairs; datamunge_alloc. */
  double* disparity;         /**< Isotonic fit of embedded on data distance; datamunge_alloc. */
  size_t count;              /**< Number of pairs. */
  double stress1;            /**< Kruskal's stress-1 against the isotonic fit. */
  double spearman;           /**< Spearman rank correlation (average ranks for ties). */
} datamunge_stats_ShepardDiagram;

/** @brief Releases the arrays of @p diagram (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_ShepardDiagram_free(datamunge_stats_ShepardDiagram* diagram);

/** @brief Pairwise distances, monotone fit, stress-1 and rank correlation (C++ shepard_diagram()).
 *  @param data Original points.
 *  @param embedding Embedded points in the same order.
 *  @param out Receives the diagram.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("shepard_diagram: data and embedding have
 *          different row counts", "shepard_diagram: need at least three rows", isotonic errors) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_shepard_diagram(datamunge_cmat_f64 data, datamunge_cmat_f64 embedding,
                                                                datamunge_stats_ShepardDiagram* out);

/** @brief Shepard diagram with the isotonic fit (C++ plot_shepard_diagram()).
 *  @param p Builder (normally an empty plot).
 *  @param data Original points.
 *  @param embedding Embedded points.
 *  @param title Plot title.
 *  @return As datamunge_stats_shepard_diagram(), or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_shepard_diagram(datamunge_plot_PlotBuilder* p,
                                                                     datamunge_cmat_f64 data,
                                                                     datamunge_cmat_f64 embedding, datamunge_text title);

/** @brief One Shepard diagram per embedding, titled by name (C++ plot_shepard_comparison()).
 *  @param panels One builder per embedding.
 *  @param data Original points.
 *  @param embeddings Embeddings.
 *  @param n_embeddings Their number (and the number of panels).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_shepard_comparison: no embeddings", as
 *          datamunge_stats_plot_shepard_diagram()) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_shepard_comparison(
    datamunge_plot_PlotBuilder* const* panels, datamunge_cmat_f64 data, const datamunge_stats_NamedEmbedding* embeddings,
    size_t n_embeddings);

/* ------------------------------------------------------------------ dimension selection */

/** @brief Euclidean distances between all rows (C++ euclidean_distances()).
 *  @param points Points, one per row.
 *  @param out Receives the n x n row-major distances (zero diagonal).
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_stats_euclidean_distances(datamunge_cmat_f64 points, double* out);

/** @brief Residual variance and stress-1 of each embedding against reference distances (C++
 *         dimension_fit()).
 *  @param reference Symmetric n x n distances.
 *  @param embeddings Embeddings, each with n rows.
 *  @param n_embeddings Their number.
 *  @param dimension Receives each embedding's column count (n_embeddings entries).
 *  @param residual_variance Receives 1 - R^2 per embedding.
 *  @param stress1 Receives stress-1 per embedding.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("dimension_fit: reference distances must be
 *          square", "dimension_fit: no embeddings", "dimension_fit: embedding row count differs from
 *          the reference", isotonic errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_dimension_fit(datamunge_cmat_f64 reference,
                                                              const datamunge_cmat_f64* embeddings, size_t n_embeddings,
                                                              size_t* dimension, double* residual_variance,
                                                              double* stress1);

/** @brief One method's curve for datamunge_stats_plot_dimension_selection() (C++
 *         `NamedDimensionFit`), borrowed. */
typedef struct datamunge_stats_NamedDimensionFit {
  datamunge_text name;              /**< Legend name. */
  const size_t* dimension;          /**< Embedding dimensions. */
  size_t n_dimension;               /**< Number of dimensions. */
  const double* residual_variance;  /**< Residual variance per dimension. */
  size_t n_residual_variance;       /**< Number of residual variances. */
  const double* stress1;            /**< Stress-1 per dimension. */
  size_t n_stress1;                 /**< Number of stress values. */
} datamunge_stats_NamedDimensionFit;

/** @brief Residual variance and stress-1 against dimension, one line per method (C++
 *         plot_dimension_selection()).
 *  @param residual Receives the residual-variance panel.
 *  @param stress Receives the stress panel.
 *  @param fits Curves.
 *  @param n_fits Their number.
 *  @param threshold Residual-variance level for the subtitle and guide line.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_dimension_selection: no curves",
 *          "plot_dimension_selection: empty curve", verb errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_dimension_selection(datamunge_plot_PlotBuilder* residual,
                                                                         datamunge_plot_PlotBuilder* stress,
                                                                         const datamunge_stats_NamedDimensionFit* fits,
                                                                         size_t n_fits, double threshold);

/* ------------------------------------------------------------------ neighbour graph */

/** @brief A symmetric k-nearest-neighbour graph (C++ `NeighbourGraph`). */
typedef struct datamunge_stats_NeighbourGraph {
  size_t k;           /**< Neighbours per point. */
  size_t* edges;      /**< Undirected edges as pairs (i, j), i < j, sorted: 2 * edge_count entries. */
  size_t edge_count;  /**< Number of edges. */
  size_t components;  /**< Connected components. */
} datamunge_stats_NeighbourGraph;

/** @brief Releases the edges of a graph made by datamunge_stats_neighbour_graph() (NULL allowed)
 *         and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_NeighbourGraph_free(datamunge_stats_NeighbourGraph* graph);

/** @brief Union k-nearest-neighbour graph (Euclidean, ties broken by row order) (C++
 *         neighbour_graph()).
 *  @param points Points, one per row.
 *  @param k Neighbours per point, 1 <= k < n.
 *  @param out Receives the graph (edges allocated with datamunge_alloc).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("neighbour_graph: k must satisfy 1 <= k < n")
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_neighbour_graph(datamunge_cmat_f64 points, size_t k,
                                                                datamunge_stats_NeighbourGraph* out);

/** @brief Options of datamunge_stats_plot_neighbour_graph() (C++ `NeighbourGraphPlotOptions`). */
typedef struct datamunge_stats_NeighbourGraphPlotOptions {
  const double* values;    /**< Optional point colouring (viridis), one per point. */
  size_t n_values;         /**< Number of values. */
  double long_edge_factor; /**< Edges longer than this multiple of the median are drawn in orange. */
  datamunge_text title;    /**< Plot title. */
  datamunge_text x_label;  /**< X-axis label. */
  datamunge_text y_label;  /**< Y-axis label. */
} datamunge_stats_NeighbourGraphPlotOptions;

/** @brief Defaults: no values, factor 4, "Neighbour graph", "dimension 1", "dimension 2".
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_NeighbourGraphPlotOptions datamunge_stats_NeighbourGraphPlotOptions_default(void);

/** @brief A neighbour graph drawn on a two-dimensional view (C++ plot_neighbour_graph()).
 *  @param p Builder (normally an empty plot).
 *  @param view Points, n x (>= 2).
 *  @param graph Graph over the same points (borrowed).
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_neighbour_graph: view needs two columns",
 *          "... one value per point", "... edge index out of range", verb errors) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_neighbour_graph(
    datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 view, const datamunge_stats_NeighbourGraph* graph,
    const datamunge_stats_NeighbourGraphPlotOptions* options);

/* ------------------------------------------------------------------ Procrustes and grids */

/** @brief Transform of datamunge_stats_procrustes_2d() (C++ `Procrustes2D` without the points). */
typedef struct datamunge_stats_Procrustes2D {
  double rotation_degrees; /**< Rotation applied, counter-clockwise, after any reflection. */
  bool reflected;          /**< Whether the second axis was flipped first. */
  double scale;            /**< Scale factor applied. */
  double residual;         /**< Procrustes statistic m^2 in [0, 1]. */
  double size_ratio;       /**< RMS size of the centred reference over that of the centred embedding. */
} datamunge_stats_Procrustes2D;

/** @brief Best similarity transform of the first two columns of @p embedding onto @p reference
 *         (C++ procrustes_2d()).
 *  @param embedding Points to move, n x (>= 2).
 *  @param reference Target points, n x (>= 2).
 *  @param aligned Receives the n x 2 row-major aligned points.
 *  @param out Receives the transform.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("procrustes_2d: row counts differ",
 *          "procrustes_2d: need at least two rows and two columns"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_procrustes_2d(datamunge_cmat_f64 embedding, datamunge_cmat_f64 reference,
                                                              double* aligned, datamunge_stats_Procrustes2D* out);

/** @brief Options of datamunge_stats_plot_embedding_grid() (C++ `EmbeddingGridOptions`). */
typedef struct datamunge_stats_EmbeddingGridOptions {
  const datamunge_text* groups; /**< Categorical colouring (NULL / 0 for none). */
  size_t n_groups;              /**< Number of groups entries. */
  const double* values;         /**< Continuous colouring (used when there are no groups). */
  size_t n_values;              /**< Number of values. */
  datamunge_text value_label;   /**< Colour-bar title. */
  bool align;                   /**< Procrustes-align every panel to the first. */
  datamunge_cmat_f64 data;      /**< Original points; rows > 0 adds T(k) to each subtitle. */
  size_t k;                     /**< Neighbourhood size for T(k). */
} datamunge_stats_EmbeddingGridOptions;

/** @brief Defaults: no colouring, aligned, no data, k = 10.
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_EmbeddingGridOptions datamunge_stats_EmbeddingGridOptions_default(void);

/** @brief One annotated panel per embedding, optionally Procrustes-aligned to the first (C++
 *         plot_embedding_grid(), which arranges the panels in a grid).
 *  @param panels One builder per embedding.
 *  @param embeddings Embeddings in display order.
 *  @param n_embeddings Their number.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_embedding_grid: no embeddings",
 *          "plot_embedding_grid: embeddings have different row counts", Procrustes,
 *          trustworthiness or annotated-plot errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_embedding_grid(
    datamunge_plot_PlotBuilder* const* panels, const datamunge_stats_NamedEmbedding* embeddings, size_t n_embeddings,
    const datamunge_stats_EmbeddingGridOptions* options);

/* ------------------------------------------------------------------ optimisation trace */

/** @brief A borrowed optimisation trace (C++ `OptimizationTrace`). */
typedef struct datamunge_stats_OptimizationTraceView {
  datamunge_text loss_name;            /**< Name of the loss. */
  const size_t* iteration;             /**< Steps of the loss values. */
  size_t n_iteration;                  /**< Number of steps. */
  const double* loss;                  /**< Loss values. */
  size_t n_loss;                       /**< Number of loss values. */
  const size_t* snapshot_iteration;    /**< Steps of the snapshots. */
  size_t n_snapshot_iteration;         /**< Number of snapshot steps. */
  const datamunge_cmat_f64* snapshots; /**< Embeddings. */
  size_t n_snapshots;                  /**< Number of snapshots. */
  size_t phase_change;                 /**< Step of the phase change; 0 for none. */
  datamunge_text phase_label;          /**< Label of the phase change. */
} datamunge_stats_OptimizationTraceView;

/** @brief Loss against iteration, then one panel per snapshot (C++ plot_optimization_trace(),
 *         which arranges the panels in a grid).
 *  @param panels 1 + n_snapshots builders: the loss panel, then the snapshots.
 *  @param trace The trace.
 *  @param groups Optional group per point for the snapshot panels.
 *  @param n_groups Number of groups entries.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_optimization_trace: need aligned,
 *          non-empty iteration and loss", "plot_optimization_trace: snapshots and snapshot_iteration
 *          differ in length", annotated-plot errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_optimization_trace(
    datamunge_plot_PlotBuilder* const* panels, const datamunge_stats_OptimizationTraceView* trace,
    const datamunge_text* groups, size_t n_groups);

/* ------------------------------------------------------------------ spectra and projections */

/** @brief Eigenvalue shares as bars with the cumulative share (C++ plot_eigen_spectrum()).
 *  @param p Builder (normally an empty plot).
 *  @param eigenvalues Eigenvalues in decreasing order.
 *  @param n Their number.
 *  @param shown Leading eigenvalues drawn (clamped to [1, n]).
 *  @param explained Leading eigenvalues named in the subtitle (clamped to [1, n]).
 *  @param title Plot title.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_eigen_spectrum: no eigenvalues",
 *          "plot_eigen_spectrum: eigenvalues must be finite", "plot_eigen_spectrum: no positive
 *          eigenvalue") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_eigen_spectrum(datamunge_plot_PlotBuilder* p, const double* eigenvalues,
                                                                    size_t n, size_t shown, size_t explained,
                                                                    datamunge_text title);

/** @brief Batch projector: maps @p points (m x 2) to m x k component scores.
 *  @param user Caller data.
 *  @param points The input points.
 *  @param scores Receives the row-major scores, allocated with datamunge_alloc (released by the
 *         caller of the projector with datamunge_free).
 *  @param rows Receives the number of score rows.
 *  @param cols Receives the number of components.
 *  @return DATAMUNGE_OK or an error, which is passed on. */
typedef datamunge_status (*datamunge_stats_BatchProjector)(void* user, datamunge_cmat_f64 points, double** scores,
                                                           size_t* rows, size_t* cols);

/** @brief Filled contours of each requested component's score over a padded grid, with the data on
 *         top (C++ plot_projection_contours(), which places the panels side by side).
 *  @param panels One builder per component.
 *  @param project Batch projector, called once with the resolution^2 grid points.
 *  @param user Passed to @p project.
 *  @param x First input coordinate of the data.
 *  @param y Second input coordinate.
 *  @param n Number of data points (x and y entries).
 *  @param ny Number of y entries (must equal n).
 *  @param components Component indices.
 *  @param n_components Their number (and the number of panels).
 *  @param groups Optional group per data point.
 *  @param n_groups Number of groups entries.
 *  @param resolution Grid points per axis (at least 3 are used).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_projection_contours: x and y must be
 *          non-empty and equal in length", "... no components", "... one group per point", "...
 *          projector returned the wrong number of rows", "... component out of range", colour-scale
 *          or contour errors), a projector error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_projection_contours(
    datamunge_plot_PlotBuilder* const* panels, datamunge_stats_BatchProjector project, void* user, const double* x,
    size_t n, const double* y, size_t ny, const size_t* components, size_t n_components, const datamunge_text* groups,
    size_t n_groups, size_t resolution);

/* ------------------------------------------------------------------ diffusion maps */

/** @brief lambda_k^t against mode k, one line per time (C++ plot_diffusion_decay()).
 *  @param p Builder (normally an empty plot).
 *  @param eigenvalues Eigenvalues in [0, 1], decreasing.
 *  @param n Their number.
 *  @param times Diffusion times (nonnegative).
 *  @param n_times Their number.
 *  @param delta Relative threshold in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_diffusion_decay: need eigenvalues and
 *          times", "... delta must be in (0, 1)", "... eigenvalues must be in [0, 1]", "... times
 *          must be nonnegative") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_diffusion_decay(datamunge_plot_PlotBuilder* p, const double* eigenvalues,
                                                                     size_t n, const double* times, size_t n_times,
                                                                     double delta);

/** @brief Diffusion coordinates of the first two modes at several times on shared axes (C++
 *         plot_diffusion_coordinates(), which places the panels side by side).
 *  @param panels One builder per time.
 *  @param base_coordinates Coordinates at time 0, n x (>= 2).
 *  @param eigenvalues Eigenvalues of those modes (at least two).
 *  @param n_eigenvalues Their number.
 *  @param times Diffusion times.
 *  @param n_times Their number (and the number of panels).
 *  @param groups Optional group per point.
 *  @param n_groups Number of groups entries.
 *  @param values Optional continuous colouring (used when there are no groups).
 *  @param n_values Number of values.
 *  @param value_label Colour-bar title.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_diffusion_coordinates: need two
 *          coordinates and two eigenvalues", "... no times", "... one group per point", "... one value
 *          per point", "... times must be nonnegative", annotated-plot errors) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_diffusion_coordinates(
    datamunge_plot_PlotBuilder* const* panels, datamunge_cmat_f64 base_coordinates, const double* eigenvalues,
    size_t n_eigenvalues, const double* times, size_t n_times, const datamunge_text* groups, size_t n_groups,
    const double* values, size_t n_values, datamunge_text value_label);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EMBEDDING_PLOTS_H */
