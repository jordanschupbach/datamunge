/** @file isomap.h
 *  @brief Union-kNN graphs and geodesic embeddings. C++: datamunge/stats/isomap.hpp.
 *
 *  @anchor isomap_c_example
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 1, 0}, y[] = {0, 0, 1, 1};
 *  const double* columns[] = {x, y};
 *  const datamunge_stats_DistanceMetric metric = DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN;
 *  datamunge_stats_IsomapGraph g = {0};
 *  datamunge_stats_IsomapFit fit = {0};
 *  if (datamunge_stats_isomap_check(2, 2, metric) == DATAMUNGE_OK &&
 *      datamunge_stats_isomap_graph(columns, NULL, 2, 4, 2, metric, &g) == DATAMUNGE_OK) {
 *    datamunge_cvec_sz neighbors[4];
 *    for (size_t i = 0; i < 4; ++i) neighbors[i] = datamunge_cvec_sz_of(g.neighbors + 2 * i, 2);
 *    const datamunge_stats_IsomapGraphView graph = {
 *      datamunge_cmat_f64_of(g.feature_values, 4, 2), datamunge_cmat_f64_of(g.distances, 4, 4),
 *      datamunge_cmat_f64_of(g.adjacency, 4, 4), datamunge_cvec_sz_of(g.kept_rows, 4),
 *      neighbors, datamunge_cvec_sz_of(g.component_labels, 4), g.components, g.n_neighbors
 *    };
 *    datamunge_stats_IsomapGraphSummary summary;
 *    datamunge_stats_IsomapEdge edges[4];
 *    if (datamunge_stats_isomap_graph_summary(&graph, &summary) == DATAMUNGE_OK &&
 *        datamunge_stats_isomap_edges(&graph, edges, 4) == DATAMUNGE_OK)
 *      printf("%zu\n", summary.edges); // 4
 *    if (datamunge_stats_fit_isomap(graph.adjacency, g.components, 2, &fit) == DATAMUNGE_OK) {
 *      const datamunge_cmat_f64 geodesic = datamunge_cmat_f64_of(fit.geodesic, 4, 4);
 *      const datamunge_cmat_f64 embedding = datamunge_cmat_f64_of(fit.embedding, 4, 2);
 *      const datamunge_cvec_f64 eigen = datamunge_cvec_f64_of(fit.eigenvalues, 4);
 *      datamunge_stats_IsomapSpectrumRow spectrum[4];
 *      datamunge_stats_IsomapDimensionRow diagnostic[2];
 *      datamunge_stats_IsomapPair pairs[6];
 *      datamunge_stats_IsomapReference reference;
 *      datamunge_stats_isomap_spectrum(eigen, spectrum);
 *      datamunge_stats_isomap_dimension_diagnostics(geodesic, embedding, eigen, diagnostic);
 *      datamunge_stats_isomap_pairs(&graph, geodesic, embedding, 0, pairs, 6);
 *      if (datamunge_stats_isomap_reference(&graph, geodesic, embedding, graph.features, &reference) == DATAMUNGE_OK)
 *        printf("%zu\n", reference.pairs); // 6
 *      datamunge_plot_RPlot* plot = NULL;
 *      if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *        datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *        datamunge_stats_isomap_plot_graph(&builder, &graph, 0, 1, datamunge_text_of("x"), datamunge_text_of("y"));
 *        datamunge_stats_isomap_plot_embedding(&builder, embedding, 0, 1, NULL, 0);
 *        datamunge_stats_isomap_plot_shepard(&builder, geodesic, embedding, 0);
 *        datamunge_plot_RPlot_free(plot);
 *      }
 *    }
 *  }
 *  datamunge_stats_IsomapFit_clear(&fit);
 *  datamunge_stats_IsomapGraph_clear(&g);
 *  @endcode
 */
#ifndef DATAMUNGE_STATS_ISOMAP_H
#define DATAMUNGE_STATS_ISOMAP_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Owned graph. All matrices are row-major and align to the retained rows.
 *  @par Example
 *  See @ref isomap_c_example.
 */
typedef struct datamunge_stats_IsomapGraph {
  size_t rows;               /**< Number of retained rows, n. */
  size_t features;           /**< Number of selected columns, p. */
  size_t n_neighbors;        /**< Number of directed neighbours per row, k. */
  size_t components;         /**< Number of connected components. */
  size_t* kept_rows;         /**< n original zero-based row indices. */
  double* feature_values;    /**< n by p complete features. */
  double* distances;         /**< n by n ambient distances. */
  double* adjacency;         /**< n by n union weights, infinity for a nonedge. */
  size_t* neighbors;        /**< n by k directed indices, nearest first. */
  size_t* component_labels; /**< n component IDs, numbered by first member. */
  size_t* component_sizes;  /**< One size per component. */
} datamunge_stats_IsomapGraph;

/** @brief Owned Isomap eigensystem, distances, and coordinates.
 *  @par Example
 *  See @ref isomap_c_example.
 */
typedef struct datamunge_stats_IsomapFit {
  size_t rows;            /**< Number of fitted rows, n. */
  size_t dimensions;      /**< Number of coordinate columns, d. */
  double* geodesic;        /**< n by n row-major shortest distances. */
  double* gram;            /**< n by n row-major centred Gram matrix. */
  double* eigenvalues;     /**< n descending signed eigenvalues. */
  double* embedding;       /**< n by d row-major coordinates. */
  double goodness_of_fit;  /**< Fraction of positive inertia retained. */
} datamunge_stats_IsomapFit;

/** @brief Borrowed graph views for diagnostics.
 *  @par Example
 *  See @ref isomap_c_example.
 */
typedef struct datamunge_stats_IsomapGraphView {
  datamunge_cmat_f64 features;       /**< Complete features. */
  datamunge_cmat_f64 distances;      /**< Ambient distances. */
  datamunge_cmat_f64 adjacency;      /**< Union weights. */
  datamunge_cvec_sz kept_rows;       /**< Original row indices. */
  const datamunge_cvec_sz* neighbors; /**< One directed list per retained row, used for edge tables. */
  datamunge_cvec_sz component_labels; /**< One component ID per retained row. */
  size_t components;                /**< Number of connected components. */
  size_t n_neighbors;               /**< Directed neighbour count used in construction. */
} datamunge_stats_IsomapGraphView;

/** @brief Connectivity and edge lengths of a union graph.
 *  @par Example
 *  See @ref isomap_c_example.
 */
typedef struct datamunge_stats_IsomapGraphSummary {
  size_t edges;       /**< Number of undirected edges. */
  size_t min_degree;  /**< Minimum vertex degree. */
  size_t max_degree;  /**< Maximum vertex degree. */
  double mean_degree; /**< Mean vertex degree. */
  double longest;     /**< Largest edge weight, or zero for no edges. */
} datamunge_stats_IsomapGraphSummary;

/** @brief One undirected graph edge.
 *  @par Example
 *  See @ref isomap_c_example.
 */
typedef struct datamunge_stats_IsomapEdge {
  size_t row_i;     /**< Original index of first endpoint. */
  size_t row_j;     /**< Original index of second endpoint. */
  double distance;  /**< Edge length. */
  double mutual;    /**< One if selected by both endpoints. */
} datamunge_stats_IsomapEdge;

/** @brief One spectral diagnostic row, aligned to the descending eigenvalues.
 *  @par Example
 *  See @ref isomap_c_example.
 */
typedef struct datamunge_stats_IsomapSpectrumRow {
  double positive_share;       /**< Fraction of the positive inertia for this eigenvalue. */
  double cumulative_share;     /**< Positive inertia fraction through this eigenvalue. */
  double significant_negative; /**< One when below -1e-10 times the largest magnitude. */
} datamunge_stats_IsomapSpectrumRow;

/** @brief One distance and spectral diagnostic row for an embedding prefix.
 *  @par Example
 *  See @ref isomap_c_example.
 */
typedef struct datamunge_stats_IsomapDimensionRow {
  double gof_positive;       /**< Retained fraction of positive inertia. */
  double negative_mass;      /**< Fraction of absolute inertia that is negative. */
  double relative_strain;    /**< Gram residual norm divided by original Gram norm. */
  double geodesic_rmse;      /**< Root mean squared residual of distances. */
  double relative_error;    /**< Distance residual norm divided by geodesic norm. */
  double residual_variance; /**< One minus squared Pearson distance correlation. */
} datamunge_stats_IsomapDimensionRow;

/** @brief One unordered pair in original row order.
 *  @par Example
 *  See @ref isomap_c_example.
 */
typedef struct datamunge_stats_IsomapPair {
  size_t row_i;      /**< Original index of first endpoint. */
  size_t row_j;      /**< Original index of second endpoint. */
  double ambient;    /**< Original feature distance. */
  double geodesic;   /**< Graph distance. */
  double embedded;   /**< Distance in the requested embedding prefix. */
} datamunge_stats_IsomapPair;

/** @brief Comparison against independent reference coordinates.
 *  @par Example
 *  See @ref isomap_c_example.
 */
typedef struct datamunge_stats_IsomapReference {
  size_t pairs;                /**< Number of unordered pairs. */
  double geodesic_error;        /**< Relative graph distance norm error. */
  double embedding_error;       /**< Relative embedding distance norm error. */
  double geodesic_correlation;  /**< Pearson graph/reference distance correlation. */
  double embedding_correlation; /**< Pearson embedding/reference distance correlation. */
  double max_edge_stretch;      /**< Largest reference distance over input length of an edge. */
} datamunge_stats_IsomapReference;

/** @brief Releases the graph arrays and resets the record.
 *  @param graph A library-created or zero-initialized graph, or NULL.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API void datamunge_stats_IsomapGraph_clear(datamunge_stats_IsomapGraph* graph);
/** @brief Releases the fit arrays and resets the record.
 *  @param fit A library-created or zero-initialized fit, or NULL.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API void datamunge_stats_IsomapFit_clear(datamunge_stats_IsomapFit* fit);

/** @brief Validates graph fitting controls before reading columns.
 *  @param features Number of selected columns.
 *  @param neighbors Number of directed neighbours per row, at least two.
 *  @param metric Supported input metric.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_check(size_t features, size_t neighbors,
    datamunge_stats_DistanceMetric metric);

/** @brief Constructs a symmetric union of the directed nearest-neighbour lists.
 *  Equal distances prefer the lower index. Missing rows are dropped together.
 *  Duplicate points retain their zero-length edges. Disconnected graphs are returned.
 *  @param values Per-column value buffers of nrows entries.
 *  @param valid Optional validity buffers. A NULL array or entry means all rows present.
 *  @param features Number of selected columns.
 *  @param nrows Number of input rows.
 *  @param neighbors Directed neighbour count, below the retained row count.
 *  @param metric Supported input metric.
 *  @param out Receives the owned graph, or a zero result on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid controls or nonfinite data,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2, 4};
 *  const double* values[] = {x};
 *  datamunge_stats_IsomapGraph graph = {0};
 *  if (datamunge_stats_isomap_graph(values, NULL, 1, 4, 2, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, &graph) == DATAMUNGE_OK)
 *    printf("%zu\n", graph.components); // 1
 *  datamunge_stats_IsomapGraph_clear(&graph);
 *  @endcode
 *  @par References
 *  Tenenbaum, de Silva and Langford (2000), doi:10.1126/science.290.5500.2319.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_graph(const double* const* values,
    const uint8_t* const* valid, size_t features, size_t nrows, size_t neighbors,
    datamunge_stats_DistanceMetric metric, datamunge_stats_IsomapGraph* out);

/** @brief Fits classical scaling to the shortest distances of a connected union graph.
 *  @param adjacency Union-graph distance matrix returned by graph construction.
 *  @param components Number of graph components, which must be one.
 *  @param dimensions Number of embedding axes, in [1, rows-1].
 *  @param out Receives an owned fit, or a zero result on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid graph dimensions, disconnection
 *          or unrepresentable distances, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or solver error.
 *  @par Example
 *  @code
 *  const double adjacency[] = {0, 2, 2, 0};
 *  datamunge_stats_IsomapFit fit = {0};
 *  datamunge_stats_fit_isomap(datamunge_cmat_f64_of(adjacency, 2, 2), 1, 1, &fit);
 *  datamunge_stats_IsomapFit_clear(&fit);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_isomap(datamunge_cmat_f64 adjacency, size_t components,
    size_t dimensions, datamunge_stats_IsomapFit* out);

/** @brief Measures graph degrees, connectivity, and edge lengths from a graph view.
 *  @param graph Graph returned by graph construction.
 *  @param out Destination summary.
 *  @return DATAMUNGE_OK or invalid shape or capacity status.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_graph_summary(const datamunge_stats_IsomapGraphView* graph,
    datamunge_stats_IsomapGraphSummary* out);
/** @brief Writes edges in lexicographic fitted-row order.
 *  @param graph Graph with directed neighbour lists.
 *  @param out Caller storage for the edges counted by datamunge_stats_isomap_graph_summary().
 *  @param capacity Number of available entries.
 *  @return DATAMUNGE_OK or invalid shape or capacity status.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_edges(const datamunge_stats_IsomapGraphView* graph,
    datamunge_stats_IsomapEdge* out, size_t capacity);
/** @brief Writes ascending-axis diagnostic rows for the descending spectrum.
 *  @param eigenvalues Borrowed spectrum.
 *  @param out Caller storage for one row per eigenvalue.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_spectrum(datamunge_cvec_f64 eigenvalues,
    datamunge_stats_IsomapSpectrumRow* out);
/** @brief Writes one geodesic distortion and strain row per fitted dimension prefix.
 *  @param geodesic Shortest distances from the fitted graph.
 *  @param embedding Fitted coordinates.
 *  @param eigenvalues Full fitted spectrum.
 *  @param out Caller storage for one diagnostic per embedding column.
 *  @return DATAMUNGE_OK or an input, capacity or allocation error.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_dimension_diagnostics(datamunge_cmat_f64 geodesic,
    datamunge_cmat_f64 embedding, datamunge_cvec_f64 eigenvalues, datamunge_stats_IsomapDimensionRow* out);
/** @brief Writes all unordered pairs in fitted-row order with original row indices.
 *  @param graph Borrowed input geometry and original row indices.
 *  @param geodesic Fitted graph distances.
 *  @param embedding Fitted coordinates.
 *  @param dimensions Prefix length, or zero for all axes.
 *  @param out Caller storage with capacity for n(n-1)/2 rows.
 *  @param capacity Number of available entries.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, or an input or capacity error.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_pairs(const datamunge_stats_IsomapGraphView* graph,
    datamunge_cmat_f64 geodesic, datamunge_cmat_f64 embedding, size_t dimensions,
    datamunge_stats_IsomapPair* out, size_t capacity);
/** @brief Compares fitted distances with Euclidean distances of independent coordinates.
 *  @param graph Borrowed union graph.
 *  @param geodesic Fitted graph distances.
 *  @param embedding Fitted coordinates.
 *  @param reference Finite reference coordinates in retained-row order.
 *  @param out Destination summary.
 *  @return DATAMUNGE_OK or an input, capacity or allocation error.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_reference(const datamunge_stats_IsomapGraphView* graph,
    datamunge_cmat_f64 geodesic, datamunge_cmat_f64 embedding, datamunge_cmat_f64 reference,
    datamunge_stats_IsomapReference* out);
/** @brief Draws graph edges and component points on two selected feature axes.
 *  @param plot Destination builder.
 *  @param graph Borrowed union graph and complete features.
 *  @param x Horizontal feature index.
 *  @param y Vertical feature index.
 *  @param x_label Borrowed horizontal label.
 *  @param y_label Borrowed vertical label.
 *  @return DATAMUNGE_OK or a builder, input, capacity or allocation error.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_plot_graph(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_IsomapGraphView* graph, size_t x, size_t y, datamunge_text x_label, datamunge_text y_label);
/** @brief Draws two embedded coordinates with optional group labels.
 *  @param plot Destination builder.
 *  @param embedding Fitted coordinates.
 *  @param x Horizontal axis index.
 *  @param y Vertical axis index.
 *  @param labels One label per retained row, or NULL for an ungrouped scatter.
 *  @param label_count Number of labels, or zero with NULL.
 *  @return DATAMUNGE_OK or a builder, input or allocation error.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_plot_embedding(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 embedding, size_t x, size_t y, const datamunge_text* labels, size_t label_count);
/** @brief Draws graph versus embedded distances with an equality segment.
 *  @param plot Destination builder.
 *  @param geodesic Fitted graph distances.
 *  @param embedding Fitted coordinates.
 *  @param dimensions Prefix length, or zero for all axes.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, or a builder, input or allocation error.
 *  @par Example
 *  See @ref isomap_c_example.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_isomap_plot_shepard(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 geodesic, datamunge_cmat_f64 embedding, size_t dimensions);

DATAMUNGE_C_END
#endif
