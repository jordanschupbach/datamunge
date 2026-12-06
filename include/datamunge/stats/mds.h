/** @file mds.h
 *  @brief Classical multidimensional scaling, diagnostics, and plot builders.
 *  C++: datamunge/stats/mds.hpp.
 */
#ifndef DATAMUNGE_STATS_MDS_H
#define DATAMUNGE_STATS_MDS_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Dimension count and distance metric for unscaled feature rows.
 *  @par Example
 *  @code
 *  const datamunge_stats_MDSOptions options = {2, DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN};
 *  (void)options;
 *  @endcode
 */
typedef struct datamunge_stats_MDSOptions {
  size_t n_components;                  /**< Requested axes, from one to retained rows minus one. */
  datamunge_stats_DistanceMetric metric; /**< Euclidean or Manhattan distance. */
} datamunge_stats_MDSOptions;

/** @brief Owned classical-scaling result. Release it with datamunge_stats_MDSFit_clear().
 *  @par Example
 *  @code
 *  datamunge_stats_MDSFit fit = {0};
 *  datamunge_stats_MDSFit_clear(&fit);
 *  @endcode
 */
typedef struct datamunge_stats_MDSFit {
  size_t observations;   /**< Number of retained rows, n. */
  size_t n_components;   /**< Number of coordinate columns, k. */
  size_t* kept_rows;     /**< n original zero-based row indices. */
  double* eigenvalues;   /**< n descending Gram eigenvalues, including negative values. */
  double* embedding;     /**< n by k row-major coordinates. */
  double* dissimilarities; /**< n by n row-major accepted dissimilarities. */
  double* gram;          /**< n by n row-major double-centred squared dissimilarities. */
  double goodness_of_fit; /**< Retained fraction of positive inertia, or zero. */
} datamunge_stats_MDSFit;

/** @brief One row of spectral diagnostics.
 *  @par Example
 *  @code
 *  const datamunge_stats_MDSSpectrumRow row = {0};
 *  (void)row;
 *  @endcode
 */
typedef struct datamunge_stats_MDSSpectrumRow {
  double positive_share;            /**< Fraction of positive inertia. */
  double absolute_share;            /**< Fraction of total absolute inertia. */
  double cumulative_positive_share; /**< Positive inertia through this row. */
  double retained;                  /**< One when this axis is fitted, zero otherwise. */
  double significant_negative;      /**< One when below -1e-10 times the largest absolute eigenvalue. */
} datamunge_stats_MDSSpectrumRow;

/** @brief Distortion and inertia for one prefix of embedding axes.
 *  @par Example
 *  @code
 *  const datamunge_stats_MDSDimensionRow row = {0};
 *  (void)row;
 *  @endcode
 */
typedef struct datamunge_stats_MDSDimensionRow {
  double gof_positive;            /**< Fraction of positive inertia retained. */
  double gof_absolute;            /**< Fraction of absolute inertia retained. */
  double strain_squared;          /**< Squared optimal Gram residual. */
  double relative_strain;         /**< Gram residual divided by the original Gram norm. */
  double distance_rmse;           /**< Root mean squared distance residual over unordered pairs. */
  double relative_distance_error; /**< Norm of distance residuals divided by the original distance norm. */
} datamunge_stats_MDSDimensionRow;

/** @brief Original indices and distances for an unordered pair.
 *  @par Example
 *  @code
 *  const datamunge_stats_MDSPair pair = {0};
 *  (void)pair;
 *  @endcode
 */
typedef struct datamunge_stats_MDSPair {
  size_t row_i;             /**< Original index of the earlier retained row. */
  size_t row_j;             /**< Original index of the later retained row. */
  double dissimilarity;     /**< Accepted input distance. */
  double embedded_distance; /**< Distance along the selected coordinate prefix. */
  double residual;          /**< Embedded minus original distance. */
} datamunge_stats_MDSPair;

/** @brief Releases the fit buffers and resets the record.
 *  @param fit Library-created or zero-initialized fit, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_MDSFit fit = {0};
 *  datamunge_stats_MDSFit_clear(&fit);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_MDSFit_clear(datamunge_stats_MDSFit* fit);

/** @brief Checks feature fitting controls before any column is read.
 *  @param features Number of feature columns.
 *  @param options Required fitting controls.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing options, unknown metric,
 *          no features or zero axes.
 *  @par Example
 *  @code
 *  const datamunge_stats_MDSOptions options = {1, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  datamunge_stats_mds_check(1, &options);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_mds_check(size_t features, const datamunge_stats_MDSOptions* options);

/** @brief Fits classical scaling to distances between complete, unscaled feature rows.
 *  @param values Borrowed per-feature arrays of nrows doubles each.
 *  @param valid Optional validity arrays; NULL array or entry means all rows present for that column.
 *  @param features Number of feature columns.
 *  @param nrows Number of rows before dropping missing values.
 *  @param options Required dimension count and metric.
 *  @param out Receives an owned fit or a zero result on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs or unrepresentable distances,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or an eigensolver status.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2};
 *  const double* columns[] = {x};
 *  const datamunge_stats_MDSOptions options = {1, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  datamunge_stats_MDSFit fit = {0};
 *  datamunge_stats_fit_mds(columns, NULL, 1, 3, &options, &fit);
 *  datamunge_stats_MDSFit_clear(&fit);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_mds(const double* const* values, const uint8_t* const* valid,
    size_t features, size_t nrows, const datamunge_stats_MDSOptions* options, datamunge_stats_MDSFit* out);

/** @brief Double-centres squared dissimilarities and embeds the leading Gram eigenpairs.
 *  Approximate symmetry and a zero diagonal are checked with tolerance 1e-12 times
 *  the largest distance. Accepted asymmetric entries are averaged. Negative
 *  eigenvalues are preserved in the spectrum and clamped for the coordinates.
 *  @param dissimilarities Borrowed square matrix of finite nonnegative distances, with at least two rows.
 *  @param n_components Requested embedding axes, from one to rows minus one.
 *  @param out Receives an owned fit or a zero result on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs or unrepresentable
 *          squared distances or Gram entries, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or an eigensolver status.
 *  @par Example
 *  @code
 *  const double d[] = {0, 1, 2, 1, 0, 1, 2, 1, 0};
 *  datamunge_stats_MDSFit fit = {0};
 *  if (datamunge_stats_mds_from_distances(datamunge_cmat_f64_of(d, 3, 3), 1, &fit) == DATAMUNGE_OK)
 *    printf("%.3f\n", fit.goodness_of_fit); // 1.000
 *  datamunge_stats_MDSFit_clear(&fit);
 *  @endcode
 *  @par References
 *  Torgerson (1952), doi:10.1007/BF02288916. Gower (1966), doi:10.1093/biomet/53.3-4.325.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_mds_from_distances(datamunge_cmat_f64 dissimilarities,
    size_t n_components, datamunge_stats_MDSFit* out);

/** @brief Reports positive and absolute inertia for each Gram eigenvalue.
 *  @param eigenvalues Borrowed descending spectrum.
 *  @param retained Number of leading fitted axes.
 *  @param out Caller-owned array with one entry per eigenvalue.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing buffers or an invalid retained count.
 *  @par Example
 *  @code
 *  const double values[] = {3, 0, -1};
 *  datamunge_stats_MDSSpectrumRow rows[3];
 *  datamunge_stats_mds_spectrum(datamunge_cvec_f64_of(values, 3), 1, rows);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_mds_spectrum(datamunge_cvec_f64 eigenvalues, size_t retained,
    datamunge_stats_MDSSpectrumRow* out);

/** @brief Reports the residuals and inertia for each prefix, without refitting.
 *  @param dissimilarities Borrowed fitted square distance matrix.
 *  @param embedding Borrowed coordinates in the same row order.
 *  @param eigenvalues Full Gram spectrum in descending order.
 *  @param out Caller-owned array with one row per embedding column.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for inconsistent shapes or missing buffers,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double d[] = {0, 2, 2, 0}, coordinates[] = {-1, 1}, eigenvalues[] = {2, 0};
 *  datamunge_stats_MDSDimensionRow row;
 *  datamunge_stats_mds_dimension_diagnostics(datamunge_cmat_f64_of(d, 2, 2),
 *      datamunge_cmat_f64_of(coordinates, 2, 1), datamunge_cvec_f64_of(eigenvalues, 2), &row);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_mds_dimension_diagnostics(datamunge_cmat_f64 dissimilarities,
    datamunge_cmat_f64 embedding, datamunge_cvec_f64 eigenvalues, datamunge_stats_MDSDimensionRow* out);

/** @brief Writes unordered pair distances in row-index order.
 *  @param dissimilarities Borrowed fitted square distance matrix.
 *  @param embedding Borrowed coordinates in the same row order.
 *  @param kept_rows Original row indices in retained order.
 *  @param dimensions Prefix length, or zero to use all axes.
 *  @param out Caller-owned array with at least n(n-1)/2 entries, where n is the retained row count.
 *  @param capacity Number of available output entries.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_OUT_OF_RANGE.
 *  @par Example
 *  @code
 *  const double d[] = {0, 2, 2, 0}, coordinates[] = {-1, 1};
 *  const size_t rows[] = {3, 5};
 *  datamunge_stats_MDSPair pair;
 *  datamunge_stats_mds_pair_distances(datamunge_cmat_f64_of(d, 2, 2), datamunge_cmat_f64_of(coordinates, 2, 1),
 *      datamunge_cvec_sz_of(rows, 2), 0, &pair, 1);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_mds_pair_distances(datamunge_cmat_f64 dissimilarities,
    datamunge_cmat_f64 embedding, datamunge_cvec_sz kept_rows, size_t dimensions, datamunge_stats_MDSPair* out,
    size_t capacity);

/** @brief Draws coordinates grouped by sorted label or as a single series.
 *  @param plot Destination builder, which copies scene data.
 *  @param embedding Borrowed fitted coordinates.
 *  @param dimension_x Zero-based horizontal axis.
 *  @param dimension_y Zero-based vertical axis.
 *  @param labels NULL for an ungrouped layer, or one text per row.
 *  @param label_count Number of labels, or zero with NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT,
 *          DATAMUNGE_NO_MEMORY, or a builder status.
 *  @par Example
 *  @code
 *  const double coordinates[] = {-1, 0, 1, 0};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_mds_plot_embedding(&builder, datamunge_cmat_f64_of(coordinates, 2, 2), 0, 1, NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_mds_plot_embedding(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 embedding, size_t dimension_x, size_t dimension_y, const datamunge_text* labels,
    size_t label_count);

/** @brief Draws embedded distances against input dissimilarities with an equality line.
 *  @param plot Destination builder, which copies scene data.
 *  @param dissimilarities Borrowed fitted square distance matrix.
 *  @param embedding Borrowed coordinates in the same row order.
 *  @param dimensions Prefix length, or zero to use all axes.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a builder status.
 *  @par Example
 *  @code
 *  const double d[] = {0, 2, 2, 0}, coordinates[] = {-1, 1};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_mds_plot_shepard(&builder, datamunge_cmat_f64_of(d, 2, 2),
 *        datamunge_cmat_f64_of(coordinates, 2, 1), 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_mds_plot_shepard(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 dissimilarities, datamunge_cmat_f64 embedding, size_t dimensions);

DATAMUNGE_C_END
#endif
