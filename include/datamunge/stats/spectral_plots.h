/** @file spectral_plots.h
 *  @brief Laplacian spectra and diagnostic plots for spectral clustering.
 *  C++: datamunge/stats/spectral_plots.hpp.
 */
#ifndef DATAMUNGE_STATS_SPECTRAL_PLOTS_H
#define DATAMUNGE_STATS_SPECTRAL_PLOTS_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Writes the ascending eigenvalues of the symmetric normalized Laplacian.
 *  Isolated vertices contribute zero rows and columns. Diagonal affinity
 *  entries must be finite and nonnegative and do not enter the degree.
 *  @param affinity Borrowed nonempty square view with finite, nonnegative, approximately symmetric weights.
 *  @param out Caller-owned strided buffer with one element per vertex.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a malformed view or weights,
 *          DATAMUNGE_LENGTH_ERROR for excessive workspace, DATAMUNGE_NO_MEMORY, or an eigensolver error.
 *  @par Example
 *  @code
 *  const double weights[] = {0, 1, 1, 0};
 *  double spectrum[2];
 *  datamunge_stats_normalized_laplacian_spectrum(datamunge_cmat_f64_of(weights, 2, 2),
 *      datamunge_vec_f64_of(spectrum, 2)); // spectrum contains 0, 2
 *  @endcode
 *  @see datamunge_stats_eigengap_index(), datamunge_stats_fit_spectral_clustering()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_normalized_laplacian_spectrum(datamunge_cmat_f64 affinity,
    datamunge_vec_f64 out);

/** @brief Selects the first largest adjacent gap in an ascending spectrum.
 *  @param eigenvalues At least two ascending eigenvalues.
 *  @param max_k Largest candidate index, clamped to [1, eigenvalues.size - 1].
 *  @param out Receives the one-based index preceding the gap.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT if a buffer is missing or the spectrum is too short.
 *  @par Example
 *  @code
 *  const double spectrum[] = {0, 0.01, 0.9, 1.0};
 *  size_t k;
 *  datamunge_stats_eigengap_index(datamunge_cvec_f64_of(spectrum, 4), 3, &k); // k is 2
 *  @endcode
 *  @par References
 *  U. von Luxburg (2007). A tutorial on spectral clustering. doi:10.1007/s11222-007-9033-z.
 *  @see datamunge_stats_plot_eigengap()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_eigengap_index(datamunge_cvec_f64 eigenvalues,
    size_t max_k, size_t* out);

/** @brief Draws leading Laplacian eigenvalues and marks the largest adjacent gap.
 *  @param plot Destination builder, which copies the added data and text.
 *  @param eigenvalues At least two ascending eigenvalues.
 *  @param max_k Largest candidate cluster count, clamped as for datamunge_stats_eigengap_index().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a builder status.
 *  @par Example
 *  @code
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    const double spectrum[] = {0, 0.01, 0.9, 1.0};
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_plot_eigengap(&builder, datamunge_cvec_f64_of(spectrum, 4), 3);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @see datamunge_stats_eigengap_index()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_eigengap(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 eigenvalues, size_t max_k);

/** @brief Draws a heatmap with rows and columns grouped stably by cluster.
 *  The subtitle averages the ordered off-diagonal entries within and between clusters.
 *  @param plot Destination builder, which copies the added data and text.
 *  @param affinity Borrowed nonempty square affinity matrix.
 *  @param labels Cluster label for every vertex.
 *  @param names Optional names, shown when there are at most 40 vertices.
 *  @param name_count Zero for no names, or the number of vertices.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for inconsistent shapes,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a heatmap or builder status.
 *  @par Example
 *  @code
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    const double weights[] = {0, 1, 1, 0};
 *    const size_t labels[] = {0, 0};
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_plot_affinity_matrix(&builder, datamunge_cmat_f64_of(weights, 2, 2),
 *        datamunge_cvec_sz_of(labels, 2), NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_affinity_matrix(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 affinity, datamunge_cvec_sz labels, const datamunge_text* names, size_t name_count);

/** @brief Draws two embedding coordinates at equal scale with a unit-circle reference.
 *  @param plot Destination builder, which copies the added data and text.
 *  @param embedding Borrowed matrix with one point per row.
 *  @param labels Zero-based cluster labels, with at least one entry per point.
 *  @param column_x Zero-based x column.
 *  @param column_y Zero-based y column.
 *  @param names Optional names, shown when there are at most 40 points.
 *  @param name_count Zero for no names, or the number of points.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for inconsistent shapes,
 *          DATAMUNGE_NO_MEMORY, or a builder status.
 *  @par Example
 *  @code
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    const double coordinates[] = {1, 0, 0, 1};
 *    const size_t labels[] = {0, 1};
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_plot_spectral_embedding(&builder, datamunge_cmat_f64_of(coordinates, 2, 2),
 *        datamunge_cvec_sz_of(labels, 2), 0, 1, NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @see datamunge_stats_fit_spectral_clustering()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_spectral_embedding(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 embedding, datamunge_cvec_sz labels, size_t column_x, size_t column_y,
    const datamunge_text* names, size_t name_count);

DATAMUNGE_C_END
#endif
