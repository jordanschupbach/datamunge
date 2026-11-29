#pragma once
/// @file spatial_plots.hpp
/// @brief Figures for spatial and point-pattern models: variograms, kriging maps, Moran
/// scatterplots and LISA cluster maps, point-pattern summary functions with CSR envelopes,
/// kernel intensity maps, spatial-weights graphs, and maps of values and residuals.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/geostatistics.hpp>
#include <datamunge/stats/point_pattern.hpp>
#include <datamunge/stats/spatial_autocorrelation.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Draws an empirical variogram with its pair counts and fitted models.
///
/// Each bin is a point at its mean lag distance, labelled with its number of pairs (bins with
/// few pairs are noisy). Directional variograms (bins with a direction) get one colour per
/// direction. One model is drawn in black over all directions; one model per direction (in the
/// order the directions first appear) is drawn in that direction's colour, which shows
/// geometric anisotropy as different ranges. With one model, the grey line marks its sill.
/// @param bins Bins from empirical_variogram().
/// @param models No model, one model, or one per direction.
/// @param show_pairs Label each point with its pair count.
/// @return The plot.
/// @throws std::invalid_argument If there are no bins, or the number of models is neither 0, 1
///         nor the number of directions.
/// @par Example
/// @code
/// std::vector<dm::stats::VariogramBin> bins(3);
/// for (int k = 0; k < 3; ++k) bins[k].distance = k + 1, bins[k].gamma = 0.3 * (k + 1), bins[k].pairs = 50;
/// const dm::stats::VariogramModel m{.kind = dm::stats::VariogramModelKind::exponential, .range = 2};
/// std::println("{}", dm::stats::plot_variogram(bins, {m}).series().size() > 1); // true
/// @endcode
/// @par References
/// - N. Cressie (1993). *Statistics for Spatial Data*, revised ed., section 2.4. Wiley.
///   doi:10.1002/9781119115151
/// - E. J. Pebesma (2004). "Multivariable geostatistics in S: the gstat package". *Computers &
///   Geosciences* 30(7), 683-691. doi:10.1016/j.cageo.2004.03.012
/// @see empirical_variogram(), fit_variogram()
[[nodiscard]] graphics::RPlot plot_variogram(const std::vector<VariogramBin>& bins,
                                             const std::vector<VariogramModel>& models = {},
                                             bool show_pairs = true);

/// @brief Draws kriging predictions and their standard errors as filled-contour maps, with the
/// sample locations.
///
/// The standard error is smallest at the samples (zero there without a nugget) and grows with
/// the distance to them, so the right panel shows where the left one can be trusted.
/// @param coordinates n-by-2 sample locations.
/// @param values Observed values at the samples.
/// @param x Grid x coordinates (increasing, at least 2).
/// @param y Grid y coordinates (increasing, at least 2).
/// @param result Kriging output for grid_coordinates(x, y) (x-major order).
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the sizes do not match or the grid has fewer than two points
///         per side.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> xy(3, 2, std::vector<double>{0, 0, 1, 0, 0, 1});
/// const std::vector<double> z{1, 2, 3}, gx{0, 0.5, 1}, gy{0, 0.5, 1};
/// const dm::stats::VariogramModel m{.kind = dm::stats::VariogramModelKind::exponential};
/// const auto k = dm::stats::ordinary_kriging(xy, z, dm::stats::grid_coordinates(gx, gy), m);
/// std::println("{}", dm::stats::plot_kriging(xy, z, gx, gy, k).panel_count()); // 2
/// @endcode
/// @par References
/// - N. Cressie (1993). *Statistics for Spatial Data*, revised ed., section 3.2. Wiley.
///   doi:10.1002/9781119115151
/// @see ordinary_kriging(), grid_coordinates()
[[nodiscard]] graphics::RLayout plot_kriging(const linalg::DenseMatrix<double>& coordinates,
                                             const std::vector<double>& values, const std::vector<double>& x,
                                             const std::vector<double>& y, const KrigingResult& result);

/// @brief Moran scatterplot: the spatial lag of the standardized values against the values.
///
/// With z the standardized values and W row-standardized, the plot shows Wz against z. The
/// least-squares line through the origin has slope \f$z^\top Wz/z^\top z\f$, Moran's I for the
/// row-standardized weights. Points in the upper-right and lower-left quadrants (high among high,
/// low among low) drive positive autocorrelation; the other two hold spatial outliers.
/// @param values Values at the n locations.
/// @param weights n-by-n spatial weights (row-standardized inside).
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match, a row has no neighbours, or the
///         values are constant.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> xy(4, 2, std::vector<double>{0, 0, 1, 0, 2, 0, 3, 0});
/// const auto w = dm::stats::knn_weights(xy, 1);
/// std::println("{}", dm::stats::plot_moran_scatter({1, 2, 3, 4}, w).title_text()); // Moran scatterplot
/// @endcode
/// @par References
/// - L. Anselin (1996). "The Moran scatterplot as an ESDA tool to assess local instability in
///   spatial association". In M. Fischer, H. Scholten and D. Unwin (eds.), *Spatial Analytical
///   Perspectives on GIS*, 111-125. Taylor & Francis.
/// @see morans_i(), plot_lisa()
[[nodiscard]] graphics::RPlot plot_moran_scatter(const std::vector<double>& values,
                                                 const linalg::DenseMatrix<double>& weights,
                                                 const std::string& title = "Moran scatterplot");

/// @brief Moran scatterplot coloured by LISA cluster, and the LISA cluster map.
///
/// Locations whose local Moran's I is significant at level alpha are coloured by quadrant:
/// high-high (red) and low-low (blue) clusters, and high-low and low-high outliers (light red and
/// light blue); the rest are grey. The map draws each location as a square of side cell_size
/// (a choropleth for lattice data) or, when cell_size is 0, as a point.
/// @param coordinates n-by-2 locations.
/// @param values Values.
/// @param weights n-by-n spatial weights.
/// @param options Local Moran options (permutation p-values are used when requested).
/// @param alpha Significance level (no multiplicity correction; see the caption advice).
/// @param cell_size Side of the square drawn per location (0 draws points).
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument As local_morans_i(), or for alpha outside (0, 1) or a negative
///         cell size.
/// @par Example
/// @code
/// const auto g = dm::stats::grid_coordinates({0.0, 1.0, 2.0}, {0.0, 1.0, 2.0});
/// const auto w = dm::stats::distance_band_weights(g, 0, 1);
/// const std::vector<double> v{1, 1, 2, 1, 2, 3, 2, 3, 3};
/// std::println("{}", dm::stats::plot_lisa(g, v, w, {}, 0.05, 1).panel_count()); // 2
/// @endcode
/// @par References
/// - L. Anselin (1995). "Local indicators of spatial association - LISA". *Geographical
///   Analysis* 27(2), 93-115. doi:10.1111/j.1538-4632.1995.tb00338.x
/// @see local_morans_i(), plot_moran_scatter()
[[nodiscard]] graphics::RLayout plot_lisa(const linalg::DenseMatrix<double>& coordinates,
                                          const std::vector<double>& values,
                                          const linalg::DenseMatrix<double>& weights,
                                          const LocalStatisticOptions& options = {}, double alpha = 0.05,
                                          double cell_size = 0);

/// @brief Draws K, L − r, G and F with pointwise CSR simulation envelopes.
///
/// Each panel shows the observed function (blue), its value under complete spatial randomness
/// (red) and the pointwise envelope of simulated CSR patterns with the same number of points
/// (grey). Clustering puts K, L − r and G above the envelope and F below it; regularity does the
/// opposite. The subtitles count the distances at which the observed function leaves the
/// envelope; because many distances are examined, isolated excursions are not significant.
/// @param points Observed n-by-2 points.
/// @param window Window.
/// @param r Distances.
/// @param simulations Simulated patterns per function.
/// @param seed Random seed.
/// @return A 2 × 2 layout.
/// @throws std::invalid_argument As csr_envelope().
/// @par Example
/// @code
/// const auto p = dm::stats::simulate_csr(30, {}, 5);
/// const auto l = dm::stats::plot_point_pattern_functions(p, {}, {0.05, 0.1, 0.15}, 9);
/// std::println("{}", l.panel_count()); // 4
/// @endcode
/// @par References
/// - A. Baddeley, E. Rubak and R. Turner (2015). *Spatial Point Patterns: Methodology and
///   Applications with R*, chapters 7 and 8. Chapman and Hall/CRC. doi:10.1201/b19708
/// @see csr_envelope()
[[nodiscard]] graphics::RLayout plot_point_pattern_functions(const linalg::DenseMatrix<double>& points,
                                                             const RectangleWindow& window,
                                                             const std::vector<double>& r,
                                                             std::size_t simulations = 99, std::uint64_t seed = 1);

/// @brief Kernel intensity map of a point pattern with the points.
///
/// Filled contours of kernel_intensity() on a grid × grid lattice over the window, with a colour
/// bar and the points on top. The subtitle gives the bandwidth and the integral of the surface,
/// which is close to the number of points when the edge correction is on.
/// @param points n-by-2 points.
/// @param window Window.
/// @param options Bandwidth and edge correction.
/// @param grid Grid points per side (at least 2).
/// @return The plot.
/// @throws std::invalid_argument As kernel_intensity(), or for a grid below 2.
/// @par Example
/// @code
/// const auto p = dm::stats::simulate_csr(30, {}, 5);
/// std::println("{}", dm::stats::plot_intensity(p, {}).title_text()); // Kernel intensity
/// @endcode
/// @par References
/// - P. J. Diggle (1985). "A kernel method for smoothing point process data". *Journal of the
///   Royal Statistical Society C* 34(2), 138-147. doi:10.2307/2347366
/// @see kernel_intensity()
[[nodiscard]] graphics::RPlot plot_intensity(const linalg::DenseMatrix<double>& points,
                                             const RectangleWindow& window,
                                             const KernelIntensityOptions& options = {}, std::size_t grid = 60);

/// @brief Draws the neighbour graph of a spatial weights matrix over the locations.
///
/// A segment joins i and j when \f$w_{ij}\f$ or \f$w_{ji}\f$ is nonzero; one-way links (as k-nearest
/// neighbour weights produce) are red, mutual links grey. Locations without neighbours are
/// circled in red, since they make Moran's I and spatial regressions ill defined.
/// @param coordinates n-by-2 locations.
/// @param weights n-by-n weights.
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> xy(3, 2, std::vector<double>{0, 0, 1, 0, 3, 0});
/// const auto w = dm::stats::knn_weights(xy, 1);
/// std::println("{}", dm::stats::plot_weights_graph(xy, w).subtitle_text()); // 3 locations; 2 links (1 one-way); mean 1.00 neighbours; 0 isolated
/// @endcode
/// @par References
/// - R. S. Bivand, E. J. Pebesma and V. Gómez-Rubio (2013). *Applied Spatial Data Analysis with
///   R*, 2nd ed., section 9.2. Springer. doi:10.1007/978-1-4614-7618-4
/// @see knn_weights(), distance_band_weights()
[[nodiscard]] graphics::RPlot plot_weights_graph(const linalg::DenseMatrix<double>& coordinates,
                                                 const linalg::DenseMatrix<double>& weights,
                                                 const std::string& title = "Spatial weights graph");

/// @brief Map of values at locations: a choropleth of squares for lattice data, or coloured
/// points.
///
/// Uses a diverging scale centred at zero (for residuals) or a sequential one, with a colour bar.
/// @param coordinates n-by-2 locations.
/// @param values Values (NaN drawn grey).
/// @param title Plot title.
/// @param cell_size Side of the square per location (0 draws points).
/// @param diverging Use a blue-white-red scale centred at 0.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match, the cell size is negative, or no
///         value is finite.
/// @par Example
/// @code
/// const auto g = dm::stats::grid_coordinates({0.0, 1.0}, {0.0, 1.0});
/// std::println("{}", dm::stats::plot_spatial_values(g, {-1, 0, 1, 2}, "Values", 1).title_text()); // Values
/// @endcode
/// @par References
/// - R. S. Bivand, E. J. Pebesma and V. Gómez-Rubio (2013). *Applied Spatial Data Analysis with
///   R*, 2nd ed., chapter 3. Springer. doi:10.1007/978-1-4614-7618-4
/// @see plot_spatial_residuals()
[[nodiscard]] graphics::RPlot plot_spatial_values(const linalg::DenseMatrix<double>& coordinates,
                                                  const std::vector<double>& values, const std::string& title,
                                                  double cell_size = 0, bool diverging = false);

/// @brief Residual map and Moran scatterplot of regression residuals.
///
/// Remaining spatial structure shows as patches of same-signed residuals on the map and as a
/// positive slope in the scatterplot; the subtitle gives Moran's I of the residuals with its
/// permutation p-value (the normal approximation for I of residuals ignores the fitted
/// coefficients, so a permutation test of the residuals is only a rough guide too).
/// @param coordinates n-by-2 locations.
/// @param residuals Residuals.
/// @param weights n-by-n weights.
/// @param cell_size Side of the square per location (0 draws points).
/// @param title Map title.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument As plot_spatial_values() and morans_i().
/// @par Example
/// @code
/// const auto g = dm::stats::grid_coordinates({0.0, 1.0, 2.0}, {0.0, 1.0, 2.0});
/// const auto w = dm::stats::distance_band_weights(g, 0, 1);
/// const auto l = dm::stats::plot_spatial_residuals(g, {1, 0.5, -1, 0.2, 0, -0.3, -1, 0.4, 0.8}, w, 1);
/// std::println("{}", l.panel_count()); // 2
/// @endcode
/// @par References
/// - L. Anselin (1988). *Spatial Econometrics: Methods and Models*, chapter 8. Kluwer.
///   doi:10.1007/978-94-015-7799-1
/// @see plot_spatial_values(), plot_moran_scatter(), spatial_lag_regression()
[[nodiscard]] graphics::RLayout plot_spatial_residuals(const linalg::DenseMatrix<double>& coordinates,
                                                       const std::vector<double>& residuals,
                                                       const linalg::DenseMatrix<double>& weights,
                                                       double cell_size = 0,
                                                       const std::string& title = "Residuals");

} // namespace datamunge::stats
