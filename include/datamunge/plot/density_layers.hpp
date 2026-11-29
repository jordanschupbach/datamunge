#pragma once

/// @file density_layers.hpp
/// @brief Layers that summarize point clouds and distributions: hexagonal binning, 2-D kernel
///        density contours, covariance ellipses, ridgeline densities and scatter plots with
///        marginal distributions. Used by residual, prediction, posterior and embedding figures.

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Silverman's rule-of-thumb Gaussian bandwidth, 0.9 min(sd, IQR/1.34) n^(−1/5).
/// @param sample Finite values (at least 2).
/// @return Positive bandwidth; falls back to sd, then to 1, when the spread is zero.
/// @throws std::invalid_argument If fewer than 2 values are given.
/// @par Example
/// @code
/// std::println("{:.4f}", dm::graphics::silverman_bandwidth({1, 2, 3, 4, 5})); // 0.9736
/// @endcode
/// @par References
/// - B. W. Silverman (1986). Density Estimation for Statistics and Data Analysis. Chapman & Hall,
///   eq. (3.31). doi:10.1201/9781315140919
double silverman_bandwidth(const std::vector<double>& sample);

/// @brief Gaussian kernel density of @p sample on an evenly spaced grid.
/// @param sample Finite values (at least 2).
/// @param grid Points at which to evaluate.
/// @param bandwidth Kernel standard deviation; 0 (the default) uses silverman_bandwidth().
/// @return Density at each grid point.
/// @throws std::invalid_argument If the sample has fewer than 2 values or bandwidth is negative.
/// @par Example
/// @code
/// const auto d = dm::graphics::kernel_density({0.0, 0.0}, {0.0}, 1.0);
/// std::println("{:.4f}", d[0]); // 0.3989
/// @endcode
/// @par References
/// - E. Parzen (1962). "On Estimation of a Probability Density Function and Mode". Annals of
///   Mathematical Statistics 33(3), 1065-1076. doi:10.1214/aoms/1177704472
std::vector<double> kernel_density(const std::vector<double>& sample, const std::vector<double>& grid,
                                   double bandwidth = 0.0);

/// @brief One hexagonal bin: its centre in data coordinates and its count.
/// @par Example
/// @code
/// dm::graphics::HexCell c{.x = 1, .y = 2, .count = 3};
/// std::println("{}", c.count); // 3
/// @endcode
struct HexCell {
  double      x{0};      ///< Centre x.
  double      y{0};      ///< Centre y.
  std::size_t count{0};  ///< Number of points in the cell.
};

/// @brief Hexagonal bin geometry and counts from hexbin().
/// @par Example
/// See hexbin().
struct HexbinResult {
  std::vector<HexCell> cells;  ///< Nonempty cells.
  double width{1};             ///< Horizontal centre spacing (data units).
  double height{1};            ///< Vertical spacing between alternate rows (data units).
  std::array<double, 4> box{}; ///< {x_min, x_max, y_min, y_max} of the data.
};

/// @brief Counts points in a lattice of pointy-top hexagons, gridsize across the x range
///        (R hexbin's `hexbin()`, matplotlib's `hexbin()`).
///
/// Coordinates are scaled to u = (x − x_min)/w, v = (y − y_min)/h with w = x-range/gridsize and
/// h = y-range/round(gridsize/√3). Centres lie on two offset rectangular lattices, (i, j) and
/// (i + ½, j + ½), and a point goes to the nearer centre under (Δu)² + 3(Δv)², which makes the
/// cells regular hexagons when the plot's aspect matches the data's.
/// @param x Horizontal coordinates (finite).
/// @param y Vertical coordinates (finite), same length.
/// @param gridsize Hexagons across the x range (at least 1).
/// @return The nonempty cells and the lattice geometry.
/// @throws std::invalid_argument If x and y are empty or differ in length or contain nonfinite values.
/// @par Example
/// @code
/// const auto h = dm::graphics::hexbin({0, 0.01, 1}, {0, 0.01, 1}, 2);
/// std::println("{} {}", h.cells.size(), h.cells[0].count); // 2 2
/// @endcode
/// @par References
/// - D. B. Carr, R. J. Littlefield, W. L. Nicholson and J. S. Littlefield (1987). "Scatterplot
///   Matrix Techniques for Large N". JASA 82(398), 424-436. doi:10.1080/01621459.1987.10478445
HexbinResult hexbin(const std::vector<double>& x, const std::vector<double>& y, std::size_t gridsize = 30);

/// @brief Options for add_hexbin().
/// @par Example
/// @code
/// dm::graphics::HexbinOptions o{.gridsize = 20, .log_counts = true};
/// std::println("{}", o.gridsize); // 20
/// @endcode
struct HexbinOptions {
  std::size_t gridsize{30};            ///< Hexagons across the x range.
  bool log_counts{false};              ///< Colour by log10(count) instead of count.
  std::optional<ColorScale> scale;     ///< Colour scale for counts; unset fits viridis.
  bool color_bar{true};                ///< Add a colour bar.
  std::string color_bar_label{"count"};///< Colour-bar title.
};

/// @brief Draws hexagonal bin counts of a dense scatter as coloured hexagons.
/// @param plot Plot to draw on.
/// @param x Horizontal coordinates.
/// @param y Vertical coordinates.
/// @param options Grid size, scaling and colour bar.
/// @return The binning that was drawn.
/// @throws std::invalid_argument As hexbin().
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// const auto h = dm::graphics::add_hexbin(plt, {0, 1, 2}, {0, 1, 2}, {.gridsize = 4, .color_bar = false});
/// std::println("{}", plt.series().size() == h.cells.size()); // true
/// @endcode
/// @see hexbin(), add_color_bar()
HexbinResult add_hexbin(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                        const HexbinOptions& options = {});

/// @brief A Gaussian product-kernel density of a 2-D point cloud on a regular grid.
/// @par Example
/// See kernel_density_2d().
struct Density2D {
  std::vector<double> x;               ///< Grid x coordinates.
  std::vector<double> y;               ///< Grid y coordinates.
  std::vector<std::vector<double>> z;  ///< Density, z[i][j] at (x[i], y[j]).
  std::vector<double> at_points;       ///< Density at each input point (for coverage levels).
  double bandwidth_x{0};               ///< Kernel sd along x.
  double bandwidth_y{0};               ///< Kernel sd along y.
};

/// @brief Evaluates a 2-D Gaussian product-kernel density, like MASS's `kde2d()`.
///
/// Bandwidths default to silverman_bandwidth() of each coordinate. The grid covers the data
/// range extended by three bandwidths on each side.
/// @param x Horizontal coordinates (at least 2).
/// @param y Vertical coordinates, same length.
/// @param n Grid points per axis (at least 2; default 60).
/// @param bandwidth_x Kernel sd along x; 0 chooses automatically.
/// @param bandwidth_y Kernel sd along y; 0 chooses automatically.
/// @return The gridded density and its values at the data.
/// @throws std::invalid_argument If the inputs are too short, mismatched or nonfinite.
/// @par Example
/// @code
/// const auto d = dm::graphics::kernel_density_2d({0, 1, 0, 1}, {0, 0, 1, 1}, 10);
/// std::println("{} {}", d.x.size(), d.at_points.size()); // 10 4
/// @endcode
/// @par References
/// - W. N. Venables and B. D. Ripley (2002). Modern Applied Statistics with S, 4th ed., §5.6.
///   doi:10.1007/978-0-387-21706-2
Density2D kernel_density_2d(const std::vector<double>& x, const std::vector<double>& y, std::size_t n = 60,
                            double bandwidth_x = 0.0, double bandwidth_y = 0.0);

/// @brief Density thresholds whose upper level sets hold the given shares of the sample.
///
/// For coverage p, the threshold is the (1 − p) quantile of the density evaluated at the data,
/// so about a share p of the points lie inside the contour (a highest-density region).
/// @param density Density estimate with at_points filled.
/// @param coverage Shares in (0, 1).
/// @return One threshold per coverage.
/// @throws std::invalid_argument If a coverage lies outside (0, 1).
/// @par Example
/// @code
/// const auto d = dm::graphics::kernel_density_2d({0, 1, 2, 3}, {0, 1, 0, 1}, 8);
/// std::println("{}", dm::graphics::density_levels(d, {0.5}).size()); // 1
/// @endcode
/// @par References
/// - R. J. Hyndman (1996). "Computing and Graphing Highest Density Regions". The American
///   Statistician 50(2), 120-126. doi:10.1080/00031305.1996.10474359
std::vector<double> density_levels(const Density2D& density, const std::vector<double>& coverage);

/// @brief Draws highest-density contours of a point cloud at the given coverages.
/// @param plot Plot to draw on.
/// @param x Horizontal coordinates.
/// @param y Vertical coordinates.
/// @param coverage Shares of the sample inside each contour (default 0.5, 0.8, 0.95).
/// @param color Line colour.
/// @param stroke_width Line width in pixels.
/// @return The density estimate used.
/// @throws std::invalid_argument As kernel_density_2d() and density_levels().
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// dm::graphics::add_density_contours(plt, {0, 1, 2, 1, 0.5}, {0, 1, 0, 0.3, 0.6}, {0.5});
/// std::println("{}", plt.series().size()); // 1
/// @endcode
/// @see kernel_density_2d(), density_levels()
Density2D add_density_contours(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                               const std::vector<double>& coverage = {0.5, 0.8, 0.95},
                               RGBA color = {37, 99, 235}, double stroke_width = 1.5);

/// @brief Points on the ellipse {p : (p − μ)ᵀ Σ⁻¹ (p − μ) = r²}.
/// @param center Centre μ = {x, y}.
/// @param covariance Σ as {σxx, σxy, σyy}; must be positive semidefinite.
/// @param radius r (for coverage p of a bivariate normal, r = √(−2 ln(1 − p))).
/// @param segments Number of points (at least 8).
/// @return {x coordinates, y coordinates}, closed (first point repeated).
/// @throws std::invalid_argument If Σ is not positive semidefinite or radius is negative.
/// @par Example
/// @code
/// const auto e = dm::graphics::ellipse_points({0, 0}, {4, 0, 1}, 1.0, 8);
/// std::println("{} {}", e[0][0], e[1][2]); // 2 1
/// @endcode
std::array<std::vector<double>, 2> ellipse_points(std::array<double, 2> center, std::array<double, 3> covariance,
                                                 double radius, std::size_t segments = 72);

/// @brief Radius of the bivariate-normal ellipse with coverage @p level: √(−2 ln(1 − level)),
///        the square root of the χ²₂ quantile.
/// @param level Coverage in (0, 1).
/// @return The radius in Mahalanobis units.
/// @throws std::invalid_argument If level lies outside (0, 1).
/// @par Example
/// @code
/// std::println("{:.4f}", dm::graphics::ellipse_radius(0.95)); // 2.4477
/// @endcode
double ellipse_radius(double level);

/// @brief Kind of ellipse drawn by add_ellipse().
enum class EllipseKind {
  data,  ///< Covers a share of the observations: Σ is the sample covariance.
  mean,  ///< Confidence region for the mean: Σ is the sample covariance divided by n.
};

/// @brief Draws a covariance ellipse for a group of points at a stated coverage, like
///        car's `dataEllipse()` and ggplot2's `stat_ellipse(type = "norm")`.
/// @param plot Plot to draw on.
/// @param x Horizontal coordinates (at least 3).
/// @param y Vertical coordinates.
/// @param level Coverage under bivariate normality (default 0.95).
/// @param kind Data ellipse or confidence ellipse of the mean.
/// @param color Outline colour; a translucent fill of the same colour is added when fill_alpha > 0.
/// @param fill_alpha Fill opacity (default 0, no fill).
/// @return The ellipse points that were drawn.
/// @throws std::invalid_argument If fewer than 3 points are given.
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// const auto e = dm::graphics::add_ellipse(plt, {0, 1, 2, 3}, {0, 2, 1, 3});
/// std::println("{}", e[0].size()); // 73
/// @endcode
/// @par References
/// - J. Fox and S. Weisberg (2019). An R Companion to Applied Regression, 3rd ed. Sage, §4.3.8.
std::array<std::vector<double>, 2> add_ellipse(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                                               double level = 0.95, EllipseKind kind = EllipseKind::data,
                                               RGBA color = {37, 99, 235}, double fill_alpha = 0.0);

/// @brief Options for add_ridgeline().
/// @par Example
/// @code
/// dm::graphics::RidgelineOptions o{.overlap = 1.5};
/// std::println("{}", o.overlap); // 1.5
/// @endcode
struct RidgelineOptions {
  double overlap{1.4};            ///< Height of the tallest density in row spacings.
  double bandwidth{0.0};          ///< Kernel sd; 0 uses silverman_bandwidth() per group.
  std::size_t points{256};        ///< Grid points per density.
  std::vector<RGBA> palette;      ///< Fill colours, cycled; empty uses tree_diagram_palette()-like defaults.
  double fill_alpha{0.75};        ///< Fill opacity.
  bool common_scale{true};        ///< Scale all densities by the same maximum (else each to its own).
};

/// @brief Draws one kernel density per group as stacked, overlapping ridges (a joy plot, like
///        ggridges' `geom_density_ridges()`).
///
/// Group k's baseline is y = k (group 0 at the bottom), and its density is scaled so the tallest
/// ridge reaches overlap row spacings. Ridges are drawn from the top down so lower ones sit in
/// front. Group labels become y tick labels.
/// @param plot Plot to draw on.
/// @param groups Samples, one per row (each at least 2 values).
/// @param labels One label per group (or empty).
/// @param options Overlap, bandwidth and colours.
/// @return @p plot, for chaining.
/// @throws std::invalid_argument If there are no groups, a group is too short, or labels mismatch.
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// dm::graphics::add_ridgeline(plt, {{0, 1, 2}, {2, 3, 4}}, {"a", "b"});
/// std::println("{}", plt.series().size()); // 4
/// @endcode
/// @par References
/// - C. O. Wilke. ggridges: Ridgeline Plots in 'ggplot2': https://wilkelab.org/ggridges/
RPlot& add_ridgeline(RPlot& plot, const std::vector<std::vector<double>>& groups,
                     const std::vector<std::string>& labels = {}, const RidgelineOptions& options = {});

/// @brief Options for marginal_plot().
/// @par Example
/// @code
/// dm::graphics::MarginalOptions o{.density = true};
/// std::println("{}", o.density); // true
/// @endcode
struct MarginalOptions {
  bool density{false};           ///< Draw kernel densities instead of histograms.
  std::size_t bins{20};          ///< Histogram bins.
  double margin_share{0.22};     ///< Height (width) of each margin as a share of the data range.
  RGBA point_color{37, 99, 235, 0.6}; ///< Scatter colour.
  RGBA margin_color{100, 116, 139};   ///< Margin fill colour.
};

/// @brief Scatter plot with the marginal distribution of x along the top and of y along the
///        right (ggExtra's `ggMarginal()`), in one RPlot.
///
/// The margins live in data space just beyond the scatter: the x histogram (or density) sits in
/// a band above the y range and the y one in a band right of the x range. Ticks are restricted to
/// the scatter's range so the margins carry no misleading axis values.
/// @param x Horizontal coordinates.
/// @param y Vertical coordinates, same length (at least 2).
/// @param options Margin kind, bins and colours.
/// @return The plot.
/// @throws std::invalid_argument If the coordinates are mismatched, too short or nonfinite.
/// @par Example
/// @code
/// const auto plt = dm::graphics::marginal_plot({0, 1, 2, 3}, {1, 3, 2, 4});
/// std::println("{}", plt.y_max() > 4); // true
/// @endcode
/// @par References
/// - D. Attali and C. Baker. ggExtra `ggMarginal()`: https://github.com/daattali/ggExtra
RPlot marginal_plot(const std::vector<double>& x, const std::vector<double>& y, const MarginalOptions& options = {});

} // namespace datamunge::graphics
