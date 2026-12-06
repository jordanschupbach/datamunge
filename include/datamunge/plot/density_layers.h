/** @file density_layers.h
 *  @brief Kernel densities, hexagonal bins, ellipses and distribution layers.
 *  C++: datamunge/plot/density_layers.hpp.
 */
#ifndef DATAMUNGE_PLOT_DENSITY_LAYERS_H
#define DATAMUNGE_PLOT_DENSITY_LAYERS_H

#include <datamunge/plot/heatmap.h>

DATAMUNGE_C_BEGIN

/** @brief Normal-reference bandwidth using the smaller of SD and IQR/1.34.
 *  @param sample At least two finite values.
 *  @param out Receives the bandwidth. A zero spread falls back to unit scale.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double sample[] = {0, 1, 2};
 *  double bandwidth;
 *  datamunge_plot_silverman_bandwidth(datamunge_cvec_f64_of(sample, 3), &bandwidth);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_silverman_bandwidth(datamunge_cvec_f64 sample, double* out);

/** @brief Evaluates a Gaussian kernel density at each requested coordinate.
 *  @param sample At least two finite values.
 *  @param grid Borrowed evaluation coordinates.
 *  @param bandwidth Kernel standard deviation, or zero for the normal-reference rule.
 *  @param out Caller buffer with room for grid.size values, or NULL when the grid is empty.
 *  @return DATAMUNGE_OK or an input or bandwidth error.
 *  @par Example
 *  @code
 *  const double sample[] = {0, 1, 2}, grid[] = {0, 1};
 *  double density[2];
 *  datamunge_plot_kernel_density(datamunge_cvec_f64_of(sample, 3), datamunge_cvec_f64_of(grid, 2), 0, density);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_kernel_density(datamunge_cvec_f64 sample, datamunge_cvec_f64 grid,
    double bandwidth, double* out);

/** @brief An occupied hexagonal bin in data coordinates. */
typedef struct datamunge_plot_HexCell {
  double x;     /**< Center x coordinate. */
  double y;     /**< Center y coordinate. */
  size_t count; /**< Number of observations assigned to the cell. */
} datamunge_plot_HexCell;

/** @brief Owned hexagonal bins in lexicographic lattice order and their common geometry. */
typedef struct datamunge_plot_HexbinResult {
  datamunge_plot_HexCell* cells; /**< Owned array of occupied cells. */
  size_t count;                 /**< Number of occupied cells. */
  double width;                 /**< Horizontal spacing. */
  double height;                /**< Vertical spacing. */
  double box[4];                /**< Data range in xmin, xmax, ymin, ymax order, expanded for constant inputs. */
} datamunge_plot_HexbinResult;

/** @brief Releases a hexbin result and resets it.
 *  @param result Zero-initialized or library-created result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_plot_HexbinResult bins = {0};
 *  datamunge_plot_HexbinResult_clear(&bins);
 *  @endcode
 *  @see datamunge_plot_hexbin()
 */
DATAMUNGE_C_API void datamunge_plot_HexbinResult_clear(datamunge_plot_HexbinResult* result);

/** @brief Assigns each point to the nearer of two offset rectangular lattices.
 *  @param x Finite, nonempty horizontal coordinates.
 *  @param y Finite vertical coordinates with the same length.
 *  @param gridsize Cells across the x range, clamped to at least one.
 *  @param out Receives owned bins or zero on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or a storage error.
 *  @par Example
 *  @code
 *  const double xy[] = {0, .01, 1};
 *  const datamunge_cvec_f64 points = datamunge_cvec_f64_of(xy, 3);
 *  datamunge_plot_HexbinResult bins = {0};
 *  datamunge_plot_hexbin(points, points, 2, &bins);
 *  datamunge_plot_HexbinResult_clear(&bins);
 *  @endcode
 *  @par References
 *  D. B. Carr et al. (1987), Scatterplot Matrix Techniques for Large N.
 *  https://doi.org/10.1080/01621459.1987.10478445
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_hexbin(datamunge_cvec_f64 x, datamunge_cvec_f64 y, size_t gridsize,
    datamunge_plot_HexbinResult* out);

/** @brief Controls for drawing colored hexagonal counts. */
typedef struct datamunge_plot_HexbinOptions {
  size_t gridsize;                      /**< Number of cells across x. */
  bool log_counts;                      /**< Color by log10(count). */
  const datamunge_plot_ColorScale* scale; /**< Borrowed scale, or NULL to fit viridis. */
  bool color_bar;                       /**< Add a scale bar. */
  datamunge_text color_bar_label;       /**< Bar title, superseded by log10 count in log mode. */
} datamunge_plot_HexbinOptions;

/** @brief Adds filled hexagons and optionally a color bar.
 *  @param plot Destination builder.
 *  @param x Finite nonempty horizontal coordinates.
 *  @param y Equally long finite vertical coordinates.
 *  @param options Binning and scale settings.
 *  @param out Receives owned bins or zero on failure. Clear previous ownership first.
 *  @return A hexbin, allocation or drawing status.
 *  @par Example
 *  @code
 *  const double xy[] = {0, 1, 2};
 *  const datamunge_cvec_f64 p = datamunge_cvec_f64_of(xy, 3);
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_plot_HexbinResult bins = {0};
 *    datamunge_plot_add_hexbin(&builder, p, p, (datamunge_plot_HexbinOptions){.gridsize = 5}, &bins);
 *    datamunge_plot_HexbinResult_clear(&bins);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @see datamunge_plot_hexbin()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_hexbin(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, datamunge_plot_HexbinOptions options, datamunge_plot_HexbinResult* out);

/** @brief Owned Gaussian product-kernel density grid and sample evaluations. */
typedef struct datamunge_plot_Density2D {
  double* x;          /**< Grid x coordinates. */
  double* y;          /**< Grid y coordinates. */
  double* z;          /**< Row-major density at (x[i], y[j]). */
  double* at_points;  /**< One density per input sample, in input order. */
  size_t n;           /**< Number of grid positions per axis. */
  size_t point_count; /**< Number of input samples. */
  double bandwidth_x; /**< Kernel standard deviation along x. */
  double bandwidth_y; /**< Kernel standard deviation along y. */
} datamunge_plot_Density2D;

/** @brief Releases a 2-D density result and resets it.
 *  @param density Zero-initialized or library-created density, or NULL.
 *  @par Example
 *  @code
 *  datamunge_plot_Density2D grid = {0};
 *  datamunge_plot_Density2D_clear(&grid);
 *  @endcode
 *  @see datamunge_plot_kernel_density_2d()
 */
DATAMUNGE_C_API void datamunge_plot_Density2D_clear(datamunge_plot_Density2D* density);

/** @brief Evaluates a product Gaussian kernel over a grid padded by three bandwidths.
 *  @param x At least two finite horizontal coordinates.
 *  @param y Equally long finite vertical coordinates.
 *  @param n Grid size per axis, clamped to at least two.
 *  @param bandwidth_x Kernel standard deviation along x, or nonpositive for automatic selection.
 *  @param bandwidth_y Kernel standard deviation along y, or nonpositive for automatic selection.
 *  @param out Receives an owned grid or zero on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2}, y[] = {0, 1, 0};
 *  datamunge_plot_Density2D grid = {0};
 *  datamunge_plot_kernel_density_2d(datamunge_cvec_f64_of(x, 3), datamunge_cvec_f64_of(y, 3), 8, 0, 0, &grid);
 *  datamunge_plot_Density2D_clear(&grid);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_kernel_density_2d(datamunge_cvec_f64 x, datamunge_cvec_f64 y,
    size_t n, double bandwidth_x, double bandwidth_y, datamunge_plot_Density2D* out);

/** @brief Computes highest-density thresholds from density evaluated at the observations.
 *  @param at_points Nonempty sample densities.
 *  @param coverage Requested shares, each in (0, 1).
 *  @param out Caller buffer with one threshold per requested share.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or a storage error.
 *  @par Example
 *  @code
 *  const double densities[] = {1, 2, 3, 4}, coverage[] = {.5};
 *  double threshold;
 *  datamunge_plot_density_levels(datamunge_cvec_f64_of(densities, 4), datamunge_cvec_f64_of(coverage, 1), &threshold);
 *  @endcode
 *  @see datamunge_plot_kernel_density_2d()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_density_levels(datamunge_cvec_f64 at_points,
    datamunge_cvec_f64 coverage, double* out);

/** @brief Draws the specified highest-density contour lines using a 60-by-60 grid.
 *  @param plot Destination builder.
 *  @param x At least two finite horizontal coordinates.
 *  @param y Equally long finite vertical coordinates.
 *  @param coverage Requested shares in (0, 1).
 *  @param color Line color.
 *  @param stroke_width Line width in pixels.
 *  @param out Receives the owned density estimate or zero on failure. Clear previous ownership first.
 *  @return A density, threshold or drawing status.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2}, y[] = {0, 1, 1}, p[] = {.5};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_plot_Density2D grid = {0};
 *    datamunge_plot_add_density_contours(&builder, datamunge_cvec_f64_of(x, 3), datamunge_cvec_f64_of(y, 3),
 *        datamunge_cvec_f64_of(p, 1), (datamunge_plot_RGB){0, 0, 0, 1}, 1.5, &grid);
 *    datamunge_plot_Density2D_clear(&grid);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @see datamunge_plot_density_levels()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_density_contours(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_f64 coverage, datamunge_plot_RGB color,
    double stroke_width, datamunge_plot_Density2D* out);

/** @brief Computes the Mahalanobis radius of a bivariate-normal coverage ellipse.
 *  @param level Coverage strictly between zero and one.
 *  @param out Receives the radius.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  double radius;
 *  datamunge_plot_ellipse_radius(.95, &radius);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_ellipse_radius(double level, double* out);

/** @brief Evaluates a closed covariance ellipse using a lower-triangular factor.
 *  @param center Coordinates of the ellipse center.
 *  @param covariance Positive semidefinite covariance in xx, xy, yy order.
 *  @param radius Nonnegative Mahalanobis radius.
 *  @param segments Number of segments, clamped to at least eight.
 *  @param x Caller array of max(segments, 8) + 1 horizontal coordinates.
 *  @param y Caller array of max(segments, 8) + 1 vertical coordinates.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code
 *  const double center[] = {0, 0}, covariance[] = {1, 0, 1};
 *  double x[9], y[9];
 *  datamunge_plot_ellipse_points(center, covariance, 1, 8, x, y);
 *  @endcode
 *  @see datamunge_plot_ellipse_radius()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_ellipse_points(const double center[2], const double covariance[3],
    double radius, size_t segments, double* x, double* y);

/** @brief Distinguishes covariance of observations from covariance of their mean. */
typedef enum datamunge_plot_EllipseKind {
  DATAMUNGE_PLOT_ELLIPSE_DATA, /**< Sample covariance. */
  DATAMUNGE_PLOT_ELLIPSE_MEAN  /**< Sample covariance divided by the sample size. */
} datamunge_plot_EllipseKind;

/** @brief Draws a 72-segment coverage ellipse for a coordinate sample.
 *  @param plot Destination builder.
 *  @param x At least three finite x coordinates.
 *  @param y Equally long finite y coordinates.
 *  @param level Coverage in (0, 1).
 *  @param kind Selects covariance of data or mean.
 *  @param color Outline color.
 *  @param fill_alpha Fill opacity, or zero to omit the fill.
 *  @param out_x Caller array of 73 horizontal coordinates.
 *  @param out_y Caller array of 73 vertical coordinates.
 *  @return A covariance, radius or drawing status.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2}, y[] = {0, 2, 1};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    double ex[73], ey[73];
 *    datamunge_plot_add_ellipse(&builder, datamunge_cvec_f64_of(x, 3), datamunge_cvec_f64_of(y, 3),
 *        .95, DATAMUNGE_PLOT_ELLIPSE_DATA, (datamunge_plot_RGB){0, 0, 0, 1}, 0, ex, ey);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @see datamunge_plot_ellipse_points()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_ellipse(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, double level, datamunge_plot_EllipseKind kind, datamunge_plot_RGB color,
    double fill_alpha, double out_x[73], double out_y[73]);

/** @brief Controls for stacked density ridges. */
typedef struct datamunge_plot_RidgelineOptions {
  double overlap;                    /**< Height of the tallest ridge in row spacings. */
  double bandwidth;                  /**< Positive fixed standard deviation, or zero for automatic. */
  size_t points;                     /**< Grid points per ridge, clamped to at least 16. */
  const datamunge_plot_RGB* palette; /**< Borrowed fill colors; NULL selects defaults. */
  size_t palette_count;              /**< Number of fill colors. */
  double fill_alpha;                 /**< Fill opacity. */
  bool common_scale;                 /**< Use one shared density maximum. */
} datamunge_plot_RidgelineOptions;

/** @brief Draws stacked density profiles on integer baselines, highest group first.
 *  @param plot Destination builder.
 *  @param groups Array of sample views, each at least two values.
 *  @param count Number of groups.
 *  @param labels Optional group labels.
 *  @param label_count Either zero or exactly count.
 *  @param options Bandwidth, sampling and style options.
 *  @return DATAMUNGE_OK or an input, allocation or drawing error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2};
 *  const datamunge_cvec_f64 group = datamunge_cvec_f64_of(x, 3);
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    const datamunge_plot_RidgelineOptions options = {.overlap = 1.4, .points = 64, .fill_alpha = .75};
 *    datamunge_plot_add_ridgeline(&builder, &group, 1, NULL, 0, options);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_ridgeline(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64* groups, size_t count, const datamunge_text* labels, size_t label_count,
    datamunge_plot_RidgelineOptions options);

/** @brief Controls for a scatter plot with marginal distributions. */
typedef struct datamunge_plot_MarginalOptions {
  bool density;                   /**< Use kernel profiles instead of histograms. */
  size_t bins;                    /**< Histogram bin count, clamped to at least one. */
  double margin_share;            /**< Marginal size as a share of the scatter range. */
  datamunge_plot_RGB point_color; /**< Scatter color. */
  datamunge_plot_RGB margin_color;/**< Profile fill color. */
} datamunge_plot_MarginalOptions;

/** @brief Draws a scatter plot with x distribution above it and y distribution to its right.
 *  @param plot Destination builder, normally empty.
 *  @param x At least two finite horizontal coordinates.
 *  @param y Equally long finite vertical coordinates.
 *  @param options Margin kind, size and style.
 *  @return DATAMUNGE_OK or an input, allocation or drawing error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2}, y[] = {0, 2, 1};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    const datamunge_plot_MarginalOptions options = {false, 10, .22, {37,99,235,.6}, {100,116,139,1}};
 *    datamunge_plot_marginal_plot(&builder, datamunge_cvec_f64_of(x, 3), datamunge_cvec_f64_of(y, 3), options);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_marginal_plot(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, datamunge_plot_MarginalOptions options);

DATAMUNGE_C_END
#endif
