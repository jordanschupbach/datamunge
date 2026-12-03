/** @file chart_layers.h
 *  @brief Statistical and geometric chart layers written onto a plot builder: steps, stems,
 *         ribbons, error bars, rectangles, grouped/stacked bars, ECDFs, arrows, contours,
 *         financial charts, Q-Q and Bland-Altman plots, Pareto charts, treemaps, arc diagrams,
 *         choropleths, radar charts and more.
 *
 *  Each function is one `graphics::RPlot` verb of the C++ API and writes onto any
 *  datamunge_plot_PlotBuilder (a C-owned datamunge_plot_RPlot or a C++ plot). Inputs are
 *  copied. Most verbs validate everything first and then write; the ones that are composed of
 *  several plot.h verbs (lollipop, dumbbell, forest, pareto, bland_altman, parallel_coordinates,
 *  ternary, treemap, radar, ...) write their layers in order, exactly as the C++ verbs do.
 *
 *  Matrix arguments are arrays of row views (datamunge_cvec_f64, any stride).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, among them
 *  "plot layer: expected matching nonempty finite coordinate vectors",
 *  "plot layer: expected strictly increasing coordinates",
 *  "plot layer: width must be positive and finite" and
 *  "plot layer: segment coordinates overflowed"; errors of the plot.h verbs, of
 *  datamunge_stats_acf()/datamunge_stats_pacf() and of the marching-squares contourer pass
 *  through; DATAMUNGE_NO_MEMORY when allocation fails.
 *
 *  C++: datamunge/plot/plot.hpp (`RPlot::steps()`, `RPlot::ribbon()`, ..., `RPlot::radar()`),
 *  implemented in src/datamunge/plot/chart_layers.cpp over this API.
 */
#ifndef DATAMUNGE_PLOT_CHART_LAYERS_H
#define DATAMUNGE_PLOT_CHART_LAYERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Step function: a horizontal run at y[i-1] then a vertical jump at x[i] (RPlot::steps).
 *  @return Errors for nonfinite or mismatched data, non-increasing x or a bad stroke width. */
DATAMUNGE_C_API datamunge_status datamunge_plot_steps(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                     const double* y, size_t ny, datamunge_text label,
                                                     datamunge_plot_RGB color, double stroke_width);

/** @brief One vertical segment from @p baseline to y[i] at each x[i] (RPlot::stems).
 *  @return Errors for nonfinite or mismatched data, a bad stroke width or a nonfinite baseline. */
DATAMUNGE_C_API datamunge_status datamunge_plot_stems(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                     const double* y, size_t ny, double baseline,
                                                     datamunge_plot_RGB color, double stroke_width);

/** @brief Stems of width 1.5 topped with markers (RPlot::lollipop).
 *  @return As datamunge_plot_stems(), or a bad marker size. */
DATAMUNGE_C_API datamunge_status datamunge_plot_lollipop(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                        const double* y, size_t ny, double baseline,
                                                        datamunge_plot_RGB color, double marker_size);

/** @brief Filled area between the curve and @p baseline (RPlot::area).
 *  @return Errors for bad data, fewer than two increasing x, or "area: baseline must be finite". */
DATAMUNGE_C_API datamunge_status datamunge_plot_area(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                    const double* y, size_t ny, double baseline,
                                                    datamunge_plot_RGB color);

/** @brief Filled band between @p lower and @p upper (RPlot::ribbon).
 *  @return Errors for bad data, fewer than two increasing x, or "ribbon: lower exceeds upper". */
DATAMUNGE_C_API datamunge_status datamunge_plot_ribbon(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                      const double* lower, size_t nlower, const double* upper,
                                                      size_t nupper, datamunge_plot_RGB color);

/** @brief The polygon datamunge_plot_ribbon() draws, written to caller buffers: x then x
 *         reversed, and @p upper then @p lower reversed (same checks and errors).
 *  @param out_x Receives 2 nx values (written only on success).
 *  @param out_y Receives 2 nx values (written only on success).
 *  @return DATAMUNGE_OK or the errors of datamunge_plot_ribbon(). */
DATAMUNGE_C_API datamunge_status datamunge_plot_ribbon_outline(const double* x, size_t nx, const double* lower,
                                                              size_t nlower, const double* upper, size_t nupper,
                                                              double* out_x, double* out_y);

/** @brief Vertical interval bars with optional caps of width @p cap_width (RPlot::error_bars).
 *  @return Errors for bad data, "error bars: cap width must be finite and nonnegative",
 *          "error bars: lower exceeds upper", a bad stroke width or overflowing caps. */
DATAMUNGE_C_API datamunge_status datamunge_plot_error_bars(datamunge_plot_PlotBuilder* p, const double* x,
                                                          size_t nx, const double* lower, size_t nlower,
                                                          const double* upper, size_t nupper, double cap_width,
                                                          datamunge_plot_RGB color, double stroke_width);

/** @brief One filled polygon per rectangle; only the first carries @p label (RPlot::rectangles).
 *  @return Errors for bad data or "rectangles: lower bound exceeds upper bound". */
DATAMUNGE_C_API datamunge_status datamunge_plot_rectangles(datamunge_plot_PlotBuilder* p, const double* left,
                                                          size_t nleft, const double* bottom, size_t nbottom,
                                                          const double* right, size_t nright, const double* top,
                                                          size_t ntop, datamunge_text label, datamunge_plot_RGB color);

/** @brief Horizontal bars from zero, centred on @p positions (RPlot::horizontal_bars).
 *  @return Errors for bad data or a bad bar height. */
DATAMUNGE_C_API datamunge_status datamunge_plot_horizontal_bars(datamunge_plot_PlotBuilder* p, const double* positions,
                                                               size_t npositions, const double* values,
                                                               size_t nvalues, datamunge_text label,
                                                               datamunge_plot_RGB color, double bar_height);

/** @brief Side-by-side bars, one series per row of @p values (RPlot::grouped_bars).
 *  @param labels One label per series, or none.
 *  @param colors Series colours (recycled), or none for the built-in six.
 *  @return Errors for bad data, "bar groups: expected one label per series or no labels",
 *          "grouped bars: group bounds overflowed" or a bad width. */
DATAMUNGE_C_API datamunge_status datamunge_plot_grouped_bars(datamunge_plot_PlotBuilder* p, const double* x,
                                                            size_t nx, const datamunge_cvec_f64* values,
                                                            size_t nvalues, const datamunge_text* labels,
                                                            size_t nlabels, const datamunge_plot_RGB* colors,
                                                            size_t ncolors, double group_width);

/** @brief Stacked bars (positive values stack up, negative down) (RPlot::stacked_bars).
 *  @return As datamunge_plot_grouped_bars(), or nonfinite stack bounds. */
DATAMUNGE_C_API datamunge_status datamunge_plot_stacked_bars(datamunge_plot_PlotBuilder* p, const double* x,
                                                            size_t nx, const datamunge_cvec_f64* values,
                                                            size_t nvalues, const datamunge_text* labels,
                                                            size_t nlabels, const datamunge_plot_RGB* colors,
                                                            size_t ncolors, double bar_width);

/** @brief Waterfall chart of running totals (RPlot::waterfall).
 *  @return Errors for bad data, non-increasing x, a bad width or nonfinite totals. */
DATAMUNGE_C_API datamunge_status datamunge_plot_waterfall(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                         const double* changes, size_t nchanges, double bar_width,
                                                         datamunge_plot_RGB increase, datamunge_plot_RGB decrease);

/** @brief Empirical CDF as a step line (RPlot::ecdf). The sample is sorted with a stable sort.
 *  @return Errors for an empty or nonfinite sample or a bad stroke width. */
DATAMUNGE_C_API datamunge_status datamunge_plot_ecdf(datamunge_plot_PlotBuilder* p, const double* sample, size_t n,
                                                    datamunge_text label, datamunge_plot_RGB color,
                                                    double stroke_width);

/** @brief Rug ticks from @p bottom to @p top at each x (RPlot::rug).
 *  @return "rug: tick endpoints must differ", or as datamunge_plot_stems(). */
DATAMUNGE_C_API datamunge_status datamunge_plot_rug(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                   double bottom, double top, datamunge_plot_RGB color);

/** @brief One scatter layer per positive radius; the first carries @p label (RPlot::bubbles).
 *  @return Errors for bad data or "bubbles: radii must be nonnegative". */
DATAMUNGE_C_API datamunge_status datamunge_plot_bubbles(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                       const double* y, size_t ny, const double* radii,
                                                       size_t nradii, datamunge_text label, datamunge_plot_RGB color);

/** @brief Arrows from (x, y) by (dx, dy) with heads of relative size @p head_fraction
 *         (RPlot::arrows).
 *  @return Errors for bad data, "arrows: head fraction must be in [0, 1]", a bad stroke width
 *          or overflowing coordinates. */
DATAMUNGE_C_API datamunge_status datamunge_plot_arrows(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                      const double* y, size_t ny, const double* dx, size_t ndx,
                                                      const double* dy, size_t ndy, double head_fraction,
                                                      datamunge_plot_RGB color, double stroke_width);

/** @brief Iso-line of @p z at @p level by marching squares (RPlot::contour).
 *  @param z One row per y, each with one value per x.
 *  @return Errors for bad axes, "contour: grid must have y rows of x samples", a bad stroke
 *          width, or the marching-squares errors (nonfinite samples or level). */
DATAMUNGE_C_API datamunge_status datamunge_plot_contour(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                       const double* y, size_t ny, const datamunge_cvec_f64* z,
                                                       size_t nz, double level, datamunge_plot_RGB color,
                                                       double stroke_width);

/** @brief Candlestick chart (RPlot::candlesticks).
 *  @return Errors for bad data, non-increasing x, a bad width, or "financial chart: quote lies
 *          outside its low/high or has invalid bounds". */
DATAMUNGE_C_API datamunge_status datamunge_plot_candlesticks(datamunge_plot_PlotBuilder* p, const double* x,
                                                            size_t nx, const double* open, size_t nopen,
                                                            const double* high, size_t nhigh, const double* low,
                                                            size_t nlow, const double* close, size_t nclose,
                                                            double width, datamunge_plot_RGB rising,
                                                            datamunge_plot_RGB falling);

/** @brief Open-high-low-close bars (RPlot::ohlc).
 *  @return As datamunge_plot_candlesticks(). */
DATAMUNGE_C_API datamunge_status datamunge_plot_ohlc(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                    const double* open, size_t nopen, const double* high,
                                                    size_t nhigh, const double* low, size_t nlow,
                                                    const double* close, size_t nclose, double width,
                                                    datamunge_plot_RGB rising, datamunge_plot_RGB falling);

/** @brief Dumbbell chart: a grey segment and two markers per row (RPlot::dumbbell).
 *  @return Errors for bad data. */
DATAMUNGE_C_API datamunge_status datamunge_plot_dumbbell(datamunge_plot_PlotBuilder* p, const double* positions,
                                                        size_t npositions, const double* start, size_t nstart,
                                                        const double* end, size_t nend, datamunge_plot_RGB first,
                                                        datamunge_plot_RGB second);

/** @brief Dot plot stacking equal values (RPlot::dot_stack). The sample is sorted with a stable
 *         sort.
 *  @return Errors for bad data or a bad marker size. */
DATAMUNGE_C_API datamunge_status datamunge_plot_dot_stack(datamunge_plot_PlotBuilder* p, const double* sample,
                                                         size_t n, datamunge_plot_RGB color, double marker_size);

/** @brief Back-to-back horizontal bars (RPlot::population_pyramid).
 *  @return Errors for bad data, "population pyramid: counts must be nonnegative" or a bad height. */
DATAMUNGE_C_API datamunge_status datamunge_plot_population_pyramid(datamunge_plot_PlotBuilder* p,
                                                                  const double* positions, size_t npositions,
                                                                  const double* left, size_t nleft,
                                                                  const double* right, size_t nright,
                                                                  datamunge_text left_label,
                                                                  datamunge_text right_label, double bar_height);

/** @brief Line through the histogram bar tops, closed to zero at both ends
 *         (RPlot::frequency_polygon).
 *  @return Errors of datamunge_plot_hist(), or nonfinite end points. */
DATAMUNGE_C_API datamunge_status datamunge_plot_frequency_polygon(datamunge_plot_PlotBuilder* p, const double* sample,
                                                                 size_t n, size_t bins, datamunge_plot_RGB color);

/** @brief Two-sample Q-Q plot (RPlot::qqplot). The samples are sorted with a stable sort.
 *  @return Errors for bad data or "qqplot: need at least two values per sample". */
DATAMUNGE_C_API datamunge_status datamunge_plot_qqplot(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                      const double* y, size_t ny, datamunge_plot_RGB color);

/** @brief Bland-Altman agreement plot (RPlot::bland_altman).
 *  @return Errors for bad data, fewer than two pairs or nonfinite agreement limits. */
DATAMUNGE_C_API datamunge_status datamunge_plot_bland_altman(datamunge_plot_PlotBuilder* p, const double* first,
                                                            size_t nfirst, const double* second, size_t nsecond,
                                                            datamunge_plot_RGB color);

/** @brief Stems of the (partial) autocorrelations (RPlot::autocorrelation).
 *  @return Errors for bad data, or of datamunge_stats_acf() / datamunge_stats_pacf(). */
DATAMUNGE_C_API datamunge_status datamunge_plot_autocorrelation(datamunge_plot_PlotBuilder* p, const double* sample,
                                                               size_t n, size_t max_lag, bool partial,
                                                               datamunge_plot_RGB color);

/** @brief Forest plot: interval segments and point estimates (RPlot::forest).
 *  @return Errors for bad data or "forest: estimate must lie within its interval". */
DATAMUNGE_C_API datamunge_status datamunge_plot_forest(datamunge_plot_PlotBuilder* p, const double* positions,
                                                      size_t npositions, const double* estimate, size_t nestimate,
                                                      const double* lower, size_t nlower, const double* upper,
                                                      size_t nupper, datamunge_plot_RGB color);

/** @brief Pareto chart: descending share bars (stable order) and the cumulative line
 *         (RPlot::pareto).
 *  @param labels One label per count, or none for "1", "2", ...
 *  @return Errors for bad data or "pareto: expected nonnegative weights, positive total and one
 *          label per category". */
DATAMUNGE_C_API datamunge_status datamunge_plot_pareto(datamunge_plot_PlotBuilder* p, const double* counts, size_t n,
                                                      const datamunge_text* labels, size_t nlabels,
                                                      datamunge_plot_RGB color);

/** @brief Stacked ribbons, one per row of @p values (RPlot::stacked_area).
 *  @return Errors for bad data or "stacked area: heights must be nonnegative and cumulative
 *          bounds finite". */
DATAMUNGE_C_API datamunge_status datamunge_plot_stacked_area(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                            const datamunge_cvec_f64* values, size_t nvalues,
                                                            const datamunge_plot_RGB* colors, size_t ncolors);

/** @brief Parallel-coordinates lines of rows normalised to [0, 1] (RPlot::parallel_coordinates).
 *  @return "parallel coordinates: need two or more axes with matching labels" or "parallel
 *          coordinates: each row must have one normalized value per axis". */
DATAMUNGE_C_API datamunge_status datamunge_plot_parallel_coordinates(datamunge_plot_PlotBuilder* p,
                                                                    const datamunge_cvec_f64* rows, size_t nrows,
                                                                    const datamunge_text* labels, size_t nlabels,
                                                                    datamunge_plot_RGB color);

/** @brief Ternary (simplex) scatter of three-part compositions (RPlot::ternary).
 *  @return "ternary: need triples and either three labels or none", bad rows. */
DATAMUNGE_C_API datamunge_status datamunge_plot_ternary(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* values,
                                                       size_t nvalues, const datamunge_text* labels, size_t nlabels,
                                                       datamunge_plot_RGB color);

/** @brief Oblique wireframe of a surface z[j][i] over (x[i], y[j]) (RPlot::wireframe).
 *  @return Errors for bad axes or "wireframe: expected one grid row per y coordinate". */
DATAMUNGE_C_API datamunge_status datamunge_plot_wireframe(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                         const double* y, size_t ny, const datamunge_cvec_f64* z,
                                                         size_t nz, datamunge_plot_RGB color);

/** @brief Binary-split treemap of positive weights in the unit square (RPlot::treemap).
 *  @return "treemap: expected positive weights and matching optional labels", "treemap: weights
 *          cannot be resolved at the supplied scale", "treemap: tile is below coordinate
 *          resolution". */
DATAMUNGE_C_API datamunge_status datamunge_plot_treemap(datamunge_plot_PlotBuilder* p, const double* weights, size_t n,
                                                       const datamunge_text* labels, size_t nlabels,
                                                       const datamunge_plot_RGB* colors, size_t ncolors);

/** @brief Arc diagram: half circles between node positions (RPlot::arc_diagram).
 *  @return Errors for bad positions, "arc diagram: mismatched edge vectors" or "arc diagram:
 *          invalid edge endpoint". */
DATAMUNGE_C_API datamunge_status datamunge_plot_arc_diagram(datamunge_plot_PlotBuilder* p, const double* positions,
                                                           size_t npositions, const size_t* from, size_t nfrom,
                                                           const size_t* to, size_t nto, datamunge_plot_RGB color);

/** @brief One polygon per value, coloured by datamunge_plot_value_colors() (RPlot::choropleth).
 *  @param palette Palette, or none for viridis(256).
 *  @return "choropleth: expected a coordinate ring for each value", "choropleth: rings need at
 *          least three vertices", "choropleth: color scale overflows", bad data. */
DATAMUNGE_C_API datamunge_status datamunge_plot_choropleth(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* x,
                                                          size_t nx, const datamunge_cvec_f64* y, size_t ny,
                                                          const double* values, size_t nvalues,
                                                          const datamunge_plot_RGB* palette, size_t npalette);

/** @brief Radar (spider) chart of values in [0, 1] (RPlot::radar).
 *  @return "radar: need at least three normalized values and matching optional labels". */
DATAMUNGE_C_API datamunge_status datamunge_plot_radar(datamunge_plot_PlotBuilder* p, const double* values, size_t n,
                                                     const datamunge_text* labels, size_t nlabels,
                                                     datamunge_plot_RGB color);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_CHART_LAYERS_H */
