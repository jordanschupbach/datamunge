/** @file interval_layers.h
 *  @brief Interval and uncertainty layers for native plot builders.
 *  C++: datamunge/plot/interval_layers.hpp.
 */
#ifndef DATAMUNGE_PLOT_INTERVAL_LAYERS_H
#define DATAMUNGE_PLOT_INTERVAL_LAYERS_H

#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Adds a filled ribbon between two right-continuous step functions.
 *  @param plot Destination plot.
 *  @param x Strictly increasing positions, at least one.
 *  @param lower Lower bound at each position.
 *  @param upper Upper bound at each position.
 *  @param x_end Right edge. NaN extends by the final step width, or one for a single step.
 *  @param color Fill colour.
 *  @return DATAMUNGE_OK or an invalid argument, allocation or plot error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, lower[] = {.8, .4}, upper[] = {1, .6};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_plot_add_step_ribbon(&plot, datamunge_cvec_f64_of(x, 2), datamunge_cvec_f64_of(lower, 2),
 *        datamunge_cvec_f64_of(upper, 2), 2, (datamunge_plot_RGB){37, 99, 235, .2});
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_step_ribbon(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 lower, datamunge_cvec_f64 upper, double x_end,
    datamunge_plot_RGB color);

/** @brief A fan-chart band borrowing lower and upper bounds at every x position.
 *  @par Example
 *  @code
 *  const double lo[] = {0, 0}, hi[] = {2, 3};
 *  datamunge_plot_FanBand band = {0.95, datamunge_cvec_f64_of(lo, 2), datamunge_cvec_f64_of(hi, 2)};
 *  @endcode
 */
typedef struct datamunge_plot_FanBand {
  double level; /**< Nominal coverage, such as 0.95. */
  datamunge_cvec_f64 lower; /**< Lower bounds. */
  datamunge_cvec_f64 upper; /**< Upper bounds. */
} datamunge_plot_FanBand;

/** @brief Appends fan bands in descending coverage, the centre line, and a legend.
 *  @param plot Destination builder.
 *  @param x Strictly increasing positions, at least two.
 *  @param center Central values at those positions.
 *  Equal coverage preserves input order and NaN coverage follows numeric coverage.
 *  @param bands Input bands, borrowed during the call.
 *  @param count Number of bands. Zero draws just the centre line.
 *  @param color Line colour and base colour for the band fills.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, lo[] = {0, 0}, hi[] = {2, 3}, center[] = {1, 2};
 *  datamunge_plot_FanBand band = {0.95, datamunge_cvec_f64_of(lo, 2), datamunge_cvec_f64_of(hi, 2)};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_plot_add_fan(&plot, datamunge_cvec_f64_of(x, 2), datamunge_cvec_f64_of(center, 2),
 *        &band, 1, (datamunge_plot_RGB){37, 99, 235, 1});
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 *  @see datamunge_plot_add_step_ribbon(), C++ add_fan() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_fan(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 center, const datamunge_plot_FanBand* bands, size_t count,
    datamunge_plot_RGB color);

/** @brief Options for a dot-and-whisker plot; borrowed arrays use input row order.
 *  @par Example
 *  @code
 *  datamunge_plot_IntervalPlotOptions opted = {.sort = true, .color = {37, 99, 235, 1}};
 *  @endcode
 */
typedef struct datamunge_plot_IntervalPlotOptions {
  const datamunge_text* labels; /**< Optional labels, or NULL with zero count to number rows. */
  size_t label_count; /**< Number of labels. */
  datamunge_cvec_f64 inner_lower; /**< Optional inner lower bounds. */
  datamunge_cvec_f64 inner_upper; /**< Optional inner upper bounds. */
  bool sort; /**< Sort by ascending estimate, preserving ties. */
  double reference; /**< Vertical reference line, or NaN to omit it. */
  datamunge_plot_RGB color; /**< Interval colour and default point colour. */
  const datamunge_plot_RGB* point_colors; /**< Optional per-row colours. */
  size_t point_color_count; /**< Number of point colours. */
} datamunge_plot_IntervalPlotOptions;

/** @brief Writes the input or stable ascending order of interval estimates.
 *  NaNs, when sorted, follow the ordered estimates in input order.
 *  @param estimate Point estimates, possibly empty.
 *  @param sort True to sort. False preserves input order.
 *  @param order Caller-owned array with one position per estimate.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double estimate[] = {3, 1, 2};
 *  size_t order[3];
 *  datamunge_plot_interval_order(datamunge_cvec_f64_of(estimate, 3), true, order);
 *  @endcode
 *  @see datamunge_plot_interval_plot()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_interval_order(datamunge_cvec_f64 estimate,
    bool sort, size_t* order);

/** @brief Draws one or two intervals and a point on each labelled row.
 *  @param plot Destination, normally empty.
 *  @param estimate At least one point estimate.
 *  @param lower Outer lower bound for each estimate.
 *  @param upper Outer upper bound for each estimate.
 *  @param options Optional settings. NULL uses input order, numbered labels, blue, and no reference or inner bounds.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched data or bounds, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code
 *  const double estimate[] = {1}, lo[] = {0}, hi[] = {2};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_plot_interval_plot(&plot, datamunge_cvec_f64_of(estimate, 1), datamunge_cvec_f64_of(lo, 1),
 *        datamunge_cvec_f64_of(hi, 1), NULL);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 *  @see datamunge_plot_interval_order(), C++ interval_plot() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_interval_plot(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 estimate, datamunge_cvec_f64 lower, datamunge_cvec_f64 upper,
    const datamunge_plot_IntervalPlotOptions* options);

/** @brief Position of the rootogram bars relative to zero and the fitted curve. */
typedef enum datamunge_plot_RootogramStyle {
  DATAMUNGE_PLOT_ROOTOGRAM_HANGING, /**< Bars hang from the square-root expected frequency. */
  DATAMUNGE_PLOT_ROOTOGRAM_STANDING, /**< Bars start at zero. */
  DATAMUNGE_PLOT_ROOTOGRAM_SUSPENDED /**< Draws signed differences from zero and omits the fitted curve. */
} datamunge_plot_RootogramStyle;

/** @brief Draws observed and expected frequencies on a square-root scale.
 *  @param plot Destination, normally empty.
 *  @param counts Strictly increasing count values, at least one.
 *  @param observed Nonnegative observed frequencies.
 *  @param expected Nonnegative expected frequencies.
 *  @param style Bar placement.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code
 *  const double count[] = {0, 1}, observed[] = {4, 9}, expected[] = {4, 4};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_plot_rootogram(&plot, datamunge_cvec_f64_of(count, 2), datamunge_cvec_f64_of(observed, 2),
 *        datamunge_cvec_f64_of(expected, 2), DATAMUNGE_PLOT_ROOTOGRAM_HANGING);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 *  @see C++ rootogram() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_rootogram(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 counts, datamunge_cvec_f64 observed, datamunge_cvec_f64 expected,
    datamunge_plot_RootogramStyle style);

/** @brief Grid and axis options for small multiples.
 *  @par Example
 *  @code
 *  datamunge_plot_SmallMultipleOptions options = {3, true, true, 360, 300, {"Facets", 6}};
 *  @endcode
 */
typedef struct datamunge_plot_SmallMultipleOptions {
  size_t columns; /**< Zero chooses the ceiling of the square root of the level count. */
  bool share_x; /**< Use the union of panel data ranges on x. */
  bool share_y; /**< Use the union of panel data ranges on y. */
  size_t panel_width; /**< Width per cell in pixels. */
  size_t panel_height; /**< Height per cell in pixels. */
  datamunge_text title; /**< Optional figure title. Nonempty titles reserve a 40-pixel band. */
} datamunge_plot_SmallMultipleOptions;

/** @brief Canvas dimensions and grid of the drawn facets in row-major order.
 *  @par Example
 *  @code
 *  datamunge_plot_SmallMultipleGrid grid = {0};
 *  @endcode
 */
typedef struct datamunge_plot_SmallMultipleGrid {
  size_t rows; /**< Number of grid rows. */
  size_t columns; /**< Number of grid columns. */
  size_t width; /**< Total width in pixels. */
  size_t height; /**< Total height in pixels, including the title band. */
} datamunge_plot_SmallMultipleGrid;

/** @brief Returns a builder for a caller-owned panel at the requested index.
 *  Successive calls for an index must access the same plot; each returned builder need only
 *  remain usable until the next provider call.
 *  @param context Caller state.
 *  @param index Zero-based panel index.
 *  @param out Receives the builder.
 *  @return DATAMUNGE_OK or the status returned to the caller.
 */
typedef datamunge_status (*datamunge_plot_FacetPanel)(void* context, size_t index, datamunge_plot_PlotBuilder* out);

/** @brief Draws a facet after the native code sets its title.
 *  @param context Caller state.
 *  @param index Zero-based panel index.
 *  @param plot Builder borrowed for the callback.
 *  @return DATAMUNGE_OK or a status that stops construction.
 */
typedef datamunge_status (*datamunge_plot_FacetDraw)(void* context, size_t index, datamunge_plot_PlotBuilder* plot);

/** @brief Draws panels and applies shared limits padded by 5% or half a unit for constant axes.
 *  @param levels At least one panel title, in layout order.
 *  @param count Number of panels.
 *  @param panel Provides one empty caller-owned plot per index on its first invocation.
 *  @param draw Draws each titled panel once, in order.
 *  @param context Caller state passed to both callbacks.
 *  @param options Optional settings. NULL chooses automatic columns, shared axes and 360 x 300 pixel cells.
 *  @param grid Receives grid and canvas geometry on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or a callback or builder error.
 *  @par Example
 *  @code
 *  #include <datamunge/plot/interval_layers.h>
 *  static datamunge_status panel(void* state, size_t index, datamunge_plot_PlotBuilder* out) {
 *    datamunge_plot_RPlot** scenes = state;
 *    *out = datamunge_plot_RPlot_builder(scenes[index]);
 *    return DATAMUNGE_OK;
 *  }
 *  static datamunge_status draw(void* state, size_t index, datamunge_plot_PlotBuilder* out) {
 *    (void)state;
 *    const double x = 1, y = (double)index;
 *    return datamunge_plot_points(out, &x, 1, &y, 1, (datamunge_text){0},
 *        (datamunge_plot_RGB){37, 99, 235, 1}, 3);
 *  }
 *  int main(void) {
 *    datamunge_plot_RPlot* scenes[2] = {NULL, NULL};
 *    datamunge_status status = datamunge_plot_RPlot_create(&scenes[0]);
 *    if (status == DATAMUNGE_OK) status = datamunge_plot_RPlot_create(&scenes[1]);
 *    if (status == DATAMUNGE_OK) {
 *      const datamunge_text levels[] = {{"control", 7}, {"treated", 7}};
 *      datamunge_plot_SmallMultipleGrid grid;
 *      status = datamunge_plot_small_multiples(levels, 2, panel, draw, scenes, NULL, &grid);
 *    }
 *    datamunge_plot_RPlot_free(scenes[0]);
 *    datamunge_plot_RPlot_free(scenes[1]);
 *    return status != DATAMUNGE_OK;
 *  }
 *  @endcode
 *  @see datamunge_plot_scatter_facets(), C++ small_multiples() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_small_multiples(const datamunge_text* levels, size_t count,
    datamunge_plot_FacetPanel panel, datamunge_plot_FacetDraw draw, void* context,
    const datamunge_plot_SmallMultipleOptions* options, datamunge_plot_SmallMultipleGrid* grid);

/** @brief Draws a scatter panel per group in first-occurrence order.
 *  @param x Horizontal coordinates, at least one.
 *  @param y Vertical coordinates, same size as x.
 *  @param groups One label per point. Labels compare by their full byte sequence.
 *  @param group_count Number of labels.
 *  @param panel Provides one empty caller-owned plot per index on its first invocation.
 *  @param context Caller state passed to the provider.
 *  @param options Optional settings, as in datamunge_plot_small_multiples().
 *  @param grid Receives grid and canvas geometry on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or a callback or builder error.
 *  @par Example
 *  @code
 *  // With the two allocated scenes and panel provider from datamunge_plot_small_multiples():
 *  const double x[] = {1, 2}, y[] = {0, 3};
 *  const datamunge_text groups[] = {{"a", 1}, {"b", 1}};
 *  datamunge_plot_SmallMultipleGrid grid;
 *  datamunge_plot_scatter_facets(datamunge_cvec_f64_of(x, 2), datamunge_cvec_f64_of(y, 2),
 *      groups, 2, panel, scenes, NULL, &grid);
 *  @endcode
 *  @see datamunge_plot_small_multiples()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_scatter_facets(datamunge_cvec_f64 x, datamunge_cvec_f64 y,
    const datamunge_text* groups, size_t group_count, datamunge_plot_FacetPanel panel, void* context,
    const datamunge_plot_SmallMultipleOptions* options, datamunge_plot_SmallMultipleGrid* grid);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_INTERVAL_LAYERS_H */
