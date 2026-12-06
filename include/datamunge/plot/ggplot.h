#ifndef DATAMUNGE_PLOT_GGPLOT_H
#define DATAMUNGE_PLOT_GGPLOT_H

/** @file ggplot.h
 *  @brief Replay of grammar-of-graphics layers over borrowed, named frame columns.
 *  C++: ggplot.hpp.
 */
#include <datamunge/plot/ggplot_groups.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed frame column with its name. */
typedef struct datamunge_plot_GGColumn {
  datamunge_text name;                  /**< Column name. */
  datamunge_dstruct_ColumnView values;  /**< Values and any validity mask. */
} datamunge_plot_GGColumn;

/** @brief A borrowed frame for use in multiple panels. */
typedef struct datamunge_plot_GGFrame {
  const datamunge_plot_GGColumn* columns; /**< Distinct named columns. */
  size_t n_columns;                       /**< Number of column records. */
  size_t n_rows;                          /**< Number of rows in each column. */
} datamunge_plot_GGFrame;

/** @brief A draw operation in a GGPlot layer list. */
typedef enum datamunge_plot_GGGeom {
  DATAMUNGE_PLOT_GG_POINT,     /**< Scatter points. */
  DATAMUNGE_PLOT_GG_LINE,      /**< Connected points in x order. */
  DATAMUNGE_PLOT_GG_BAR,       /**< Discrete category counts. */
  DATAMUNGE_PLOT_GG_COL,       /**< Bars of supplied heights. */
  DATAMUNGE_PLOT_GG_HISTOGRAM, /**< Equal-width histogram. */
  DATAMUNGE_PLOT_GG_BOXPLOT,   /**< Grouped Tukey boxes. */
  DATAMUNGE_PLOT_GG_SMOOTH,    /**< Straight least-squares fit. */
  DATAMUNGE_PLOT_GG_AREA,      /**< Area under a sorted curve. */
  DATAMUNGE_PLOT_GG_RIBBON,    /**< Region between two sorted curves. */
  DATAMUNGE_PLOT_GG_DENSITY    /**< Filled Gaussian density. */
} datamunge_plot_GGGeom;

/** @brief Canvas appearance for a GGPlot panel. */
typedef enum datamunge_plot_GGTheme {
  DATAMUNGE_PLOT_GG_GRAY,    /**< Plot defaults. */
  DATAMUNGE_PLOT_GG_MINIMAL, /**< Pale grid and muted axes. */
  DATAMUNGE_PLOT_GG_BW,      /**< White canvas and dark axes. */
  DATAMUNGE_PLOT_GG_CLASSIC  /**< White canvas, dark axes, no grid. */
} datamunge_plot_GGTheme;

/** @brief A single configured layer. */
typedef struct datamunge_plot_GGLayer {
  datamunge_plot_GGGeom kind; /**< Operation to draw. */
  datamunge_plot_RGB color;   /**< Single-series color. */
  double size;                 /**< Point size or line width. */
  size_t bins;                 /**< Histogram bin count. */
  datamunge_text lower;       /**< Ribbon's lower column name. */
  datamunge_text upper;       /**< Ribbon's upper column name. */
} datamunge_plot_GGLayer;

/** @brief Appends a formatted numeric label to a caller-owned buffer.
 *  @param value Number to format.
 *  @param user Context.
 *  @param out Buffer to append to. No delimiter is needed.
 *  @return DATAMUNGE_OK or a failure to propagate.
 */
typedef datamunge_status (*datamunge_plot_GGFormat)(double value, void* user, datamunge_text_buffer* out);

/** @brief Optional adapter for a frontend's formula semantics.
 *  @param x Borrowed predictors.
 *  @param y Borrowed responses.
 *  @param count Aligned input length, at least two.
 *  @param at Two predictor coordinates, at the original extrema.
 *  @param fit Receives two fitted values.
 *  @param user Context.
 *  @return DATAMUNGE_OK or an error to propagate.
 */
typedef datamunge_status (*datamunge_plot_GGSmooth)(const double* x, const double* y, size_t count,
    const double* at, double* fit, void* user);

/** @brief Borrowed layer configuration for repeated panel rendering. */
typedef struct datamunge_plot_GGSpec {
  datamunge_text x;                          /**< x mapping. */
  datamunge_text y;                          /**< y mapping. */
  datamunge_text group;                      /**< Discrete grouping column, or empty. */
  const datamunge_plot_GGLayer* layers;      /**< Geoms in replay order. */
  size_t n_layers;                            /**< Number of layer records. */
  datamunge_plot_GGTheme theme;              /**< Canvas appearance. */
  const datamunge_plot_RGB* palette;         /**< Optional borrowed grouping colors. */
  size_t n_colors;                            /**< Zero selects the default palette. */
  datamunge_text title;                      /**< Main heading override. */
  datamunge_text x_label;                    /**< x-axis label override. */
  datamunge_text y_label;                    /**< y-axis label override. */
  datamunge_plot_GGFormat format;            /**< Optional locale-specific number formatting. */
  datamunge_plot_GGSmooth smooth;            /**< Optional frontend formula evaluation. */
  void* user;                                 /**< Context for the optional callbacks. */
} datamunge_plot_GGSpec;

/** @brief Owned facet order, labels and dimensions.
 *
 * Text facet labels borrow the input column strings. Numeric labels borrow the
 * result's storage, so the input frame and the result must outlive any label use.
 */
typedef struct datamunge_plot_GGFacets {
  datamunge_plot_GGGroups groups;      /**< Facet membership in display order. */
  datamunge_text* labels;              /**< One title per facet. */
  datamunge_text_buffer numeric_text; /**< Owns formatted numeric bytes. */
  size_t rows;                          /**< Number of rows in the grid. */
  size_t cols;                          /**< Number of columns in the grid. */
} datamunge_plot_GGFacets;

/** @brief Replays configured layers over a frame or a selected panel's rows.
 *  @param plot Destination builder.
 *  @param frame Borrowed named columns.
 *  @param rows Optional borrowed row indices. NULL selects the first count rows in order.
 *  @param count Number of selected rows.
 *  @param spec Layer configuration.
 *  @param panel_title Title to use if spec has no override.
 *  @return DATAMUNGE_OK or a validation, allocation, fit, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {0, 1}, y[] = {1, 2};
 *  const datamunge_plot_GGColumn columns[] = {
 *      {datamunge_text_of("x"), {0, 2, x, NULL, NULL}},
 *      {datamunge_text_of("y"), {0, 2, y, NULL, NULL}}};
 *  const datamunge_plot_GGFrame frame = {columns, 2, 2};
 *  const datamunge_plot_GGLayer layer = {DATAMUNGE_PLOT_GG_POINT, {37,99,235,1}, 3, 0, {0}, {0}};
 *  datamunge_plot_GGSpec spec = {0};
 *  spec.x = columns[0].name; spec.y = columns[1].name;
 *  spec.layers = &layer; spec.n_layers = 1;
 *  datamunge_plot_gg_panel(&builder, &frame, NULL, 2, &spec, datamunge_text_of("Example"));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gg_panel(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_GGFrame* frame, const size_t* rows, size_t count, const datamunge_plot_GGSpec* spec,
    datamunge_text panel_title);

/** @brief Plans stable facets and a grid in row-major panel order.
 *  @param frame Borrowed named data.
 *  @param column Facet key name.
 *  @param cols Requested grid width. Zero chooses the ceiling of the square root of the panel count.
 *  @param format Optional numeric label formatter. NULL uses six significant digits in the C locale.
 *  @param user Formatter context.
 *  @param out Receives the owned plan on success. Release with datamunge_plot_GGFacets_free().
 *  @return DATAMUNGE_OK or an error. An empty facet key column yields a plan with zero panels.
 *  @par Example
 *  @code{.c}
 *  const double keys[] = {3, 1, 3};
 *  const datamunge_plot_GGColumn column = {datamunge_text_of("key"), {0, 3, keys, NULL, NULL}};
 *  const datamunge_plot_GGFrame frame = {&column, 1, 3};
 *  datamunge_plot_GGFacets facets;
 *  datamunge_plot_gg_facets(&frame, column.name, 0, NULL, NULL, &facets);
 *  datamunge_plot_GGFacets_free(&facets);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gg_facets(const datamunge_plot_GGFrame* frame,
    datamunge_text column, size_t cols, datamunge_plot_GGFormat format, void* user, datamunge_plot_GGFacets* out);

/** @brief Releases and clears an initialized facet plan.
 *  @param facets Owned plan, or NULL.
 */
DATAMUNGE_C_API void datamunge_plot_GGFacets_free(datamunge_plot_GGFacets* facets);

DATAMUNGE_C_END
#endif
