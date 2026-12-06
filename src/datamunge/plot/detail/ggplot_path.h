#ifndef DATAMUNGE_PLOT_DETAIL_GGPLOT_PATH_H
#define DATAMUNGE_PLOT_DETAIL_GGPLOT_PATH_H

/** @file ggplot_path.h
 *  @brief Shared abscissa ordering for paths in one GGPlot replay.
 */
#include <datamunge/plot/plot.h>

/** @brief Source arrays and style for a curve or band. */
typedef struct Path {
  const double* x;           /**< Borrowed input abscissas. */
  const double* y;           /**< Borrowed ordinates, or lower bounds for a ribbon. */
  const double* upper;       /**< Upper bounds of a ribbon, or NULL. */
  size_t count;               /**< Points in each source array. */
  datamunge_text label;      /**< Legend text for lines. */
  datamunge_plot_RGB color;  /**< Line or fill color. */
  double width;              /**< Stroke width for lines. */
} Path;

/** @brief Selects the geometry and its endpoint structure. */
typedef enum Shape {
  LINE,   /**< Unclosed line. */
  AREA,   /**< Polygon closed at a zero baseline. */
  RIBBON  /**< Polygon with forward upper and reversed lower edges. */
} Shape;

/** @brief The owned permutation of one immutable borrowed x column. */
typedef struct PathOrder {
  const double* x; /**< Borrowed abscissas. */
  size_t count;    /**< Number of abscissas. */
  size_t* rows;    /**< Sorted indices and trailing merge scratch. Release with datamunge_free. */
} PathOrder;

/** @brief Draws a path, sharing a permutation when the optional cache has the same immutable abscissas.
 *  @param plot Destination builder.
 *  @param path Coordinates and style.
 *  @param shape Path kind.
 *  @param cache Optional zero-initialized scratch shared by layers of one panel.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 */
datamunge_status datamunge_plot_gg_draw_path(datamunge_plot_PlotBuilder* plot, Path path, Shape shape, PathOrder* cache);

#endif
