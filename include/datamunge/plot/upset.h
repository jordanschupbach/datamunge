#ifndef DATAMUNGE_PLOT_UPSET_H
#define DATAMUNGE_PLOT_UPSET_H

/** @file upset.h
 *  @brief Exclusive set intersections and UpSet plots.
 *  C++: graph_charts.hpp.
 */
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Owned table of the distinct nonempty membership patterns. */
typedef struct datamunge_plot_UpsetIntersections {
  uint8_t* members; /**< Row-major Boolean flags, normalized to 0 or 1. */
  size_t* counts;   /**< Number of items with each pattern. */
  size_t count;     /**< Number of distinct nonempty patterns. */
  size_t width;     /**< Number of Boolean flags per pattern. */
} datamunge_plot_UpsetIntersections;

/** @brief Counts exclusive intersections, ordered by decreasing frequency and then first appearance.
 *  @param membership Borrowed membership rows. A nonzero entry denotes membership.
 *  @param count Number of item rows.
 *  @param out Receives the owned result on success. Release it with datamunge_plot_upset_intersections_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for inconsistent row widths,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const uint8_t flags[] = {1, 0, 1, 1, 1, 0};
 *  const datamunge_cvec_u8 rows[] = {{flags, 2, 1}, {flags + 2, 2, 1}, {flags + 4, 2, 1}};
 *  datamunge_plot_UpsetIntersections result;
 *  datamunge_plot_upset_intersections(rows, 3, &result); // counts 2, 1
 *  datamunge_plot_upset_intersections_free(&result);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_upset_intersections(const datamunge_cvec_u8* membership,
    size_t count, datamunge_plot_UpsetIntersections* out);

/** @brief Releases the owned member flags and counts and clears the result.
 *  @param intersections An initialized result to release, or NULL.
 */
DATAMUNGE_C_API void datamunge_plot_upset_intersections_free(datamunge_plot_UpsetIntersections* intersections);

/** @brief Draws exclusive-count bars, a membership dot matrix and per-set sizes.
 *  @param plot Destination builder, typically a fresh plot.
 *  @param membership Borrowed item rows with one flag per set.
 *  @param count Number of items.
 *  @param set_names Borrowed set names.
 *  @param n_names Number of names, matching the width when there are item rows.
 *  @param max_intersections Maximum number of bars. Zero displays every intersection.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code{.c}
 *  const uint8_t flags[] = {1, 0, 1, 1};
 *  const datamunge_cvec_u8 rows[] = {{flags, 2, 1}, {flags + 2, 2, 1}};
 *  const datamunge_text names[] = {datamunge_text_of("A"), datamunge_text_of("B")};
 *  datamunge_plot_upset_plot(&builder, rows, 2, names, 2, 0);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_upset_plot(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_u8* membership, size_t count, const datamunge_text* set_names,
    size_t n_names, size_t max_intersections);

DATAMUNGE_C_END
#endif
