#ifndef DATAMUNGE_PLOT_GGPLOT_GROUPS_H
#define DATAMUNGE_PLOT_GGPLOT_GROUPS_H

/** @file ggplot_groups.h
 *  @brief Sorted row groups for grammar-of-graphics facets and geoms.
 *  C++: ggplot.hpp.
 */
#include <datamunge/dstruct/dataframe.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Owned row indices and offsets into consecutive groups. */
typedef struct datamunge_plot_GGGroups {
  size_t* rows;       /**< Input row indices in group order, stable within each group. */
  size_t* offsets;    /**< Start of each group and one past the final row. */
  size_t count;       /**< Number of nonempty groups. */
} datamunge_plot_GGGroups;

/** @brief Groups a numeric or text column in ascending key order.
 *  @param key Borrowed column; numeric NaN keys are omitted.
 *  @param out Receives owned row and offset arrays. Release with datamunge_plot_GGGroups_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for null keys or missing inputs,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double key[] = {2, 1, 2};
 *  datamunge_dstruct_ColumnView column = {0, 3, key, NULL, NULL};
 *  datamunge_plot_GGGroups groups;
 *  datamunge_plot_gg_groups(&column, &groups); // row order 1, 0, 2; two groups
 *  datamunge_plot_GGGroups_free(&groups);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gg_groups(const datamunge_dstruct_ColumnView* key,
    datamunge_plot_GGGroups* out);

/** @brief Releases group storage and clears the result.
 *  @param groups The initialized result, or NULL.
 */
DATAMUNGE_C_API void datamunge_plot_GGGroups_free(datamunge_plot_GGGroups* groups);

/** @brief Draws the counts of text keys with discrete axis labels.
 *  @param plot Destination builder.
 *  @param keys Borrowed keys, including any formatted numeric categories.
 *  @param count Number of keys.
 *  @param color Bar color.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text keys[] = {datamunge_text_of("b"), datamunge_text_of("a"), datamunge_text_of("b")};
 *  datamunge_plot_gg_bar(&builder, keys, 3, (datamunge_plot_RGB){37, 99, 235, 1});
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gg_bar(datamunge_plot_PlotBuilder* plot,
    const datamunge_text* keys, size_t count, datamunge_plot_RGB color);

/** @brief Draws externally supplied heights at discrete key positions, in input order.
 *  @param plot Destination builder.
 *  @param keys Borrowed labels, including duplicates.
 *  @param heights Bar heights, in label order.
 *  @param count Number of labels and bars.
 *  @param color Bar color.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text keys[] = {datamunge_text_of("b"), datamunge_text_of("a")};
 *  const double heights[] = {2, 1};
 *  datamunge_plot_gg_col_labels(&builder, keys, heights, 2, (datamunge_plot_RGB){37, 99, 235, 1});
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_gg_col_labels(datamunge_plot_PlotBuilder* plot,
    const datamunge_text* keys, const double* heights, size_t count, datamunge_plot_RGB color);

DATAMUNGE_C_END
#endif
