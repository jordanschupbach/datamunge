/** @file histogram_equalization_analysis.h
 *  @brief Low-contrast diagonal test pattern, 16-bin grouping of an equalization histogram and a
 *         grayscale image plot written into a plot builder.
 *
 *  C++: datamunge/algorithms/histogram_equalization_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_HISTOGRAM_EQUALIZATION_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_HISTOGRAM_EQUALIZATION_ANALYSIS_H

#include <datamunge/algorithms/histogram_equalization.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Fills the test pattern 96 + ((i mod 64) 7 + (j mod 64) 5) mod 64 (values 96..159)
 *         after checking the dimensions.
 *  @param rows Row count.  @param columns Column count.  @param options Caps.
 *  @param out_rows @p rows caller rows of @p columns ints each (may be NULL when @p rows is 0).
 *  @return DATAMUNGE_OK; as datamunge_algorithms_equalization_dimensions(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_equalization_pattern(size_t rows, size_t columns,
                                                                          datamunge_algorithms_EqualizationOptions options,
                                                                          int* const* out_rows);

/** @brief Sums a 256-bin histogram into 16 groups of 16 consecutive bins.
 *  @param histogram 256 counts.  @param out Receives 16 sums.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("equalization grouped count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_equalization_hist16(const size_t* histogram, size_t* out);

/** @brief Draws an image with a 256-level gray palette over 0..255 (values clamped), first row
 *         at the top, axes hidden.
 *  @param p Builder (normally an empty plot).
 *  @param rows Row pointers.  @param row_sizes Their lengths.  @param row_count Number of rows.
 *  @param title Plot title.  @param max_pixels Pixel cap; 0 disables it.
 *  @return DATAMUNGE_OK; as datamunge_algorithms_equalization_geometry();
 *          DATAMUNGE_INVALID_ARGUMENT ("equalization image view needs at least2x2");
 *          DATAMUNGE_NO_MEMORY; or a plot verb error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_equalization_image_plot(datamunge_plot_PlotBuilder* p,
                                                                             const int* const* rows,
                                                                             const size_t* row_sizes, size_t row_count,
                                                                             datamunge_text title, size_t max_pixels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HISTOGRAM_EQUALIZATION_ANALYSIS_H */
