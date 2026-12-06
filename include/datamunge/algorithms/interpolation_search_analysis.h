/** @file interpolation_search_analysis.h
 *  @brief Interpolation search fixtures and native graphics of recorded probes. */
#ifndef DATAMUNGE_ALGORITHMS_INTERPOLATION_SEARCH_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_INTERPOLATION_SEARCH_ANALYSIS_H

#include <datamunge/algorithms/interpolation_search.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Copy one of the historical ten-entry sorted search examples.
 *  @param skew Whether to use 1 through 9 followed by 1000, instead of odds 1 through 19.
 *  @param out Caller buffer of ten integers. */
DATAMUNGE_C_API void datamunge_algorithms_interpolation_example_values(bool skew, int out[10]);

/** @brief Construct the all-zero-except-last sorted adversary for a missing key of one.
 *  @param n Number of entries, at least two.
 *  @param max_elements Complete element cap, or zero to disable it.
 *  @param out Receives an allocated array of n values; release with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_interpolation_adversary(size_t n, size_t max_elements, int** out);

/** @brief Build the interval/offset/probe diagram without rerunning the search.
 *  @param probe Actual recorded probe, or NULL for an absent probe.
 *  @param out Receives an owned diagram, released by datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_interpolation_probe_diagram(
    const datamunge_algorithms_InterpolationSearchProbe* probe,
    datamunge_plot_Diagram**                             out);

/** @brief Draw the original sorted values, actual secant/candidate, and requested key.
 *  @param values Borrowed complete input.
 *  @param n Number of input values.
 *  @param key Requested key for the horizontal reference.
 *  @param probe Actual recorded probe or NULL for an absent probe.
 *  @param max_elements Complete display cap, or zero to disable it.
 *  @param plot Empty scene builder. Builder failure may leave layers already added.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_interpolation_secant_plot(
    const int*                                           values,
    size_t                                               n,
    int                                                  key,
    const datamunge_algorithms_InterpolationSearchProbe* probe,
    size_t                                               max_elements,
    datamunge_plot_PlotBuilder*                          plot);

DATAMUNGE_C_END
#endif
