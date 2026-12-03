/** @file test_reference_plots.h
 *  @brief Null distribution, rejection region and observed statistic of a test (C API).
 *
 *  The plot function writes onto a datamunge_plot_PlotBuilder (normally an empty plot).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) for a non-finite statistic
 *  ("test_reference_plot: statistic must be finite"), the errors of
 *  datamunge_stats_reference_critical_values(), datamunge_stats_reference_p_value() and
 *  datamunge_stats_null_reference_density(), plot verb errors and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/test_reference_plots.hpp (test_reference_plot()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_TEST_REFERENCE_PLOTS_H
#define DATAMUNGE_STATS_TEST_REFERENCE_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <datamunge/stats/null_reference.h>

DATAMUNGE_C_BEGIN

/** @brief Plots a test's null distribution (C++ test_reference_plot()): density curve or
 *         probability spikes, the rejection region in red and the observed statistic.
 *  @param p Builder (normally an empty plot).
 *  @param reference The null reference (borrowed).
 *  @param statistic Observed statistic (finite).
 *  @param alternative Tail of the test.
 *  @param alpha Significance level in (0, 1).
 *  @param statistic_name x-axis label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a non-finite statistic, a discrete
 *          reference without support points (undefined behaviour in the former C++) or the
 *          reference functions' errors, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_test_reference_plot(datamunge_plot_PlotBuilder* p,
                                                                    const datamunge_stats_NullReference* reference,
                                                                    double statistic,
                                                                    datamunge_stats_Alternative alternative,
                                                                    double alpha, datamunge_text statistic_name);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TEST_REFERENCE_PLOTS_H */
