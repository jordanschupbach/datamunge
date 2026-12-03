/** @file did_plots.h
 *  @brief Difference-in-differences figures in C: event-study coefficients and group mean trends
 *         with their counterfactual paths, written into a plot builder.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY when allocation fails; plot verb errors pass through.
 *
 *  C++: datamunge/causal/did_plots.hpp (`plot_event_study()`, `plot_did_trends()`).
 */
#ifndef DATAMUNGE_CAUSAL_DID_PLOTS_H
#define DATAMUNGE_CAUSAL_DID_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/causal/staggered_did.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Event-study plot: dynamic effects by event time with pointwise intervals, pre-adoption
 *         coefficients in grey, post-adoption ones in blue, optional true effects in red.
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param event_study The event-study effects (staggered_did()'s event_study).
 *  @param n Their number.
 *  @param dynamic_overall The average post-adoption effect (for the subtitle).
 *  @param truth True effect at each event-study key, or NULL.
 *  @param ntruth Its length (0: none, otherwise n).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_event_study: empty event study",
 *          "plot_event_study: one true value per event time"), DATAMUNGE_NO_MEMORY, or a verb's
 *          error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_event_study(datamunge_plot_PlotBuilder* p,
                                                                   const datamunge_causal_AggregatedEffect* event_study,
                                                                   size_t n,
                                                                   const datamunge_causal_AggregatedEffect* dynamic_overall,
                                                                   const double* truth, size_t ntruth);

/** @brief Trend plot: the mean outcome by period of each adoption cohort (in increasing cohort
 *         order) and of the never-treated units, with each cohort's dashed counterfactual path.
 *
 *  Cohorts and periods are grouped by `<`-equivalence (0.0 and -0.0 together; the first row's
 *  value names the group). NaN cohorts or periods have no defined grouping.
 *  @param p The plot to write into.
 *  @param unit Unit of each row (only its length is used).
 *  @param nunit Its length.
 *  @param period Period of each row.
 *  @param nperiod Its length.
 *  @param cohort First treated period of each row's unit (0 for never treated).
 *  @param ncohort Its length.
 *  @param outcome Outcome of each row.
 *  @param noutcome Its length.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_did_trends: all columns must have the
 *          same length", "plot_did_trends: need never-treated units (cohort 0)"),
 *          DATAMUNGE_NO_MEMORY, or a verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_did_trends(datamunge_plot_PlotBuilder* p, const double* unit,
                                                                  size_t nunit, const double* period, size_t nperiod,
                                                                  const double* cohort, size_t ncohort,
                                                                  const double* outcome, size_t noutcome);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_DID_PLOTS_H */
