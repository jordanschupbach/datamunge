/** @file jackknife_analysis.h
 *  @brief Named resampling statistics and jackknife plots (C++: jackknife_analysis.hpp).
 */
#ifndef DATAMUNGE_STATS_JACKKNIFE_ANALYSIS_H
#define DATAMUNGE_STATS_JACKKNIFE_ANALYSIS_H

#include <datamunge/plot/diagram.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/jackknife.h>

DATAMUNGE_C_BEGIN

/** @brief Native statistics available to resampling callbacks.
 *  @par Example
 *  @code
 *  datamunge_stats_JackknifeStatistic kind = DATAMUNGE_STATS_JACKKNIFE_MEAN;
 *  @endcode
 *  @see datamunge_stats_jackknife_statistic */
typedef enum datamunge_stats_JackknifeStatistic {
  DATAMUNGE_STATS_JACKKNIFE_MEAN = 0,          /**< Arithmetic mean. */
  DATAMUNGE_STATS_JACKKNIFE_POPULATION_VAR,   /**< Variance with denominator n. */
  DATAMUNGE_STATS_JACKKNIFE_SAMPLE_VAR,       /**< Variance with denominator n-1. */
  DATAMUNGE_STATS_JACKKNIFE_MEDIAN             /**< Median with midpoint for an even count. */
} datamunge_stats_JackknifeStatistic;

/** @brief Returns a stateless callback using the canonical vector statistic.
 *  A finite singleton has zero population variance. Empty samples, nonfinite values and
 *  insufficient sizes follow the native vector rules. Callbacks ignore userdata.
 *  @param kind Statistic to use.
 *  @param out Receives the callback, which borrows an array of n doubles per call.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an unknown statistic or missing output.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 4};
 *  datamunge_stats_SampleStatistic mean = NULL;
 *  datamunge_stats_JackknifeResult fit = {0};
 *  datamunge_stats_jackknife_statistic(DATAMUNGE_STATS_JACKKNIFE_MEAN, &mean);
 *  datamunge_stats_jackknife(x, 3, mean, NULL, &fit);
 *  datamunge_stats_JackknifeResult_free(&fit);
 *  @endcode
 *  @see datamunge_stats_jackknife */
DATAMUNGE_C_API datamunge_status datamunge_stats_jackknife_statistic(int kind,
    datamunge_stats_SampleStatistic* out);

/** @brief Draws the actual deletion statistic and algebraic pseudo-value for one observation.
 *  Validates the complete input count and the displayed values. The returned diagram owns
 *  its labels and retains no array references.
 *  @param sample Original observations.
 *  @param estimate Full-sample statistic.
 *  @param deletion Actual leave-one-out statistics in observation order.
 *  @param pseudo Algebraic pseudo-values in observation order.
 *  @param deleted Zero-based observation to display.
 *  @param max_elements Cap on the complete sample count, or zero to disable.
 *  @param out Receives the owned diagram, freed with datamunge_plot_Diagram_free.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR for the cap, DATAMUNGE_OUT_OF_RANGE for
 *  the index, DATAMUNGE_INVALID_ARGUMENT for invalid displayed data, or a graphics status.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 4}, loo[] = {3, 2.5, 1.5};
 *  datamunge_plot_Diagram* d = NULL;
 *  datamunge_stats_jackknife_deletion_diagram(datamunge_cvec_f64_of(x, 3), 7. / 3,
 *      datamunge_cvec_f64_of(loo, 3), datamunge_cvec_f64_of(x, 3), 2, 10000, &d);
 *  datamunge_plot_Diagram_free(d);
 *  @endcode
 *  @see datamunge_stats_jackknife_influence_plot */
DATAMUNGE_C_API datamunge_status datamunge_stats_jackknife_deletion_diagram(datamunge_cvec_f64 sample,
    double estimate, datamunge_cvec_f64 deletion, datamunge_cvec_f64 pseudo, size_t deleted,
    size_t max_elements, datamunge_plot_Diagram** out);

/** @brief Adds a deletion-statistic scatter and full-estimate reference to a plot.
 *  Validates sample and deletion data before adding layers. The plot retains copies of values.
 *  @param plot Destination builder.
 *  @param sample Values of the deleted observations in original order.
 *  @param estimate Full-sample statistic.
 *  @param deletion Actual leave-one-out statistics in the same order.
 *  @param max_elements Cap on the complete sample count, or zero to disable.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR for the cap, DATAMUNGE_INVALID_ARGUMENT
 *  for invalid displayed data, DATAMUNGE_NO_MEMORY, or a graphics status.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 4}, loo[] = {3, 2.5, 1.5};
 *  datamunge_plot_RPlot* p = NULL;
 *  datamunge_plot_RPlot_create(&p);
 *  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(p);
 *  datamunge_stats_jackknife_influence_plot(&builder, datamunge_cvec_f64_of(x, 3), 7. / 3,
 *      datamunge_cvec_f64_of(loo, 3), 10000);
 *  datamunge_plot_RPlot_free(p);
 *  @endcode
 *  @see datamunge_stats_jackknife_deletion_diagram */
DATAMUNGE_C_API datamunge_status datamunge_stats_jackknife_influence_plot(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 sample, double estimate, datamunge_cvec_f64 deletion, size_t max_elements);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_JACKKNIFE_ANALYSIS_H */
