/** @file control_chart.h
 *  @brief Statistical process control charts (attribute, individuals, subgroup, EWMA, moving
 *         window, CUSUM, g/t and Hotelling T-squared charts) and their plot.
 *
 *  Every chart function fills a datamunge_stats_ControlChart whose points array is
 *  library-allocated (release with datamunge_stats_ControlChart_clear()); its title and
 *  statistic label are static strings. On failure the chart is left empty.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) for invalid inputs, with the C++
 *  messages ("control chart: invalid baseline size or limit multiplier", "control chart:
 *  observations must be nonempty and finite", ...); DATAMUNGE_OVERFLOW (std::overflow_error,
 *  "control chart: statistic or limit is not finite") when a statistic or limit is not a finite
 *  double; DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/control_chart.hpp (ControlChartOptions, ControlChartPoint,
 *  ControlChart, c_chart(), ...) wraps this API.
 */
#ifndef DATAMUNGE_STATS_CONTROL_CHART_H
#define DATAMUNGE_STATS_CONTROL_CHART_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Limit settings for charts that fit their baseline from the input (C++ ControlChartOptions). */
typedef struct datamunge_stats_ControlChartOptions {
  double sigma_multiplier; /**< Positive finite limit multiplier (3 by default). */
  size_t baseline_size;    /**< Leading observations or subgroups used to fit limits; 0 uses all. */
} datamunge_stats_ControlChartOptions;

/** @brief Statistic and limits at one plotted position (C++ ControlChartPoint, layout-identical). */
typedef struct datamunge_stats_ControlChartPoint {
  size_t index;  /**< One-based index of the input observation or subgroup. */
  double value;  /**< Plotted statistic. */
  double center; /**< Center line. */
  double lower;  /**< Lower control limit. */
  double upper;  /**< Upper control limit. */
  bool outside;  /**< True when value < lower or value > upper. */
} datamunge_stats_ControlChartPoint;

/** @brief A chart (C++ ControlChart): static labels and library-allocated points. */
typedef struct datamunge_stats_ControlChart {
  const char* title;                         /**< Default plot title (static storage). */
  const char* statistic;                     /**< Vertical axis label (static storage). */
  datamunge_stats_ControlChartPoint* points; /**< Ordered points (datamunge_alloc). */
  size_t n_points;                           /**< Number of points. */
  size_t capacity;                           /**< Allocated points. */
} datamunge_stats_ControlChart;

/** @brief Releases the points of a chart and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_ControlChart_clear(datamunge_stats_ControlChart* chart);

/** @brief Draws a chart (C++ ControlChart::plot()): limits, statistic and highlighted signals.
 *  @param p Builder (normally an empty plot).
 *  @param title Plot title.  @param statistic Vertical axis label.
 *  @param points Chart points.  @param n Number of points.
 *  @return DATAMUNGE_OK, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ControlChart_plot(datamunge_plot_PlotBuilder* p, datamunge_text title,
                                                                  datamunge_text statistic,
                                                                  const datamunge_stats_ControlChartPoint* points,
                                                                  size_t n);

/** @brief Poisson c-chart (C++ c_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_c_chart(const size_t* counts, size_t n,
                                                        datamunge_stats_ControlChartOptions options,
                                                        datamunge_stats_ControlChart* out);
/** @brief Poisson u-chart (C++ u_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_u_chart(const size_t* counts, size_t n, const double* exposure,
                                                        size_t n_exposure,
                                                        datamunge_stats_ControlChartOptions options,
                                                        datamunge_stats_ControlChart* out);
/** @brief Binomial p-chart (C++ p_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_p_chart(const size_t* counts, size_t n, const size_t* sizes,
                                                        size_t n_sizes, datamunge_stats_ControlChartOptions options,
                                                        datamunge_stats_ControlChart* out);
/** @brief Binomial np-chart at a fixed sample size (C++ np_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_np_chart(const size_t* counts, size_t n, size_t size,
                                                         datamunge_stats_ControlChartOptions options,
                                                         datamunge_stats_ControlChart* out);
/** @brief Laney p' chart (C++ laney_p_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_laney_p_chart(const size_t* counts, size_t n, const size_t* sizes,
                                                              size_t n_sizes,
                                                              datamunge_stats_ControlChartOptions options,
                                                              datamunge_stats_ControlChart* out);
/** @brief Laney u' chart (C++ laney_u_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_laney_u_chart(const size_t* counts, size_t n, const double* exposure,
                                                              size_t n_exposure,
                                                              datamunge_stats_ControlChartOptions options,
                                                              datamunge_stats_ControlChart* out);
/** @brief Individuals chart (C++ individuals_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_individuals_chart(const double* values, size_t n,
                                                                  datamunge_stats_ControlChartOptions options,
                                                                  datamunge_stats_ControlChart* out);
/** @brief Moving-range chart (C++ moving_range_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_moving_range_chart(const double* values, size_t n,
                                                                   datamunge_stats_ControlChartOptions options,
                                                                   datamunge_stats_ControlChart* out);
/** @brief X-bar chart with a range scale estimate (C++ xbar_chart()).
 *  @param groups One vector view per subgroup.  @param n_groups Number of subgroups.
 *  @return See the file comment ("control chart: unsupported subgroup size" for sizes outside 2..10). */
DATAMUNGE_C_API datamunge_status datamunge_stats_xbar_chart(const datamunge_cvec_f64* groups, size_t n_groups,
                                                           datamunge_stats_ControlChartOptions options,
                                                           datamunge_stats_ControlChart* out);
/** @brief R-chart (C++ r_chart()). @return See datamunge_stats_xbar_chart(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_r_chart(const datamunge_cvec_f64* groups, size_t n_groups,
                                                        datamunge_stats_ControlChartOptions options,
                                                        datamunge_stats_ControlChart* out);
/** @brief X-bar chart with an SD scale estimate (C++ xbar_s_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_xbar_s_chart(const datamunge_cvec_f64* groups, size_t n_groups,
                                                             datamunge_stats_ControlChartOptions options,
                                                             datamunge_stats_ControlChart* out);
/** @brief S-chart (C++ s_chart()). @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_s_chart(const datamunge_cvec_f64* groups, size_t n_groups,
                                                        datamunge_stats_ControlChartOptions options,
                                                        datamunge_stats_ControlChart* out);
/** @brief EWMA chart with known baseline (C++ ewma_chart()). @return See the file comment
 *         ("control chart: invalid target, scale or limit", "EWMA chart: lambda must be in (0, 1]"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_ewma_chart(const double* values, size_t n, double target,
                                                           double sigma, double lambda, double k,
                                                           datamunge_stats_ControlChart* out);
/** @brief Moving average chart (C++ moving_average_chart()). @return See the file comment
 *         ("moving average chart: invalid window"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_moving_average_chart(const double* values, size_t n, size_t window,
                                                                     double target, double sigma, double k,
                                                                     datamunge_stats_ControlChart* out);
/** @brief Moving SD chart (C++ moving_sd_chart()). @return See the file comment
 *         ("moving SD chart: invalid window"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_moving_sd_chart(const double* values, size_t n, size_t window,
                                                                double sigma, double k,
                                                                datamunge_stats_ControlChart* out);
/** @brief Upward and downward tabular CUSUM charts (C++ cusum_chart()).
 *  @param up Receives the upward chart.  @param down Receives the downward chart.
 *  @return See the file comment ("CUSUM chart: invalid reference"); both are empty on failure. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cusum_chart(const double* values, size_t n, double target,
                                                            double sigma, double reference, double decision,
                                                            datamunge_stats_ControlChart* up,
                                                            datamunge_stats_ControlChart* down);
/** @brief Geometric g-chart (C++ g_chart()). @return See the file comment
 *         ("control chart: tail probability underflows"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_g_chart(const size_t* gaps, size_t n,
                                                        datamunge_stats_ControlChartOptions options,
                                                        datamunge_stats_ControlChart* out);
/** @brief Exponential t-chart (C++ t_chart()). @return See the file comment
 *         ("t-chart: durations must be positive and finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_t_chart(const double* intervals, size_t n,
                                                        datamunge_stats_ControlChartOptions options,
                                                        datamunge_stats_ControlChart* out);
/** @brief Hotelling T-squared chart with known mean and covariance (C++ hotelling_t2_chart()).
 *  @param observations One vector view per observation.  @param n Number of observations.
 *  @param target Mean vector.  @param dim Its length.
 *  @param covariance dim x dim covariance.  @param alpha Upper tail probability.
 *  @return See the file comment ("Hotelling chart: ..." messages), or a chi_squared_quantile error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hotelling_t2_chart(const datamunge_cvec_f64* observations, size_t n,
                                                                   const double* target, size_t dim,
                                                                   datamunge_cmat_f64 covariance, double alpha,
                                                                   datamunge_stats_ControlChart* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONTROL_CHART_H */
