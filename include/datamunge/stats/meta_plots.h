/** @file meta_plots.h
 *  @brief Meta-analysis plots: forest, contour-enhanced funnel, Baujat, Galbraith, L'Abbe,
 *         leave-one-out and cumulative plots (C API).
 *
 *  The plot functions write onto a datamunge_plot_PlotBuilder (normally an empty plot). Study
 *  labels are optional (n_labels 0 gives "Study 1", "Study 2", ... or "1", "2", ...).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("<function>: one variance per effect", "<function>: need at least <k> studies",
 *  "<function>: effects must be finite and variances positive", "<function>: one label per
 *  study", ...), the errors of datamunge_stats_random_effects_meta() and
 *  datamunge_random_normal_quantile(), plot verb errors and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/meta_plots.hpp (plot_forest(), plot_funnel(), plot_baujat(),
 *  plot_galbraith(), plot_labbe(), plot_leave_one_out(), plot_cumulative_meta()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_META_PLOTS_H
#define DATAMUNGE_STATS_META_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/meta_analysis.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Forest plot (C++ plot_forest()): study intervals with squares sized by weight, the
 *         pooled diamond and, when tau2 > 0, the prediction interval.
 *  @param p Builder (normally an empty plot).
 *  @param effects Study effects.
 *  @param n_effects Number of effects.
 *  @param variances Their variances.
 *  @param n_variances Number of variances.
 *  @param fit The fit; its `weights` array holds `k` entries (borrowed).
 *  @param labels Study labels, or NULL / 0.
 *  @param n_labels Number of labels.
 *  @param ratio_scale Log-ratio effects: ratio tick labels.
 *  @param x_label Axis label (empty: default).
 *  @param confidence Study interval level in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_forest(datamunge_plot_PlotBuilder* p, const double* effects,
                                                            size_t n_effects, const double* variances,
                                                            size_t n_variances, const datamunge_stats_MetaAnalysis* fit,
                                                            const datamunge_text* labels, size_t n_labels,
                                                            bool ratio_scale, datamunge_text x_label, double confidence);

/** @brief Contour-enhanced funnel plot around the pooled estimate (C++ plot_funnel()).
 *  @param p Builder.  @param effects Study effects.  @param n_effects Their count.
 *  @param variances Their variances.  @param n_variances Their count.
 *  @param estimate Pooled estimate of the fit.  @param ratio_scale Ratio tick labels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_funnel(datamunge_plot_PlotBuilder* p, const double* effects,
                                                            size_t n_effects, const double* variances,
                                                            size_t n_variances, double estimate, bool ratio_scale);

/** @brief Baujat plot: contribution to Cochran's Q against influence (C++ plot_baujat()).
 *  @param p Builder.  @param effects Study effects (at least three).  @param n_effects Their count.
 *  @param variances Their variances.  @param n_variances Their count.
 *  @param labels Study labels, or NULL / 0.  @param n_labels Their count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_baujat(datamunge_plot_PlotBuilder* p, const double* effects,
                                                            size_t n_effects, const double* variances,
                                                            size_t n_variances, const datamunge_text* labels,
                                                            size_t n_labels);

/** @brief Galbraith (radial) plot (C++ plot_galbraith()).
 *  @param p Builder.  @param effects Study effects (at least two).  @param n_effects Their count.
 *  @param variances Their variances.  @param n_variances Their count.
 *  @param labels Study labels, or NULL / 0.  @param n_labels Their count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_galbraith(datamunge_plot_PlotBuilder* p, const double* effects,
                                                               size_t n_effects, const double* variances,
                                                               size_t n_variances, const datamunge_text* labels,
                                                               size_t n_labels);

/** @brief L'Abbe plot of treatment against control risk (C++ plot_labbe()).
 *  @param p Builder.
 *  @param treatment_events,treatment_size,control_events,control_size Four columns of @p k values.
 *  @param k Number of studies (at least one).
 *  @param n_treatment_size,n_control_events,n_control_size Lengths of the other columns (must be k).
 *  @param pooled_ratio Pooled risk ratio line (non-finite or <= 0: none).
 *  @param log_scale log10 axes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_labbe(datamunge_plot_PlotBuilder* p,
                                                           const double* treatment_events, size_t k,
                                                           const double* treatment_size, size_t n_treatment_size,
                                                           const double* control_events, size_t n_control_events,
                                                           const double* control_size, size_t n_control_size,
                                                           double pooled_ratio, bool log_scale);

/** @brief Leave-one-out random-effects estimates (C++ plot_leave_one_out()).
 *  @param p Builder.  @param effects Study effects (at least three).  @param n_effects Their count.
 *  @param variances Their variances.  @param n_variances Their count.
 *  @param options Random-effects options.
 *  @param labels Study labels, or NULL / 0.  @param n_labels Their count.
 *  @param ratio_scale Ratio tick labels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, meta-analysis errors, a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_leave_one_out(
    datamunge_plot_PlotBuilder* p, const double* effects, size_t n_effects, const double* variances,
    size_t n_variances, const datamunge_stats_RandomEffectsOptions* options, const datamunge_text* labels,
    size_t n_labels, bool ratio_scale);

/** @brief Cumulative random-effects estimates in study order (C++ plot_cumulative_meta()).
 *  @param p Builder.  @param effects Study effects (at least two).  @param n_effects Their count.
 *  @param variances Their variances.  @param n_variances Their count.
 *  @param options Random-effects options.
 *  @param labels Study labels, or NULL / 0.  @param n_labels Their count.
 *  @param ratio_scale Ratio tick labels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, meta-analysis errors, a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_cumulative_meta(
    datamunge_plot_PlotBuilder* p, const double* effects, size_t n_effects, const double* variances,
    size_t n_variances, const datamunge_stats_RandomEffectsOptions* options, const datamunge_text* labels,
    size_t n_labels, bool ratio_scale);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_META_PLOTS_H */
