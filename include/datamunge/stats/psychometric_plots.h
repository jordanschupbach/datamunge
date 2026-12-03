/** @file psychometric_plots.h
 *  @brief Psychometric figures in C: latent class profiles, item characteristic and category
 *         response curves with information, person-item maps, item-total diagnostics, agreement
 *         charts and polychoric correlations with thresholds.
 *
 *  Multi-panel figures take one builder per panel; the C++ wrapper lays them out in an RLayout.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; errors of the underlying statistics, colour scales, helpers and plot verbs
 *  pass through.
 *
 *  C++: datamunge/stats/psychometric_plots.hpp.
 */
#ifndef DATAMUNGE_STATS_PSYCHOMETRIC_PLOTS_H
#define DATAMUNGE_STATS_PSYCHOMETRIC_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/item_response.h>
#include <datamunge/stats/reliability.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The two panels of the C++ plot_latent_class_profiles() figure: class sizes and a heatmap
 *         of the item-response probabilities.
 *  @param sizes,heat The panels.
 *  @param class_probabilities,classes Mixing proportions (at least one class).
 *  @param item_probabilities,n_item_probabilities One classes x levels matrix per item.
 *  @param items,n_items Item names (one per matrix).
 *  @param categories,category_sizes,n_categories Optional category names per item (0 for codes).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_latent_class_profiles: one name per item",
 *          "...: one list of category names per item", "...: no classes", "...: item probabilities
 *          need one row per class", "...: one name per category", heatmap and verb errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_latent_class_profiles(
    datamunge_plot_PlotBuilder* sizes, datamunge_plot_PlotBuilder* heat, const double* class_probabilities,
    size_t classes, const datamunge_cmat_f64* item_probabilities, size_t n_item_probabilities,
    const datamunge_text* items, size_t n_items, const datamunge_text* const* categories,
    const size_t* category_sizes, size_t n_categories);

/** @brief The three panels of the C++ plot_item_curves() figure for a binary IRT fit: item
 *         characteristic curves, item information and test information with its standard error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_item_curves: one name per item",
 *          "plot_item_curves: the range must be positive", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_item_curves(datamunge_plot_PlotBuilder* icc,
                                                                 datamunge_plot_PlotBuilder* info,
                                                                 datamunge_plot_PlotBuilder* test,
                                                                 const datamunge_stats_IrtItem* fit_items,
                                                                 size_t n_fit_items, const datamunge_text* items,
                                                                 size_t n_items, double theta_range);

/** @brief The three panels of the C++ plot_item_curves() figure for a graded fit: category
 *         response curves of one item, item information and test information.
 *  @param categories,n_categories Category names of the chosen item (none: codes).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_item_curves: one name per item", "...: item
 *          index out of range", "...: the range must be positive", "...: one name per category of
 *          the chosen item", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_graded_item_curves(
    datamunge_plot_PlotBuilder* crc, datamunge_plot_PlotBuilder* info, datamunge_plot_PlotBuilder* test,
    const datamunge_stats_GradedItem* fit_items, size_t n_fit_items, const datamunge_text* items, size_t n_items,
    size_t item, const datamunge_text* categories, size_t n_categories, double theta_range);

/** @brief Histogram of EAP abilities above the axis and item difficulties below (C++
 *         plot_person_item_map()); items are staggered in a stable order of difficulty.
 *  @param fit_quadrature_points The fit's quadrature (for the EAP scores).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_person_item_map: one name and one response
 *          column per item", "plot_person_item_map: no responses", irt_scores() and verb errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_person_item_map(datamunge_plot_PlotBuilder* p,
                                                                     const datamunge_stats_IrtItem* fit_items,
                                                                     size_t n_fit_items, size_t fit_quadrature_points,
                                                                     datamunge_cmat_f64 responses,
                                                                     const datamunge_text* items, size_t n_items);

/** @brief The two panels of the C++ plot_item_total() figure: corrected item-rest correlations and
 *         alpha if each item is deleted.
 *  @param alpha An estimate with alpha.items item statistics.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_item_total: one name per item",
 *          "plot_item_total: no items", helper and verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_item_total(datamunge_plot_PlotBuilder* left,
                                                                datamunge_plot_PlotBuilder* right,
                                                                const datamunge_stats_AlphaEstimate* alpha,
                                                                const datamunge_text* items, size_t n_items);

/** @brief Bangdiwala's agreement chart of a k x k count table (C++ plot_agreement_chart()).
 *  @param rows,row_sizes,k The table, rows by the first rater.
 *  @param raters Axis names of the two raters.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_agreement_chart: empty table", "...: the
 *          table must be square", "...: one name per category", "...: every category needs a
 *          rating from both raters", cohen_kappa() and verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_agreement_chart(datamunge_plot_PlotBuilder* p,
                                                                     const size_t* const* rows,
                                                                     const size_t* row_sizes, size_t k,
                                                                     const datamunge_text* categories,
                                                                     size_t n_categories,
                                                                     const datamunge_text raters[2]);

/** @brief The two panels of the C++ plot_polychoric() figure: polychoric (upper) and Pearson (lower)
 *         correlations, and the thresholds of each variable.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_polychoric: need at least two variables",
 *          "...: one name per variable", "...: variables must have the same length", "...: every
 *          variable needs at least two categories", polychoric_matrix(), heatmap and verb errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_polychoric(datamunge_plot_PlotBuilder* heat,
                                                                datamunge_plot_PlotBuilder* thresholds,
                                                                const int* const* columns, const size_t* sizes,
                                                                size_t p, const datamunge_text* names,
                                                                size_t n_names);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PSYCHOMETRIC_PLOTS_H */
