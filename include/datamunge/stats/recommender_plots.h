/** @file recommender_plots.h
 *  @brief Recommender graphics in C: users and items in a plane of two latent factors, and
 *         precision at k curves (with their computation), written into plot builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, plot verb
 *  and colour-scale errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/recommender_plots.hpp (plot_latent_factors(), precision_at_k(),
 *  plot_precision_at_k()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_RECOMMENDER_PLOTS_H
#define DATAMUNGE_STATS_RECOMMENDER_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options of datamunge_stats_plot_latent_factors() (C++ `LatentFactorPlotOptions`);
 *         arrays are borrowed. */
typedef struct datamunge_stats_LatentFactorPlotOptions {
  size_t factor_x;                   /**< Factor on the x axis (0-based). */
  size_t factor_y;                   /**< Factor on the y axis. */
  const double* item_values;         /**< Value per item for colour; NULL / 0 for one colour. */
  size_t n_item_values;              /**< Number of item values. */
  datamunge_text item_value_label;   /**< Colour-bar label. */
  const datamunge_text* item_labels; /**< Label per item; NULL / 0 for none. */
  size_t n_item_labels;              /**< Number of item labels. */
  datamunge_text title;              /**< Plot title. */
} datamunge_stats_LatentFactorPlotOptions;

/** @brief The C++ defaults: factors 0 and 1, no values or labels, "value", "Latent factors".
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_LatentFactorPlotOptions datamunge_stats_LatentFactorPlotOptions_default(void);

/** @brief Users (grey) and items (orange, or coloured by a value with a colour bar) in the plane
 *         of two latent factors (plot_latent_factors()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param users User factor matrix (one row per user).
 *  @param items Item factor matrix (one row per item, same rank).
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_latent_factors: need users and items of
 *          the same rank", "...: factor out of range", "...: one value and label per item",
 *          colour-scale and verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_latent_factors(datamunge_plot_PlotBuilder* p,
                                                                    datamunge_cmat_f64 users, datamunge_cmat_f64 items,
                                                                    const datamunge_stats_LatentFactorPlotOptions* options);

/** @brief Precision at k averaged over users (library-allocated). Release with
 *         datamunge_stats_PrecisionAtK_free(). */
typedef struct datamunge_stats_PrecisionAtK {
  double* precision; /**< precision[k - 1] for k = 1 ... max_k (NaN when no user has k candidates). */
  size_t* users;     /**< Users averaged at each k (those with at least k candidates). */
  size_t max_k;      /**< Length of both arrays. */
} datamunge_stats_PrecisionAtK;

/** @brief Releases the arrays of @p p and zeroes it (NULL is accepted). */
DATAMUNGE_C_API void datamunge_stats_PrecisionAtK_free(datamunge_stats_PrecisionAtK* p);

/** @brief Precision at k of a ranker: each user's candidates are ranked by decreasing score
 *         (ties keep their order) and the share of relevant ones among the first k is averaged
 *         over the users with at least k candidates (precision_at_k()).
 *  @param scores One score row per user.  @param n_scores Number of score rows.
 *  @param relevant One relevance row per user (nonzero = relevant).  @param n_relevant Its count.
 *  @param max_k Largest k.
 *  @param out Receives the curve (zeroed first).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("precision_at_k: one relevance list per user",
 *          "...: max_k must be positive", "...: scores and relevance differ in length", "...:
 *          scores must be finite"), DATAMUNGE_LENGTH_ERROR (max_k beyond any array),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_precision_at_k(const datamunge_cvec_f64* scores, size_t n_scores,
                                                               const datamunge_cvec_i32* relevant, size_t n_relevant,
                                                               size_t max_k, datamunge_stats_PrecisionAtK* out);

/** @brief One curve of datamunge_stats_plot_precision_at_k() (borrowed). */
typedef struct datamunge_stats_PrecisionAtKView {
  datamunge_text name;     /**< Ranker name. */
  const double* precision; /**< precision[k - 1]; non-finite values are skipped. */
  size_t size;             /**< Number of values. */
} datamunge_stats_PrecisionAtKView;

/** @brief Precision at k curves with an optional chance line (plot_precision_at_k()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param curves The curves (all of one length).  @param n Number of curves.
 *  @param baseline Chance level; NaN for none.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_precision_at_k: no curves", "...: curves
 *          differ in length", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_precision_at_k(datamunge_plot_PlotBuilder* p,
                                                                    const datamunge_stats_PrecisionAtKView* curves,
                                                                    size_t n, double baseline);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RECOMMENDER_PLOTS_H */
