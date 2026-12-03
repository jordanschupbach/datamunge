/** @file p_adjust.h
 *  @brief Multiple-comparison p-value adjustment (R's p.adjust) and resampling-based
 *         Westfall-Young / Romano-Wolf adjustments.
 *
 *  C++: datamunge/stats/p_adjust.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_P_ADJUST_H
#define DATAMUNGE_STATS_P_ADJUST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Adjustment methods, matching R's p.adjust.methods. */
typedef enum datamunge_stats_PAdjustMethod {
  DATAMUNGE_STATS_P_ADJUST_BONFERRONI = 0, /**< min(1, n p). */
  DATAMUNGE_STATS_P_ADJUST_HOLM = 1,       /**< Holm step-down. */
  DATAMUNGE_STATS_P_ADJUST_HOCHBERG = 2,   /**< Hochberg step-up. */
  DATAMUNGE_STATS_P_ADJUST_HOMMEL = 3,     /**< Hommel (Hochberg for n = 2). */
  DATAMUNGE_STATS_P_ADJUST_BH = 4,         /**< Benjamini-Hochberg FDR. */
  DATAMUNGE_STATS_P_ADJUST_BY = 5,         /**< Benjamini-Yekutieli FDR. */
  DATAMUNGE_STATS_P_ADJUST_NONE = 6        /**< Unchanged. */
} datamunge_stats_PAdjustMethod;

/** @brief Adjusts @p n p-values (unchanged for n <= 1 and for unknown methods).
 *  @param out Receives @p n adjusted values (caller buffer; may alias @p p only for n <= 1).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_p_adjust(const double* p, size_t n,
                                                          datamunge_stats_PAdjustMethod method, double* out);

/** @brief Parses a method name, case-insensitively (holm, hochberg, hommel, bonferroni, BH, BY,
 *         fdr, none).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT naming the accepted names. */
DATAMUNGE_C_API datamunge_status datamunge_stats_p_adjust_method(datamunge_text name,
                                                                 datamunge_stats_PAdjustMethod* out);

/** @brief Westfall-Young single-step minP adjustment.
 *  @param resampled_p @p resamples rows of @p m p-values each.  @param sorted_p Observed p-values, ascending.
 *  @param out Receives @p m adjusted values (caller buffer).
 *  @return DATAMUNGE_OK (nothing to do for m = 0), DATAMUNGE_INVALID_ARGUMENT (no resamples) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_westfall_young_adjust(const double* const* resampled_p, size_t resamples,
                                                                       const double* sorted_p, size_t m, double* out);

/** @brief Romano-Wolf step-down resampling adjustment.
 *  @return As datamunge_stats_westfall_young_adjust(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_romano_wolf_adjust(const double* const* resampled_p, size_t resamples,
                                                                    const double* sorted_p, size_t m, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_P_ADJUST_H */
