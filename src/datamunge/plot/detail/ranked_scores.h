/** @file ranked_scores.h
 *  @brief Shared ordering of indexed plot scores, with stable ties and NaNs last.
 */
#ifndef DATAMUNGE_PLOT_RANKED_SCORES_H
#define DATAMUNGE_PLOT_RANKED_SCORES_H

#include <stdbool.h>
#include <stddef.h>
#include <math.h>

/** @brief A sortable score carrying its index for stable tie-breaking. */
typedef struct RankedScore {
  double value; /**< Score, possibly NaN. */
  size_t index; /**< Original index, used to resolve ties. */
} RankedScore;

/** @brief Compares two scores in the requested direction, with NaNs after numbers. */
static inline bool datamunge_rank_before(RankedScore a, RankedScore b, bool descending) {
  if (a.value > b.value) return descending;
  if (a.value < b.value) return !descending;
  const bool a_nan = isnan(a.value), b_nan = isnan(b.value);
  if (a_nan != b_nan) return !a_nan;
  return a.index < b.index;
}

/** @brief Orders high-to-low scores, keeping input order for ties. */
static inline int datamunge_rank_highest_first(const void* a, const void* b) {
  const RankedScore x = *(const RankedScore*)a, y = *(const RankedScore*)b;
  return datamunge_rank_before(x, y, true) ? -1 : datamunge_rank_before(y, x, true);
}

/** @brief Orders low-to-high scores, keeping input order for ties. */
static inline int datamunge_rank_lowest_first(const void* a, const void* b) {
  const RankedScore x = *(const RankedScore*)a, y = *(const RankedScore*)b;
  return datamunge_rank_before(x, y, false) ? -1 : datamunge_rank_before(y, x, false);
}

#endif
