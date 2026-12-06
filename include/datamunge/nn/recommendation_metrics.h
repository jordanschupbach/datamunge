/** @file recommendation_metrics.h
 *  @brief Filtered, graded top-k ranking metrics. C++: recommendation_metrics.hpp. */
#ifndef DATAMUNGE_NN_RECOMMENDATION_METRICS_H
#define DATAMUNGE_NN_RECOMMENDATION_METRICS_H

#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Validate the cutoffs and report the required ranked ID width.
 *  @param cutoffs Array of positive top-k cutoffs.
 *  @param count Number of cutoffs, at least one.
 *  @param out Receives the maximum cutoff.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const int cutoffs[] = {5, 10, 2};
 *  int64_t max_k;
 *  datamunge_nn_recommendation_max_cutoff(cutoffs, 3, &max_k);
 *  @endcode
 *  @see datamunge_nn_recommendation_metrics() */
DATAMUNGE_C_API datamunge_status datamunge_nn_recommendation_max_cutoff(
    const int* cutoffs, size_t count, int64_t* out);

/** @brief Rank unseen items and compute hit rate, graded NDCG, and reciprocal rank.
 *  Ties use ascending item index. A nonzero seen value removes the item from
 *  both the scored and ideal ranking. Users without unseen positive items
 *  retain their ranked IDs and contribute no metrics to the macro averages.
 *  All arrays are packed, row-major, naturally aligned, and disjoint.
 *  @param scores Finite score matrix [users, items].
 *  @param grades Integer grades in [0,30], stored as doubles [users, items].
 *  @param seen Finite mask values [users, items].
 *  @param users Positive number of users.
 *  @param items Positive number of items.
 *  @param cutoffs Positive top-k cutoffs in the requested output order.
 *  @param cutoff_count Number of cutoffs, at least one.
 *  @param ranked Writable Int64 matrix [users, max cutoff], padded with -1.
 *  @param per_user Writable Float64 [users, cutoff_count, 3]. Excluded users receive NaNs.
 *  @param averages Writable Float64 [cutoff_count, 3]. The last axis follows the metric order above.
 *  @param eligible_users Receives the number of users with unseen positive items.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *          Array outputs may be partially written on error.
 *  @par Example
 *  @code{.c}
 *  const double scores[] = {2, 1}, relevance[] = {0, 1}, seen[] = {1, 0};
 *  const int cutoffs[] = {1};
 *  int64_t ranked[1], eligible;
 *  double per_user[3], averages[3];
 *  datamunge_nn_recommendation_metrics(scores, relevance, seen, 1, 2, cutoffs, 1,
 *                                     ranked, per_user, averages, &eligible);
 *  @endcode
 *  @par Reference
 *  Järvelin and Kekäläinen (2002), Cumulated Gain-Based Evaluation of IR Techniques,
 *  https://doi.org/10.1145/582415.582418 . */
DATAMUNGE_C_API datamunge_status datamunge_nn_recommendation_metrics(
    const double* scores, const double* grades, const double* seen, int64_t users, int64_t items,
    const int* cutoffs, size_t cutoff_count, int64_t* ranked, double* per_user, double* averages,
    int64_t* eligible_users);

DATAMUNGE_C_END
#endif
