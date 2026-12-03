/** @file delong.h
 *  @brief DeLong covariance of correlated ROC AUCs and the paired DeLong AUC test.
 *
 *  C++: datamunge/stats/delong.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_DELONG_H
#define DATAMUNGE_STATS_DELONG_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief AUCs of several score vectors on the same labels and their DeLong covariance.
 *  @param truth Labels 0 (control) or 1 (case); at least two of each.  @param n Label count.
 *  @param scores @p curves pointers to finite score vectors.  @param lengths Length of each score vector
 *         (must equal @p n).  @param curves Number of score vectors (at least one).
 *  @param areas Receives @p curves AUCs, allocated with datamunge_alloc (release with datamunge_free).
 *  @param covariance Receives the curves x curves covariance, row-major, allocated with datamunge_alloc.
 *         Both are left NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("DeLong AUC: need at least one score vector",
 *          "DeLong AUC: labels must be 0 or 1", "DeLong AUC: need at least two cases and two controls",
 *          "DeLong AUC: score length must equal the number of labels", the shared finite-sample check),
 *          DATAMUNGE_LENGTH_ERROR ("DeLong AUC: too many curves for a covariance matrix") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_delong_auc_covariance(const int* truth, size_t n,
                                                                       const double* const* scores,
                                                                       const size_t* lengths, size_t curves,
                                                                       double** areas, double** covariance);

/** @brief Paired DeLong test of AUC(first) - AUC(second) with a normal confidence interval.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (confidence, label and score errors as above) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_delong_auc_test(const int* truth, size_t n, const double* first,
                                                                 size_t n_first, const double* second,
                                                                 size_t n_second, double conf_level,
                                                                 datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DELONG_H */
