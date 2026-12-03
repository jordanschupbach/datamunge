/** @file jackknife.h
 *  @brief Delete-1 and delete-d jackknife estimates of bias and standard error, with
 *         optional caps and replicate traces.
 *
 *  Delete-1: leave-one-out values theta_(i); bias (n-1)(mean - theta), pseudo-values
 *  theta + (n-1)(theta - theta_(i)) and SE sqrt((n-1)/n sum (theta_(i) - mean)^2), all
 *  summarised in long double with centred (Welford/hypot) updates. Delete-d: every C(n, d)
 *  deletion set when that count is at most max_subsets (lexicographic order), otherwise
 *  max_subsets random sets (partial Fisher-Yates with the library uniform_u64 over an
 *  MT19937-64 engine); SE sqrt((n-d)/d * population variance of the replicates).
 *
 *  C++: datamunge/stats/jackknife.hpp wraps this API.
 *
 *  Reference: B. Efron and C. Stein (1981), The jackknife estimate of variance, Annals of
 *  Statistics 9(3), 586-596; J. Shao and C. F. J. Wu (1989), A general theory for jackknife
 *  variance estimation, Annals of Statistics 17(3), 1176-1197.
 */
#ifndef DATAMUNGE_STATS_JACKKNIFE_H
#define DATAMUNGE_STATS_JACKKNIFE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/resample_types.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Library-owned delete-1 result. Release with datamunge_stats_JackknifeResult_free(). */
typedef struct datamunge_stats_JackknifeResult {
  double estimate;       /**< Full-sample statistic. */
  double bias;           /**< (n-1)(mean(leave_one_out) - estimate). */
  double bias_corrected; /**< estimate - bias. */
  double standard_error; /**< Jackknife standard error. */
  double* leave_one_out; /**< n leave-one-out values in index order. */
  double* pseudo_values; /**< n pseudo-values. */
  size_t n;              /**< Sample size. */
} datamunge_stats_JackknifeResult;

/** @brief Releases a result and zeroes it (NULL is accepted).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_stats_JackknifeResult_free(datamunge_stats_JackknifeResult* r);

/** @brief Caps (zero disables each; the C++ defaults are 1e6 and 1e6). */
typedef struct datamunge_stats_JackknifeLimits {
  size_t max_elements;        /**< Cap on the sample size. */
  size_t max_retained_values; /**< Cap on retained output scalars. */
} datamunge_stats_JackknifeLimits;

/** @brief Delete-d settings (C++ defaults: 1, 2000, 42). */
typedef struct datamunge_stats_DeleteDJackknifeOptions {
  size_t d;           /**< Deleted count, 1 <= d < n. */
  size_t max_subsets; /**< Exact-enumeration ceiling, else the number of random sets (positive). */
  uint64_t seed;      /**< MT19937-64 seed (unused when exact). */
} datamunge_stats_DeleteDJackknifeOptions;

/** @brief Delete-d summary. */
typedef struct datamunge_stats_DeleteDJackknifeResult {
  double estimate;       /**< Full-sample statistic. */
  double standard_error; /**< Delete-d standard error. */
  size_t d;              /**< Deleted count. */
  size_t num_subsets;    /**< Evaluated deletion sets. */
  bool complete;         /**< Whether every deletion set was enumerated. */
} datamunge_stats_DeleteDJackknifeResult;

/** @brief Library-owned delete-d trace. Release with datamunge_stats_DeleteDJackknifeTrace_free(). */
typedef struct datamunge_stats_DeleteDJackknifeTrace {
  datamunge_stats_DeleteDJackknifeResult result; /**< Summary. */
  size_t* deletion_sets;                         /**< replicate_count x d sorted deleted indices. */
  double* replicates;                            /**< Statistic of each deletion set. */
  size_t replicate_count;                        /**< Number of replicates. */
  double mean_replicate;                         /**< Mean replicate. */
  long double replicate_population_variance;     /**< Spread divided by the replicate count. */
  size_t evaluations;                            /**< Statistic calls including the full sample. */
} datamunge_stats_DeleteDJackknifeTrace;

/** @brief Releases a trace and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_stats_DeleteDJackknifeTrace_free(datamunge_stats_DeleteDJackknifeTrace* t);

/** @brief Delete-1 jackknife without caps.
 *  @param sample At least 2 finite values.
 *  @param n Sample size.
 *  @param statistic Statistic callback.
 *  @param userdata Passed to @p statistic.
 *  @param out Receives the result.
 *  @return As datamunge_stats_jackknife_checked(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_jackknife(const double* sample, size_t n,
                                                           datamunge_stats_SampleStatistic statistic, void* userdata,
                                                           datamunge_stats_JackknifeResult* out);

/** @brief Delete-1 jackknife with caps.
 *  @param sample At least 2 finite values.
 *  @param n Sample size.
 *  @param statistic Statistic callback.
 *  @param userdata Passed to @p statistic.
 *  @param limits Caps.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("jackknife sample/callback", "jackknife
 *          finite observations required"); DATAMUNGE_DOMAIN_ERROR ("jackknife finite statistic
 *          required"); DATAMUNGE_LENGTH_ERROR (caps); DATAMUNGE_OVERFLOW (summary range); a
 *          callback's own failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_jackknife_checked(const double* sample, size_t n,
                                                                   datamunge_stats_SampleStatistic statistic,
                                                                   void* userdata,
                                                                   datamunge_stats_JackknifeLimits limits,
                                                                   datamunge_stats_JackknifeResult* out);

/** @brief Delete-d jackknife.
 *  @param sample At least 2 finite values.
 *  @param n Sample size.
 *  @param statistic Statistic callback.
 *  @param userdata Passed to @p statistic.
 *  @param options Settings.
 *  @param out Receives the summary.
 *  @return As datamunge_stats_jackknife_checked(), plus DATAMUNGE_INVALID_ARGUMENT ("jackknife
 *          delete-d controls"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_jackknife_delete_d(const double* sample, size_t n,
                                                                    datamunge_stats_SampleStatistic statistic,
                                                                    void* userdata,
                                                                    datamunge_stats_DeleteDJackknifeOptions options,
                                                                    datamunge_stats_DeleteDJackknifeResult* out);

/** @brief Delete-d jackknife with every deletion set and replicate retained.
 *  @param sample At least 2 finite values.
 *  @param n Sample size.
 *  @param statistic Statistic callback.
 *  @param userdata Passed to @p statistic.
 *  @param options Settings.
 *  @param limits Caps.
 *  @param out Receives the trace.
 *  @return As datamunge_stats_jackknife_delete_d(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_jackknife_delete_d_trace(
    const double* sample, size_t n, datamunge_stats_SampleStatistic statistic, void* userdata,
    datamunge_stats_DeleteDJackknifeOptions options, datamunge_stats_JackknifeLimits limits,
    datamunge_stats_DeleteDJackknifeTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_JACKKNIFE_H */
