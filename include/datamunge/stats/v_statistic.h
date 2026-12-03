/** @file v_statistic.h
 *  @brief V-statistics: the average of a symmetric kernel over all ordered with-replacement
 *         m-tuples of a sample (exact enumeration) or over random tuples (Monte Carlo).
 *
 *  With max_terms 0 every n^m tuple is enumerated in odometer order when n^m <= 5e6,
 *  otherwise 200000 tuples are drawn; a positive max_terms always draws exactly that many.
 *  Tuple indices come from the library uniform_u64 over an MT19937-64 engine.
 *
 *  C++: datamunge/stats/v_statistic.hpp wraps this API.
 *
 *  Reference: R. von Mises (1947), On the asymptotic distribution of differentiable
 *  statistical functions, Annals of Mathematical Statistics 18(3), 309-348; R. J. Serfling
 *  (1980), Approximation Theorems of Mathematical Statistics, Wiley, Section 5.1.2.
 */
#ifndef DATAMUNGE_STATS_V_STATISTIC_H
#define DATAMUNGE_STATS_V_STATISTIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/resample_types.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Evaluation policy (C++ defaults: 0, 42). */
typedef struct datamunge_stats_VStatisticOptions {
  size_t max_terms; /**< 0: exact when n^m <= 5e6, else 200000 draws; positive: that many draws (<= 5e6). */
  uint64_t seed;    /**< MT19937-64 seed. */
} datamunge_stats_VStatisticOptions;

/** @brief A validated V-statistic of fixed degree. */
typedef struct datamunge_stats_VStatistic {
  size_t degree;                             /**< Kernel arity (1 to 64). */
  datamunge_stats_VStatisticOptions options; /**< Evaluation policy. */
} datamunge_stats_VStatistic;

/** @brief Evaluation summary. */
typedef struct datamunge_stats_VStatisticResult {
  double estimate;  /**< Average kernel value. */
  size_t degree;    /**< Kernel arity. */
  size_t num_terms; /**< Kernel evaluations. */
  bool exact;       /**< Whether every tuple was enumerated. */
} datamunge_stats_VStatisticResult;

/** @brief Library-owned evaluation with its first records. Release with
 *         datamunge_stats_VStatisticTrace_free(). Record k has indices and arguments at
 *         [k * degree, (k + 1) * degree) of the pools. */
typedef struct datamunge_stats_VStatisticTrace {
  datamunge_stats_VStatisticResult result; /**< Complete evaluation summary. */
  size_t* indices;                         /**< Sample indices per record. */
  double* arguments;                       /**< Kernel arguments per record. */
  double* values;                          /**< Kernel value per record. */
  size_t term_count;                       /**< Number of records. */
} datamunge_stats_VStatisticTrace;

/** @brief Releases a trace and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_stats_VStatisticTrace_free(datamunge_stats_VStatisticTrace* t);

/** @brief Validates and stores a configuration.
 *  @param v Receives the configuration.
 *  @param degree Kernel arity, 1 to 64.
 *  @param options Policy.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("VStatistic degree");
 *          DATAMUNGE_LENGTH_ERROR ("VStatistic draw cap"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_VStatistic_init(datamunge_stats_VStatistic* v, size_t degree,
                                                                 datamunge_stats_VStatisticOptions options);

/** @brief Evaluates the V-statistic.
 *  @param v Configuration.
 *  @param sample Finite values.
 *  @param n Sample size (1 to 1e6).
 *  @param kernel Symmetric kernel.
 *  @param userdata Passed to @p kernel.
 *  @param out Receives the summary.
 *  @return As datamunge_stats_VStatistic_trace(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_VStatistic_run(const datamunge_stats_VStatistic* v,
                                                                const double* sample, size_t n,
                                                                datamunge_stats_SymmetricKernel kernel, void* userdata,
                                                                datamunge_stats_VStatisticResult* out);

/** @brief Evaluates the V-statistic, recording the first @p max_records tuples.
 *  @param v Configuration.
 *  @param sample Finite values.
 *  @param n Sample size.
 *  @param kernel Symmetric kernel.
 *  @param userdata Passed to @p kernel.
 *  @param max_records Records to keep (at most 1e6 / (2 degree)).
 *  @param out Receives the trace.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("VStatistic empty sample/kernel",
 *          "VStatistic sample", "VStatistic nonfinite kernel"); DATAMUNGE_LENGTH_ERROR
 *          ("VStatistic storage cap", "VStatistic work cap"); DATAMUNGE_OVERFLOW ("VStatistic
 *          sum"); a kernel's own failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_VStatistic_trace(const datamunge_stats_VStatistic* v,
                                                                  const double* sample, size_t n,
                                                                  datamunge_stats_SymmetricKernel kernel,
                                                                  void* userdata, size_t max_records,
                                                                  datamunge_stats_VStatisticTrace* out);

/** @brief The degree-2 kernel (x - y)^2 / 2, whose V-statistic is the population variance
 *         (SymmetricKernel signature; @p userdata is unused).
 *  @param args Two finite values.
 *  @param m Arity (must be 2).
 *  @param out Receives the kernel value.
 *  @param userdata Unused.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("variance kernel pair");
 *          DATAMUNGE_OVERFLOW ("variance kernel"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_empirical_variance_kernel(const double* args, size_t m, double* out,
                                                                           void* userdata);

/** @brief Example N(0, 4) sample (library Box-Muller normals over MT19937-64).
 *  @param n Size (at most 1e6).
 *  @param seed MT19937-64 seed.
 *  @param out Receives @p n values.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("normal sample cap"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_v_statistic_example_sample(size_t n, uint64_t seed, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_V_STATISTIC_H */
