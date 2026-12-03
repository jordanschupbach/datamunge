/** @file nesting.h
 *  @brief One-dimensional first-fit-decreasing bin packing ("nesting") with exact dyadic
 *         capacity arithmetic, an exact volume lower bound, trial/placement traces and a
 *         feasibility checker.
 *
 *  Items are processed in decreasing size (a stable sort, so equal sizes keep id order); each
 *  goes to the first open bin whose exact load stays within capacity, else to a new bin.
 *
 *  C++: datamunge/algorithms/nesting.hpp wraps this API (nest_first_fit_decreasing,
 *  nesting_lower_bound, nesting_analyze, nesting_trace, nesting_feasible, nesting_demo_sizes).
 *
 *  Reference: Johnson (1973), Near-optimal bin packing algorithms, PhD thesis, MIT.
 */
#ifndef DATAMUNGE_ALGORITHMS_NESTING_H
#define DATAMUNGE_ALGORITHMS_NESTING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Packing, processing order and work. Release with datamunge_algorithms_NestingAnalysis_free(). */
typedef struct datamunge_algorithms_NestingAnalysis {
  size_t item_count;      /**< n. */
  int bins;               /**< Opened bins. */
  double* loads;          /**< Correctly rounded exact load per bin. */
  int* order;             /**< Decreasing-size item order (n). */
  int* placement_bin;     /**< Bin of order[k] (n). */
  int volume_lower_bound; /**< ceil(total size / capacity), exact. */
  size_t bin_trials;      /**< Existing-bin admission comparisons. */
} datamunge_algorithms_NestingAnalysis;

/** @brief One existing-bin test. */
typedef struct datamunge_algorithms_NestingTrial {
  int item;           /**< Item being placed. */
  int bin;            /**< Tested bin. */
  double load_before; /**< Rounded load before the trial. */
  int comparison;     /**< Exact comparison of the candidate load with capacity (-1, 0, 1). */
  bool fits;          /**< comparison <= 0. */
} datamunge_algorithms_NestingTrial;

/** @brief One admitted placement. */
typedef struct datamunge_algorithms_NestingPlacement {
  int item;           /**< Item id. */
  int bin;            /**< Chosen bin. */
  bool opened;        /**< Whether the item opened the bin. */
  double load_after;  /**< Rounded load after admission. */
  size_t first_trial; /**< First trial index of this item. */
  size_t trial_count; /**< Trials of this item. */
} datamunge_algorithms_NestingPlacement;

/** @brief Complete history. Release with datamunge_algorithms_NestingTrace_free(). */
typedef struct datamunge_algorithms_NestingTrace {
  datamunge_algorithms_NestingAnalysis analysis;     /**< Result. */
  datamunge_algorithms_NestingTrial* trials;         /**< Trials in order (analysis.bin_trials). */
  datamunge_algorithms_NestingPlacement* placements; /**< One per item, processing order. */
  size_t captured_entries;                           /**< 1 + 4n + trials + opened bins. */
} datamunge_algorithms_NestingTrace;

/** @brief One bin of a candidate assignment. */
typedef struct datamunge_algorithms_NestingBin {
  const int* items; /**< Item ids. */
  size_t count;     /**< Number of ids. */
} datamunge_algorithms_NestingBin;

/** @brief First-fit decreasing packing.
 *  @param sizes Finite sizes in [0, capacity].  @param n Count.  @param capacity Finite positive capacity.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nesting: finite positive capacity required", "nesting:
 *          items must lie in[0,capacity]"); DATAMUNGE_LENGTH_ERROR ("nesting: item IDs exceed int", "nesting:
 *          work count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nesting_analyze(const double* sizes, size_t n, double capacity,
                                                                      datamunge_algorithms_NestingAnalysis* out);

/** @brief Releases an analysis and zeroes it (NULL is ignored).  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_NestingAnalysis_free(datamunge_algorithms_NestingAnalysis* analysis);

/** @brief Packing with its history.
 *  @param sizes Sizes.  @param n Count.  @param capacity Capacity.  @param max_entries Cap; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_nesting_analyze(), plus DATAMUNGE_LENGTH_ERROR ("nesting: capture geometry
 *          overflow", "nesting: capture quota exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nesting_trace(const double* sizes, size_t n, double capacity,
                                                                    size_t max_entries,
                                                                    datamunge_algorithms_NestingTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NestingTrace_free(datamunge_algorithms_NestingTrace* trace);

/** @brief Exact ceil(sum sizes / capacity).
 *  @param sizes Sizes.  @param n Count.  @param capacity Capacity.  @param out Receives the bound.
 *  @return As validation in datamunge_algorithms_nesting_analyze(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nesting_lower_bound(const double* sizes, size_t n,
                                                                          double capacity, int* out);

/** @brief Whether @p bins uses every item exactly once and respects capacity exactly.
 *  @param sizes Sizes.  @param n Count.  @param capacity Capacity.
 *  @param bins Candidate bins.  @param bin_count Number of bins.  @param out Receives the verdict.
 *  @return As validation in datamunge_algorithms_nesting_analyze(), plus DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nesting_feasible(const double* sizes, size_t n, double capacity,
                                                                       const datamunge_algorithms_NestingBin* bins,
                                                                       size_t bin_count, bool* out);

/** @brief The 30 demonstration sizes in [0.15, 0.85) from a 32-bit LCG.
 *  @param sizes Buffer of 30 values. */
DATAMUNGE_C_API void datamunge_algorithms_nesting_demo_sizes(double sizes[30]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NESTING_H */
