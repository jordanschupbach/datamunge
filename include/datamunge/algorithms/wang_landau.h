/** @file wang_landau.h
 *  @brief Bounded Wang-Landau density-of-states sampling for the N-spin toy model (energy =
 *         number of up spins) with proposal and flatness-check records.
 *
 *  The proposal stream is the original xorshift64 generator (seed 0 is replaced by
 *  0x100000001B3): spin = next() % N, uniform = (next() >> 11) * 2^-53 drawn only when the
 *  log ratio is negative.
 *
 *  C++: datamunge/algorithms/wang_landau.hpp wraps this API.
 *
 *  Reference: Wang and Landau, Efficient, Multiple-Range Random Walk Algorithm to Calculate the
 *  Density of States, Phys. Rev. Lett. 86 (2001), 2050.
 */
#ifndef DATAMUNGE_ALGORITHMS_WANG_LANDAU_H
#define DATAMUNGE_ALGORITHMS_WANG_LANDAU_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Sampling configuration. */
typedef struct datamunge_algorithms_WangLandauOptions {
  double flatness;          /**< Required min histogram >= flatness * mean, in (0, 1] (default 0.85). */
  double log_f_min;         /**< Stopping log modification factor in (0, 1) (default 1e-6). */
  uint64_t seed;            /**< xorshift64 seed; 0 uses the fixed fallback (default 1). */
  size_t max_moves;         /**< Proposal ceiling, at most 100000000 (default 100000000). */
  size_t check_interval;    /**< Moves between checks; 0 means (N + 1) * 1000; at most 10000000. */
  size_t max_move_records;  /**< First proposals to record, at most 100000 (default 0). */
  size_t max_check_records; /**< First checks to record; histogram scalars at most 1000000 (default 100). */
} datamunge_algorithms_WangLandauOptions;

/** @brief One spin proposal. */
typedef struct datamunge_algorithms_WangLandauMove {
  int before;       /**< Energy before the proposal. */
  int proposed;     /**< Energy after the proposed flip. */
  int after;        /**< Visited energy. */
  size_t spin;      /**< Proposed spin. */
  double log_ratio; /**< logg[old] - logg[proposed]. */
  double uniform;   /**< Acceptance fraction when random_used, else 0. */
  double log_f;     /**< Visit increment in force. */
  int random_used;  /**< Nonzero when a uniform was drawn (log_ratio < 0). */
  int accepted;     /**< Nonzero when the flip was accepted. */
} datamunge_algorithms_WangLandauMove;

/** @brief One flatness check; histogram points at N + 1 counts inside the work's storage. */
typedef struct datamunge_algorithms_WangLandauCheck {
  size_t moves;             /**< Cumulative proposals. */
  double log_f;             /**< Modification factor before possible halving. */
  const size_t* histogram;  /**< Visits since the stage began (N + 1 bins). */
  size_t minimum;           /**< Smallest count. */
  double mean;              /**< Visits divided by N + 1. */
  int flat;                 /**< Nonzero when every bin is positive and minimum >= flatness * mean. */
} datamunge_algorithms_WangLandauCheck;

/** @brief Estimate, status and records. Release with datamunge_algorithms_WangLandauWork_free(). */
typedef struct datamunge_algorithms_WangLandauWork {
  size_t bins;                                         /**< N + 1. */
  double* log_density;                                 /**< logg normalized by logg[0]. */
  size_t* histogram;                                   /**< Current/last stage histogram. */
  datamunge_algorithms_WangLandauMove* move_records;   /**< Recorded proposal prefix. */
  size_t move_record_count;                            /**< Number of move records. */
  datamunge_algorithms_WangLandauCheck* check_records; /**< Recorded check prefix. */
  size_t check_record_count;                           /**< Number of check records. */
  size_t moves;                                        /**< Proposed flips. */
  size_t accepted;                                     /**< Accepted flips. */
  size_t checks;                                       /**< Flatness checks. */
  size_t completed_stages;                             /**< Flat stages followed by halving. */
  double log_f_remaining;                              /**< Current log modification factor. */
  int complete;                                        /**< Nonzero when log_f reached log_f_min. */
  size_t* check_histograms;                            /**< Storage behind the check histograms. */
} datamunge_algorithms_WangLandauWork;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_WangLandauOptions datamunge_algorithms_WangLandauOptions_default(void) {
  datamunge_algorithms_WangLandauOptions o;
  o.flatness = .85;
  o.log_f_min = 1e-6;
  o.seed = 1;
  o.max_moves = 100000000;
  o.check_interval = 0;
  o.max_move_records = 0;
  o.max_check_records = 100;
  return o;
}

/** @brief Runs bounded Wang-Landau sampling.
 *  @param N Spin count, 1..1000.  @param options Configuration.
 *  @param out Receives the work; release with datamunge_algorithms_WangLandauWork_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Wang-Landau inputs"); DATAMUNGE_LENGTH_ERROR
 *          ("Wang-Landau budget"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wang_landau_work(int N,
                                                                       datamunge_algorithms_WangLandauOptions options,
                                                                       datamunge_algorithms_WangLandauWork* out);

/** @brief Releases the arrays (NULL is accepted) and zeroes the record.
 *  @param work The work. */
DATAMUNGE_C_API void datamunge_algorithms_WangLandauWork_free(datamunge_algorithms_WangLandauWork* work);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_WANG_LANDAU_H */
