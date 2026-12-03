/** @file sundaram_sieve.h
 *  @brief Sieve of Sundaram: strike every odd index i + j + 2ij (1 <= i <= j); the survivors i give
 *         the odd primes 2i + 1. Inclusive limit, overflow-safe strides, work counters and an
 *         optional strike record.
 *
 *  C++: datamunge/algorithms/sundaram_sieve.hpp wraps this API (datamunge::algorithms::sundaram_run,
 *  sundaram_trace, sundaram_primes).
 *
 *  Reference: V. Ramaswami Aiyar (1934), Sundaram's Sieve for Prime Numbers, The Mathematics Student 2.
 */
#ifndef DATAMUNGE_ALGORITHMS_SUNDARAM_SIEVE_H
#define DATAMUNGE_ALGORITHMS_SUNDARAM_SIEVE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Geometry, work and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_SundaramOptions {
  size_t max_odd_cells; /**< k + 1 markers, k = (limit - 1) / 2 (default 10000000). */
  size_t max_strikes;   /**< Pair strikes, including repeats (default 100000000). */
  size_t max_records;   /**< Captured strikes (default 1000000). */
} datamunge_algorithms_SundaramOptions;

/** @brief One strike. */
typedef struct datamunge_algorithms_SundaramStep {
  uint64_t i;        /**< First factor index (>= 1). */
  uint64_t j;        /**< Second factor index (>= i). */
  uint64_t index;    /**< Struck index i + j + 2ij. */
  bool newly_marked; /**< First strike at this index. */
} datamunge_algorithms_SundaramStep;

/** @brief Primes, markers, counters and history. Release with datamunge_algorithms_SundaramRun_free(). */
typedef struct datamunge_algorithms_SundaramRun {
  uint64_t* primes;    /**< Primes up to the limit, 2 first. */
  size_t prime_count;  /**< Number of primes. */
  bool* marked;        /**< k + 1 final markers (slot 0 unused); NULL for limit < 3. */
  size_t marked_count; /**< Number of markers. */
  size_t strikes;      /**< Pair strikes. */
  size_t first_marks;  /**< Fresh marks. */
  size_t output_tests; /**< Marker reads while emitting. */
  datamunge_algorithms_SundaramStep* steps; /**< Strikes in increasing i then j (trace only). */
  size_t step_count;   /**< Number of steps. */
} datamunge_algorithms_SundaramRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_SundaramOptions datamunge_algorithms_SundaramOptions_default(void);

/** @brief Primes up to and including @p limit.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Sundaram marker geometry", "Sundaram strikes");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sundaram_run(uint64_t limit,
                                                                   const datamunge_algorithms_SundaramOptions* options,
                                                                   datamunge_algorithms_SundaramRun* out);

/** @brief As datamunge_algorithms_sundaram_run(), also recording every strike
 *         (additional DATAMUNGE_LENGTH_ERROR "Sundaram history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sundaram_trace(uint64_t limit,
                                                                     const datamunge_algorithms_SundaramOptions* options,
                                                                     datamunge_algorithms_SundaramRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_SundaramRun_free(datamunge_algorithms_SundaramRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SUNDARAM_SIEVE_H */
