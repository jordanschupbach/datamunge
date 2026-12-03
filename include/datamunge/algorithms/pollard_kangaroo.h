/** @file pollard_kangaroo.h
 *  @brief Pollard's kangaroo (lambda) discrete logarithm in an interval, with seeded jump tables
 *         and optional jump/collision records.
 *
 *  Solves g^x = h (mod P) for x in [a, b]. Distances are exact 128-bit values, exposed as
 *  high/low word pairs.
 *
 *  C++: datamunge/algorithms/pollard_kangaroo.hpp wraps this API
 *  (datamunge::algorithms::pollard_kangaroo, pollard_kangaroo_run, pollard_kangaroo_trace).
 *
 *  Reference: Pollard (1978), Monte Carlo methods for index computation (mod p), doi:10.1090/S0025-5718-1978-0491431-9.
 */
#ifndef DATAMUNGE_ALGORITHMS_POLLARD_KANGAROO_H
#define DATAMUNGE_ALGORITHMS_POLLARD_KANGAROO_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Default table seed of the C++ API. */
#define DATAMUNGE_ALGORITHMS_KANGAROO_DEFAULT_SEED 0x2545F4914F6CDD1DULL

/** @brief Exact unsigned 128-bit value as high/low words (C++ unsigned __int128). */
typedef struct datamunge_algorithms_KangarooU128 {
  uint64_t high; /**< Most significant 64 bits. */
  uint64_t low;  /**< Least significant 64 bits. */
} datamunge_algorithms_KangarooU128;

/** @brief Verified outcome (C++ KangarooResult). */
typedef struct datamunge_algorithms_KangarooResult {
  uint64_t x;     /**< Exponent in [a, b] when found, else zero. */
  bool found;     /**< Whether a verified exponent was found. */
  uint64_t jumps; /**< Tame plus wild jumps over all attempts. */
} datamunge_algorithms_KangarooResult;

/** @brief Work policies (C++ KangarooOptions; defaults 1000000, 1000000, 8). */
typedef struct datamunge_algorithms_KangarooOptions {
  size_t max_jumps;         /**< Total jump cap; zero disables. */
  size_t max_trace_records; /**< Table/jump/collision record cap; zero disables. */
  size_t max_attempts;      /**< Seeded attempts. */
} datamunge_algorithms_KangarooOptions;

/** @brief Outcome and work counters (C++ KangarooRun). */
typedef struct datamunge_algorithms_KangarooRun {
  datamunge_algorithms_KangarooResult result; /**< Verified outcome. */
  size_t attempts;         /**< Attempts started. */
  size_t power_calls;      /**< Modular exponentiations. */
  size_t tame_assignments; /**< Trail assignments including the initial one. */
  size_t trail_overwrites; /**< Assignments replacing a visited point. */
  size_t wild_lookups;     /**< Trail lookups before wild jumps. */
} datamunge_algorithms_KangarooRun;

/** @brief One jump-table entry. */
typedef struct datamunge_algorithms_KangarooJumpSize {
  size_t attempt; /**< Attempt index. */
  unsigned index; /**< Slot 0..31. */
  uint64_t step;  /**< Exponent jump. */
  uint64_t power; /**< g^step mod P. */
} datamunge_algorithms_KangarooJumpSize;

/** @brief One tame or wild jump. */
typedef struct datamunge_algorithms_KangarooJump {
  size_t attempt;  /**< Attempt index. */
  bool wild;       /**< Wild (target-starting) walk. */
  uint64_t before; /**< Element before the jump. */
  uint64_t after;  /**< Element after the jump. */
  unsigned slot;   /**< before mod 32. */
  uint64_t step;   /**< Exponent jump. */
  datamunge_algorithms_KangarooU128 distance_after;       /**< Cumulative walk distance. */
  datamunge_algorithms_KangarooU128 trail_exponent_after; /**< b + distance for tame jumps, zero for wild. */
} datamunge_algorithms_KangarooJump;

/** @brief One matched trail lookup. */
typedef struct datamunge_algorithms_KangarooCollision {
  size_t attempt;                                  /**< Attempt index. */
  uint64_t point;                                  /**< Matching element. */
  datamunge_algorithms_KangarooU128 tame_exponent; /**< Stored trail exponent. */
  datamunge_algorithms_KangarooU128 wild_distance; /**< Current wild distance. */
  bool in_interval;                                /**< Difference lies in [a, b]. */
  uint64_t candidate;                              /**< Difference when in the interval. */
  bool verified;                                   /**< g^candidate equals h. */
} datamunge_algorithms_KangarooCollision;

/** @brief Run with records. Release with datamunge_algorithms_KangarooTrace_free(). */
typedef struct datamunge_algorithms_KangarooTrace {
  datamunge_algorithms_KangarooRun run;               /**< Outcome and work. */
  datamunge_algorithms_KangarooJumpSize* table;       /**< Jump tables, 32 per attempt. */
  size_t table_count;                                 /**< Number of table records. */
  datamunge_algorithms_KangarooJump* jumps;           /**< Jumps in order. */
  size_t jump_count;                                  /**< Number of jumps. */
  datamunge_algorithms_KangarooCollision* collisions; /**< Matched lookups. */
  size_t collision_count;                             /**< Number of collisions. */
} datamunge_algorithms_KangarooTrace;

/** @brief Default options (1000000 jumps, 1000000 records, 8 attempts). */
DATAMUNGE_C_API datamunge_algorithms_KangarooOptions datamunge_algorithms_kangaroo_default_options(void);

/** @brief Kangaroo search with default options.
 *  @return DATAMUNGE_INVALID_ARGUMENT for P < 2 or non-unit g/h, DATAMUNGE_LENGTH_ERROR when a policy or
 *          trail capacity is exceeded, DATAMUNGE_OVERFLOW when a counter overflows, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_kangaroo(uint64_t g, uint64_t h, uint64_t P, uint64_t a,
                                                                       uint64_t b, uint64_t seed,
                                                                       datamunge_algorithms_KangarooResult* out);

/** @brief Kangaroo search with options and work counters (errors as datamunge_algorithms_pollard_kangaroo()). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_kangaroo_run(
    uint64_t g, uint64_t h, uint64_t P, uint64_t a, uint64_t b, uint64_t seed,
    datamunge_algorithms_KangarooOptions options, datamunge_algorithms_KangarooRun* out);

/** @brief Kangaroo search with records; also DATAMUNGE_LENGTH_ERROR "kangaroo history policy". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_kangaroo_trace(
    uint64_t g, uint64_t h, uint64_t P, uint64_t a, uint64_t b, uint64_t seed,
    datamunge_algorithms_KangarooOptions options, datamunge_algorithms_KangarooTrace* out);

/** @brief Releases the record arrays of @p trace (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_KangarooTrace_free(datamunge_algorithms_KangarooTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_POLLARD_KANGAROO_H */
