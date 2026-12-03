/** @file pollard_p_minus_one.h
 *  @brief Pollard p-1 factorization with a fixed base 2, factorial schedule and stage records.
 *
 *  C++: datamunge/algorithms/pollard_p_minus_one.hpp wraps this API
 *  (datamunge::algorithms::pollard_p_minus_1, pollard_p_minus_one_run, pollard_p_minus_one_trace).
 *
 *  Reference: Pollard (1974), Theorems on factorization and primality testing, doi:10.1017/S0305004100049252.
 */
#ifndef DATAMUNGE_ALGORITHMS_POLLARD_P_MINUS_ONE_H
#define DATAMUNGE_ALGORITHMS_POLLARD_P_MINUS_ONE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Stopping reason (C++ PMinusOneStop, same order). */
typedef enum datamunge_algorithms_PMinusOneStop {
  DATAMUNGE_ALGORITHMS_PMINUSONE_BOUND_EXHAUSTED = 0, /**< Every j through B completed. */
  DATAMUNGE_ALGORITHMS_PMINUSONE_EVEN_FACTOR = 1,     /**< Even n > 2 returns 2. */
  DATAMUNGE_ALGORITHMS_PMINUSONE_PROPER_FACTOR = 2,   /**< gcd strictly between 1 and n. */
  DATAMUNGE_ALGORITHMS_PMINUSONE_COLLAPSED = 3,       /**< gcd equals n. */
  DATAMUNGE_ALGORITHMS_PMINUSONE_SMALL_PRIME = 4      /**< n = 2. */
} datamunge_algorithms_PMinusOneStop;

/** @brief Work policies (C++ PMinusOneOptions; the C++ defaults are 1000000 each). */
typedef struct datamunge_algorithms_PMinusOneOptions {
  size_t max_stages;        /**< Powering/gcd stage cap; zero disables. */
  size_t max_trace_records; /**< Stage-record cap; zero disables. */
} datamunge_algorithms_PMinusOneOptions;

/** @brief One powering/gcd stage. */
typedef struct datamunge_algorithms_PMinusOneStage {
  uint64_t j;      /**< Factorial multiplier. */
  uint64_t before; /**< Residue before powering. */
  uint64_t after;  /**< before^j mod n. */
  uint64_t gcd;    /**< gcd(after-1, n) (n when after is 0). */
} datamunge_algorithms_PMinusOneStage;

/** @brief Ordinary result. */
typedef struct datamunge_algorithms_PMinusOneRun {
  uint64_t divisor;                       /**< Proper factor, or zero. */
  datamunge_algorithms_PMinusOneStop stop; /**< Stopping reason. */
  size_t stages;                          /**< Stages performed. */
} datamunge_algorithms_PMinusOneRun;

/** @brief Result with records. Release with datamunge_algorithms_PMinusOneTrace_free(). */
typedef struct datamunge_algorithms_PMinusOneTrace {
  datamunge_algorithms_PMinusOneRun run;      /**< Ordinary result. */
  datamunge_algorithms_PMinusOneStage* stages; /**< Stage records. */
  size_t stage_count;                         /**< Number of records. */
} datamunge_algorithms_PMinusOneTrace;

/** @brief Default options (1000000 stages, 1000000 records). */
DATAMUNGE_C_API datamunge_algorithms_PMinusOneOptions datamunge_algorithms_p_minus_one_default_options(void);

/** @brief Divisor found with default options (zero when none).
 *  @return DATAMUNGE_INVALID_ARGUMENT if n < 2, DATAMUNGE_LENGTH_ERROR when the stage policy is exhausted. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_p_minus_1(uint64_t n, uint64_t bound, uint64_t* out);

/** @brief One fixed-base attempt with explicit options.
 *  @return DATAMUNGE_INVALID_ARGUMENT if n < 2, DATAMUNGE_LENGTH_ERROR when a policy is exhausted. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_p_minus_one_run(
    uint64_t n, uint64_t bound, datamunge_algorithms_PMinusOneOptions options, datamunge_algorithms_PMinusOneRun* out);

/** @brief One attempt with stage records.
 *  @return As datamunge_algorithms_pollard_p_minus_one_run(), plus DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_p_minus_one_trace(
    uint64_t n, uint64_t bound, datamunge_algorithms_PMinusOneOptions options,
    datamunge_algorithms_PMinusOneTrace* out);

/** @brief Releases the stage records of @p trace (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_PMinusOneTrace_free(datamunge_algorithms_PMinusOneTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_POLLARD_P_MINUS_ONE_H */
