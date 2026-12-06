/** @file freivalds.h
 *  @brief Seeded and supplied-bit projections with optional actual-work records (C++:
 * freivalds.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_FREIVALDS_H
#define DATAMUNGE_ALGORITHMS_FREIVALDS_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Absolute residual threshold for numerical acceptance. */
#define DATAMUNGE_FREIVALDS_TOLERANCE 1e-6

/** @brief Borrowed rows. Row lengths are validated before any values are read. */
typedef struct datamunge_algorithms_FreivaldsMatrix {
  const datamunge_cvec_f64* rows;  /**< Borrowed strided row views. */
  size_t                    count; /**< Row count; an empty matrix has zero columns. */
} datamunge_algorithms_FreivaldsMatrix;

/** @brief Actual work counts, excluding preparation and capture. */
typedef struct datamunge_algorithms_FreivaldsCounts {
  size_t kernel_calls;     /**< Compatible calls, including those with no rounds. */
  size_t rounds_completed; /**< Completed rounds, including a failed round. */
  size_t random_words;     /**< Generated challenge bits, one word each. */
  size_t provided_bits;    /**< Consumed supplied challenge bits. */
  size_t br_terms;         /**< B times r multiply-accumulate terms. */
  size_t abr_terms;        /**< A times Br multiply-accumulate terms. */
  size_t cr_terms;         /**< C times r multiply-accumulate terms. */
  size_t compared_rows;    /**< Residual comparisons actually performed. */
} datamunge_algorithms_FreivaldsCounts;

/** @brief Actual counts, input shape and RNG metadata for a call. */
typedef struct datamunge_algorithms_FreivaldsWork {
  datamunge_algorithms_FreivaldsCounts counts;           /**< Actual kernel work. */
  size_t                               rows;             /**< Left row count. */
  size_t                               inner;            /**< Left column count. */
  size_t                               columns;          /**< Right column count. */
  int                                  requested_rounds; /**< Signed request before clamping. */
  bool                                 seeded; /**< Whether bits were generated from a seed. */
  uint64_t seed;        /**< Initial wrapping RNG state or zero for supplied bits. */
  uint64_t final_state; /**< Last actual RNG state. */
} datamunge_algorithms_FreivaldsWork;

/** @brief Numerical verdict, first failure and actual work. */
typedef struct datamunge_algorithms_FreivaldsResult {
  bool                               compatible; /**< Whether dimensions match. */
  bool                               accepted;   /**< Whether every performed comparison passed. */
  size_t                             failed_round; /**< First failed round, or SIZE_MAX. */
  size_t                             failed_row;   /**< First failed row, or SIZE_MAX. */
  datamunge_algorithms_FreivaldsWork work;         /**< Actual work. */
} datamunge_algorithms_FreivaldsResult;

/** @brief Borrowed projection values, valid only for the observer call. */
typedef struct datamunge_algorithms_FreivaldsRound {
  size_t             iteration;    /**< Zero-based round. */
  uint64_t           state_before; /**< RNG state before the round. */
  uint64_t           state_after;  /**< RNG state after challenge generation. */
  datamunge_cvec_f64 rv;           /**< Challenge vector. */
  datamunge_cvec_f64 br;           /**< B times r. */
  datamunge_cvec_f64 abr;          /**< A times Br. */
  datamunge_cvec_f64 cr;           /**< C times r. */
  datamunge_cvec_f64 difference;   /**< Absolute differences for the compared prefix only. */
  bool               accepted;     /**< Whether the round passed. */
  size_t             failing_row;  /**< First mismatch or SIZE_MAX. */
} datamunge_algorithms_FreivaldsRound;

/** @brief Observe one real round after comparisons complete.
 *  @param userdata Caller-supplied context.
 *  @param round Borrowed round frame.
 *  @return DATAMUNGE_OK or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_FreivaldsObserver)(
    void*                                      userdata,
    const datamunge_algorithms_FreivaldsRound* round);

/** @brief One requested seed-sweep prefix and its result count. */
typedef struct datamunge_algorithms_FreivaldsCurveRow {
  int    rounds;   /**< Original signed requested prefix length. */
  size_t trials;   /**< Number of seeds. */
  size_t accepted; /**< Number of passing prefixes. */
} datamunge_algorithms_FreivaldsCurveRow;

/** @brief Actual maximum-prefix outcome for a seed. */
typedef struct datamunge_algorithms_FreivaldsSeedTrial {
  uint64_t seed;             /**< Initial RNG state. */
  bool     accepted;         /**< Maximum-prefix numerical verdict. */
  size_t   failed_round;     /**< First failure round or SIZE_MAX. */
  size_t   failed_row;       /**< First failure row or SIZE_MAX. */
  size_t   rounds_completed; /**< Actual completed rounds. */
} datamunge_algorithms_FreivaldsSeedTrial;

/** @brief Owned sweep results in request order and seed order. */
typedef struct datamunge_algorithms_FreivaldsSeedSweep {
  bool                                     compatible; /**< Whether dimensions match. */
  datamunge_algorithms_FreivaldsCurveRow*  rows;       /**< Owned prefix-length rows. */
  size_t                                   row_count;  /**< Number of rows. */
  datamunge_algorithms_FreivaldsSeedTrial* seeds;      /**< Owned seed trial records. */
  size_t                                   seed_count; /**< Number of seed records. */
  datamunge_algorithms_FreivaldsCounts     work;       /**< Aggregate actual work. */
} datamunge_algorithms_FreivaldsSeedSweep;

/** @brief Exhaustive numerical results over all binary challenges. */
typedef struct datamunge_algorithms_FreivaldsBinaryAudit {
  bool                                 compatible; /**< Whether dimensions match. */
  size_t                               vectors;    /**< Tested vectors. */
  size_t                               accepted;   /**< Passing vectors. */
  size_t                               rejected;   /**< Failing vectors. */
  datamunge_algorithms_FreivaldsCounts work;       /**< Aggregate actual work. */
} datamunge_algorithms_FreivaldsBinaryAudit;

/** @brief Validate every row and entry, then run the seeded verifier.
 *  @param a Left matrix.
 *  @param b Right matrix.
 *  @param c Claimed product.
 *  @param rounds Signed round request.
 *  @param seed Initial SplitMix64 state.
 *  @param out Receives the verdict and actual work.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input, DATAMUNGE_LENGTH_ERROR
 *          for size or quota, DATAMUNGE_OVERFLOW for nonfinite arithmetic, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_freivalds_verify_work(
    datamunge_algorithms_FreivaldsMatrix  a,
    datamunge_algorithms_FreivaldsMatrix  b,
    datamunge_algorithms_FreivaldsMatrix  c,
    int                                   rounds,
    uint64_t                              seed,
    datamunge_algorithms_FreivaldsResult* out);

/** @brief Forecast retained input and requested trace frames.
 *  @param a Left matrix.
 *  @param b Right matrix.
 *  @param c Claimed product.
 *  @param rounds Signed round request.
 *  @param out Receives the conservative entry count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input, DATAMUNGE_LENGTH_ERROR
 *          for size or quota, DATAMUNGE_OVERFLOW for nonfinite arithmetic, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_freivalds_trace_entries(
    datamunge_algorithms_FreivaldsMatrix a,
    datamunge_algorithms_FreivaldsMatrix b,
    datamunge_algorithms_FreivaldsMatrix c,
    int                                  rounds,
    size_t*                              out);

/** @brief Run the seeded verifier and optionally observe admitted frames.
 *  @param a Left matrix.
 *  @param b Right matrix.
 *  @param c Claimed product.
 *  @param rounds Signed round request.
 *  @param seed Initial SplitMix64 state.
 *  @param max_entries Optional entry quota. Zero disables the policy limit.
 *  @param observe Optional actual-round callback.
 *  @param userdata Callback context.
 *  @param out Receives the verdict and actual work.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input, DATAMUNGE_LENGTH_ERROR
 *          for size or quota, DATAMUNGE_OVERFLOW for nonfinite arithmetic, or DATAMUNGE_NO_MEMORY,
 * or the callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_freivalds_trace(
    datamunge_algorithms_FreivaldsMatrix   a,
    datamunge_algorithms_FreivaldsMatrix   b,
    datamunge_algorithms_FreivaldsMatrix   c,
    int                                    rounds,
    uint64_t                               seed,
    size_t                                 max_entries,
    datamunge_algorithms_FreivaldsObserver observe,
    void*                                  userdata,
    datamunge_algorithms_FreivaldsResult*  out);

/** @brief Run an admitted one-round probe with supplied binary challenge bits.
 *  @param a Left matrix.
 *  @param b Right matrix.
 *  @param c Claimed product.
 *  @param challenge Borrowed binary vector with one entry per right column.
 *  @param max_entries Optional entry quota. Zero disables the policy limit.
 *  @param observe Optional actual-round callback.
 *  @param userdata Callback context.
 *  @param out Receives the verdict and actual work.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input, DATAMUNGE_LENGTH_ERROR
 *          for size or quota, DATAMUNGE_OVERFLOW for nonfinite arithmetic, or DATAMUNGE_NO_MEMORY,
 * or the callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_freivalds_probe(
    datamunge_algorithms_FreivaldsMatrix   a,
    datamunge_algorithms_FreivaldsMatrix   b,
    datamunge_algorithms_FreivaldsMatrix   c,
    datamunge_cvec_u8                      challenge,
    size_t                                 max_entries,
    datamunge_algorithms_FreivaldsObserver observe,
    void*                                  userdata,
    datamunge_algorithms_FreivaldsResult*  out);

/** @brief Count the binary vectors of a given length.
 *  @param columns Number of binary coordinates.
 *  @param out Receives the exact vector count.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_freivalds_binary_vectors(size_t columns, size_t* out);

/** @brief Enumerate all binary vectors in low-column-first bit order.
 *  @param a Left matrix.
 *  @param b Right matrix.
 *  @param c Claimed product.
 *  @param max_vectors Enumeration quota. Zero disables the policy limit.
 *  @param out Receives numerical audit totals.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input, DATAMUNGE_LENGTH_ERROR
 *          for size or quota, DATAMUNGE_OVERFLOW for nonfinite arithmetic, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_freivalds_binary_audit(
    datamunge_algorithms_FreivaldsMatrix       a,
    datamunge_algorithms_FreivaldsMatrix       b,
    datamunge_algorithms_FreivaldsMatrix       c,
    size_t                                     max_vectors,
    datamunge_algorithms_FreivaldsBinaryAudit* out);

/** @brief Run each seed once and aggregate outcomes for requested prefixes.
 *  @param a Left matrix.
 *  @param b Right matrix.
 *  @param c Claimed product.
 *  @param prefixes Requested round counts in caller order.
 *  @param prefix_count Number of round requests.
 *  @param trials Number of consecutive seeds.
 *  @param first_seed First seed in the sweep.
 *  @param out Receives the owned result on success. Release with
 * datamunge_algorithms_FreivaldsSeedSweep_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input, DATAMUNGE_LENGTH_ERROR
 *          for size or quota, DATAMUNGE_OVERFLOW for nonfinite arithmetic, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_freivalds_seed_sweep(
    datamunge_algorithms_FreivaldsMatrix     a,
    datamunge_algorithms_FreivaldsMatrix     b,
    datamunge_algorithms_FreivaldsMatrix     c,
    const int*                               prefixes,
    size_t                                   prefix_count,
    size_t                                   trials,
    uint64_t                                 first_seed,
    datamunge_algorithms_FreivaldsSeedSweep* out);

/** @brief Release allocated sweep arrays and reset the record.
 *  @param sweep Result to free, or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_FreivaldsSeedSweep_free(
    datamunge_algorithms_FreivaldsSeedSweep* sweep);

/** @brief Draw one example entry from the caller's integer distribution.
 *  @param userdata Distribution context.
 *  @param value Receives an integer in [-9, 9].
 *  @return DATAMUNGE_OK or a callback error. */
typedef datamunge_status (*datamunge_algorithms_FreivaldsExampleDraw)(void* userdata, int* value);

/** @brief Fill the 40-by-40 example matrices and compute their exact product.
 *  @param draw Integer distribution callback.
 *  @param userdata Distribution context.
 *  @param a Destination for 1,600 row-major left entries, filled first.
 *  @param b Destination for 1,600 row-major right entries, filled second.
 *  @param product Destination for 1,600 row-major product entries.
 *  @return DATAMUNGE_OK, a callback error, DATAMUNGE_INVALID_ARGUMENT for an entry outside the
 * supported range, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_freivalds_example_matrices(
    datamunge_algorithms_FreivaldsExampleDraw draw,
    void*                                     userdata,
    double*                                   a,
    double*                                   b,
    double*                                   product);

DATAMUNGE_C_END
#endif
