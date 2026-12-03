/** @file pearson_hashing.h
 *  @brief Checked permutation-table byte hashing (Pearson hashing); an educational
 *         noncryptographic hash.
 *
 *  C++: datamunge/algorithms/pearson_hashing.hpp wraps this API (datamunge::algorithms::
 *  pearson_default_table, pearson_hash, pearson_hash_trace, pearson_hash_wide).
 *
 *  Reference: Pearson (1990), Fast Hashing of Variable-Length Text Strings, Communications of
 *  the ACM 33, 677-680, doi:10.1145/78973.78978.
 */
#ifndef DATAMUNGE_ALGORITHMS_PEARSON_HASHING_H
#define DATAMUNGE_ALGORITHMS_PEARSON_HASHING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One byte lookup of an eight-bit hash. */
typedef struct datamunge_algorithms_PearsonStep {
  size_t index;        /**< Zero-based input byte position. */
  uint8_t byte;        /**< Input byte. */
  uint8_t before;      /**< Accumulator before the lookup. */
  uint8_t table_index; /**< before XOR byte. */
  uint8_t after;       /**< Table lookup result. */
} datamunge_algorithms_PearsonStep;

/** @brief Final hash and lookup history. Release with datamunge_algorithms_PearsonTrace_free(). */
typedef struct datamunge_algorithms_PearsonTrace {
  uint8_t hash;                            /**< Final accumulator, zero for empty input. */
  datamunge_algorithms_PearsonStep* steps; /**< One lookup per input byte. */
  size_t step_count;                       /**< Number of lookups. */
} datamunge_algorithms_PearsonTrace;

/** @brief The library's fixed 256-byte permutation (static storage; never freed).
 *  @return The table. */
DATAMUNGE_C_API const uint8_t* datamunge_algorithms_pearson_default_table(void);

/** @brief Hashes @p n bytes from accumulator zero with a validated permutation.
 *  @param data Bytes.
 *  @param n Number of bytes.
 *  @param table 256-entry byte permutation, or NULL for the default table.
 *  @param out Receives the hash.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Pearson table must be a permutation"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pearson_hash(const char* data, size_t n, const uint8_t* table,
                                                                   uint8_t* out);

/** @brief As datamunge_algorithms_pearson_hash(), recording every lookup.
 *  @param data Bytes.
 *  @param n Number of bytes.
 *  @param table 256-entry permutation, or NULL for the default table.
 *  @param max_steps Cap on @p n; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Pearson table must be a permutation");
 *          DATAMUNGE_LENGTH_ERROR ("Pearson history cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pearson_hash_trace(const char* data, size_t n,
                                                                         const uint8_t* table, size_t max_steps,
                                                                         datamunge_algorithms_PearsonTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PearsonTrace_free(datamunge_algorithms_PearsonTrace* trace);

/** @brief Concatenates @p width Pearson lanes (lane j starts from table[(data[0] + j) % 256]),
 *         big-endian in the low bytes of the result; empty data gives zero.
 *  @param data Bytes.
 *  @param n Number of bytes.
 *  @param width Number of lanes in [1, 8].
 *  @param table 256-entry permutation, or NULL for the default table.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Pearson table must be a permutation",
 *          "Pearson width must be in [1,8]"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pearson_hash_wide(const char* data, size_t n, int width,
                                                                        const uint8_t* table, uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PEARSON_HASHING_H */
