/** @file burrows_wheeler.h
 *  @brief Byte-consistent cyclic Burrows-Wheeler transform (no sentinel, unsigned byte order,
 *         equal rotations ordered by start offset) with comparison counts, and stable LF inversion.
 *
 *  Rotations are sorted with a top-down merge sort (split at lo+(hi-lo)/2, left half first; a
 *  merge step takes the right element only when it is strictly smaller), so the comparison counts
 *  are a fixed function of the input.
 *
 *  C++: datamunge/algorithms/burrows_wheeler.hpp wraps this API (datamunge::algorithms::bwt_*).
 *
 *  Reference: M. Burrows and D. J. Wheeler (1994), A Block-sorting Lossless Data Compression
 *  Algorithm, SRC Research Report 124.
 */
#ifndef DATAMUNGE_ALGORITHMS_BURROWS_WHEELER_H
#define DATAMUNGE_ALGORITHMS_BURROWS_WHEELER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Last column and primary row. Release with datamunge_algorithms_BWTResult_free(). */
typedef struct datamunge_algorithms_BWTResult {
  char* transformed; /**< size bytes (NUL-terminated, may contain NUL). */
  size_t size;       /**< Length. */
  size_t index;      /**< Row of the original rotation; 0 for empty input. */
} datamunge_algorithms_BWTResult;

/** @brief Forward trace budget. */
typedef struct datamunge_algorithms_BWTForwardOptions {
  size_t max_byte_comparisons; /**< Inspected-byte-pair budget; zero means unlimited. */
} datamunge_algorithms_BWTForwardOptions;

/** @brief Forward run with sorted starts and comparison counts. Release with
 *  datamunge_algorithms_BWTForwardTrace_free(). */
typedef struct datamunge_algorithms_BWTForwardTrace {
  char* input;                           /**< Copy of the input. */
  size_t input_size;                     /**< Its length. */
  datamunge_algorithms_BWTResult result; /**< Transform. */
  size_t* rotation_starts;               /**< input_size sorted start offsets. */
  size_t rotation_comparisons;           /**< Comparator calls. */
  size_t byte_comparisons;               /**< Byte pairs inspected. */
  size_t equal_rotation_comparisons;     /**< Calls that found equal rotations. */
} datamunge_algorithms_BWTForwardTrace;

/** @brief Stable last-to-first mapping. Release with datamunge_algorithms_BWTLFMapping_free(). */
typedef struct datamunge_algorithms_BWTLFMapping {
  size_t counts[256];      /**< Byte frequencies. */
  size_t starts[256];      /**< Bytes strictly below each value. */
  char* first_column;      /**< Sorted bytes (NULL when not recorded). */
  size_t* occurrence_rank; /**< Earlier equal bytes at each position (NULL when not recorded). */
  size_t* lf;              /**< starts[L[i]] + occurrence_rank[i]. */
  size_t size;             /**< n. */
} datamunge_algorithms_BWTLFMapping;

/** @brief One inversion step. */
typedef struct datamunge_algorithms_BWTInverseStep {
  size_t row;          /**< Current row. */
  size_t next_row;     /**< lf[row]. */
  size_t output_index; /**< Position written. */
  unsigned char value; /**< Byte written. */
} datamunge_algorithms_BWTInverseStep;

/** @brief Inversion with mapping and steps. Release with datamunge_algorithms_BWTInverseTrace_free(). */
typedef struct datamunge_algorithms_BWTInverseTrace {
  datamunge_algorithms_BWTResult input;       /**< Copy of the encoded pair. */
  datamunge_algorithms_BWTLFMapping mapping;  /**< Mapping with provenance. */
  char* output;                               /**< Decoded bytes (NUL-terminated). */
  size_t output_size;                         /**< n. */
  datamunge_algorithms_BWTInverseStep* steps; /**< n steps. */
  size_t step_count;                          /**< n. */
} datamunge_algorithms_BWTInverseTrace;

/** @brief Forward transform.
 *  @param text Bytes.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bwt_transform(datamunge_text text, datamunge_algorithms_BWTResult* out);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_BWTResult_free(datamunge_algorithms_BWTResult* result);

/** @brief Forward transform with sorted starts and counts.
 *  @param text Bytes.
 *  @param options Budget.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("BWT byte-comparison budget exceeded"); DATAMUNGE_OVERFLOW
 *          ("BWT trace counter overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bwt_transform_trace(datamunge_text text,
                                                                         datamunge_algorithms_BWTForwardOptions options,
                                                                         datamunge_algorithms_BWTForwardTrace* out);

/** @brief Releases a forward trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BWTForwardTrace_free(datamunge_algorithms_BWTForwardTrace* trace);

/** @brief LF mapping with first column and occurrence ranks.
 *  @param last Last column.
 *  @param out Receives the mapping (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bwt_lf_mapping(datamunge_text last, datamunge_algorithms_BWTLFMapping* out);

/** @brief Releases a mapping and zeroes it (NULL is ignored).
 *  @param mapping The mapping. */
DATAMUNGE_C_API void datamunge_algorithms_BWTLFMapping_free(datamunge_algorithms_BWTLFMapping* mapping);

/** @brief Inverts a last column / primary row pair.
 *  @param last Last column.
 *  @param index Primary row.
 *  @param out Receives NUL-terminated library-owned bytes (datamunge_free()); NULL on failure.
 *  @param out_size Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BWT primary index is outside the last column");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bwt_inverse(datamunge_text last, size_t index, char** out,
                                                                 size_t* out_size);

/** @brief Inverts with the mapping and every step recorded.
 *  @param last Last column.
 *  @param index Primary row.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_bwt_inverse(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bwt_inverse_trace(datamunge_text last, size_t index,
                                                                       datamunge_algorithms_BWTInverseTrace* out);

/** @brief Releases an inverse trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BWTInverseTrace_free(datamunge_algorithms_BWTInverseTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BURROWS_WHEELER_H */
