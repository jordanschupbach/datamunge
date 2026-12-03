/** @file run_length_encoding.h
 *  @brief Raw-byte run-length encoding and decoding with checked policies and span traces.
 *
 *  C++: datamunge/algorithms/run_length_encoding.hpp wraps this API (rle_encode, rle_decode, ...).
 */
#ifndef DATAMUNGE_ALGORITHMS_RUN_LENGTH_ENCODING_H
#define DATAMUNGE_ALGORITHMS_RUN_LENGTH_ENCODING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One run: a raw byte and its repetition count. */
typedef struct datamunge_algorithms_Run {
  char symbol;  /**< Raw byte. */
  size_t count; /**< Repetition count (positive for encoder runs). */
} datamunge_algorithms_Run;

/** @brief Size policies; zero disables a cap. */
typedef struct datamunge_algorithms_RLEOptions {
  size_t max_bytes;         /**< Source or decoded byte count (default 1000000). */
  size_t max_runs;          /**< Input/output run count (default 1000000). */
  size_t max_trace_entries; /**< Span records (default 1000000). */
} datamunge_algorithms_RLEOptions;

/** @brief One source or append span. */
typedef struct datamunge_algorithms_RLEStep {
  size_t run_index;   /**< Chronological run id. */
  size_t begin;       /**< First byte position. */
  size_t end;         /**< First byte after the run. */
  char symbol;        /**< Raw byte. */
  size_t comparisons; /**< Encoder equality tests for this run (boundary included); zero when decoding. */
} datamunge_algorithms_RLEStep;

/** @brief Result of one encode or decode. Release with datamunge_algorithms_RLERun_free(). */
typedef struct datamunge_algorithms_RLERun {
  char* text;                          /**< Original input or decoded bytes (NUL-terminated). */
  size_t text_size;                    /**< Byte count. */
  datamunge_algorithms_Run* runs;      /**< Encoded runs or a copy of the decoder input. */
  size_t runs_size;                    /**< Number of runs. */
  bool decoding;                       /**< Whether this run decoded. */
  size_t comparisons;                  /**< Encoder equality tests. */
  size_t emitted_bytes;                /**< Decoded bytes; zero during encoding. */
  datamunge_algorithms_RLEStep* steps; /**< Spans (trace only), else NULL. */
  size_t steps_size;                   /**< Number of spans. */
} datamunge_algorithms_RLERun;

/** @brief Default options (every cap 1000000).
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_RLEOptions datamunge_algorithms_RLEOptions_default(void) {
  datamunge_algorithms_RLEOptions o;
  o.max_bytes = 1000000;
  o.max_runs = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Encodes maximal byte runs.
 *  @param text Raw bytes.
 *  @param options Policies.
 *  @param capture Nonzero to record spans.
 *  @param out Receives the run; release with datamunge_algorithms_RLERun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("RLE: source policy", "RLE: run policy", "RLE: history
 *          policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rle_encode_run(datamunge_text text,
                                                                     datamunge_algorithms_RLEOptions options, int capture,
                                                                     datamunge_algorithms_RLERun* out);

/** @brief Decodes runs after validating the complete geometry.
 *  @param runs Runs.
 *  @param count Number of runs.
 *  @param options Policies.
 *  @param capture Nonzero to record spans.
 *  @param out Receives the run; release with datamunge_algorithms_RLERun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR for a policy or capacity; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rle_decode_run(const datamunge_algorithms_Run* runs, size_t count,
                                                                     datamunge_algorithms_RLEOptions options, int capture,
                                                                     datamunge_algorithms_RLERun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_RLERun_free(datamunge_algorithms_RLERun* run);

/** @brief Fixture of size bytes: all 'A', or alternating "ABAB...".
 *  @param size Byte count.
 *  @param alternating Nonzero for the alternating pattern.
 *  @param max_bytes Size cap; zero disables it.
 *  @param out Caller buffer of size bytes.
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR ("RLE: fixture policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rle_example_pattern(size_t size, int alternating, size_t max_bytes,
                                                                          char* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RUN_LENGTH_ENCODING_H */
