/** @file lzw.h
 *  @brief Lempel-Ziv-Welch byte compression with unbounded integer codes (seeded 0..255), a
 *         validating decoder (including the code == next-code special case) and optional capture
 *         of every encoder decision and decoded word.
 *
 *  C++: datamunge/algorithms/lzw.hpp wraps this API (datamunge::algorithms::lzw_encode,
 *  lzw_encode_analyze, lzw_encode_trace, lzw_decode, lzw_decode_analyze, lzw_decode_trace,
 *  lzw_classic_text).
 */
#ifndef DATAMUNGE_ALGORITHMS_LZW_H
#define DATAMUNGE_ALGORITHMS_LZW_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Encoder work (C++: LZWEncodeWork). */
typedef struct datamunge_algorithms_LZWEncodeWork {
  size_t input_bytes;      /**< Input bytes processed. */
  size_t lookups;          /**< Dictionary lookups. */
  size_t candidate_bytes;  /**< Sum of candidate string lengths. */
  size_t insertions;       /**< Learned entries. */
  size_t dictionary_bytes; /**< Sum of stored string lengths (256 seed bytes included). */
  size_t emissions;        /**< Emitted codes. */
} datamunge_algorithms_LZWEncodeWork;

/** @brief Encoder output. Release with datamunge_algorithms_LZWEncodeAnalysis_free(). */
typedef struct datamunge_algorithms_LZWEncodeAnalysis {
  int* codes;                              /**< Emitted codes (library-allocated). */
  size_t code_count;                       /**< Number of codes. */
  datamunge_algorithms_LZWEncodeWork work; /**< Work. */
} datamunge_algorithms_LZWEncodeAnalysis;

/** @brief One encoder decision (C++: LZWEncodeStep). Strings are library-allocated and NUL-terminated. */
typedef struct datamunge_algorithms_LZWEncodeStep {
  size_t input_index;    /**< Input position (input size on the final flush). */
  unsigned byte;         /**< Input byte (0 on flush). */
  bool flush;            /**< Final pending-prefix emission. */
  char* prefix;          /**< Pending prefix before the decision. */
  size_t prefix_size;    /**< Prefix length. */
  char* candidate;       /**< Prefix plus byte (empty on flush). */
  size_t candidate_size; /**< Candidate length. */
  bool known;            /**< Candidate is in the dictionary. */
  int emitted_code;      /**< Emitted code or -1. */
  int learned_code;      /**< Learned code or -1. */
} datamunge_algorithms_LZWEncodeStep;

/** @brief Encoder record. Release with datamunge_algorithms_LZWEncodeTrace_free(). */
typedef struct datamunge_algorithms_LZWEncodeTrace {
  char* input;                                    /**< Copy of the input (NUL-terminated). */
  size_t input_size;                              /**< Input bytes. */
  datamunge_algorithms_LZWEncodeStep* steps;      /**< Decisions. */
  size_t step_count;                              /**< Number of steps. */
  datamunge_algorithms_LZWEncodeAnalysis analysis; /**< Result. */
  size_t captured_entries;                        /**< Logical capture count. */
} datamunge_algorithms_LZWEncodeTrace;

/** @brief Decoder work (C++: LZWDecodeWork). */
typedef struct datamunge_algorithms_LZWDecodeWork {
  size_t codes;            /**< Codes processed. */
  size_t insertions;       /**< Learned entries. */
  size_t special_cases;    /**< code == next-code reconstructions. */
  size_t dictionary_bytes; /**< Dictionary string bytes (0 on empty input). */
  size_t emitted_bytes;    /**< Output bytes. */
} datamunge_algorithms_LZWDecodeWork;

/** @brief Decoder output. Release with datamunge_algorithms_LZWDecodeAnalysis_free(). */
typedef struct datamunge_algorithms_LZWDecodeAnalysis {
  char* data;                              /**< Decoded bytes (NUL-terminated, library-allocated). */
  size_t size;                             /**< Decoded byte count. */
  datamunge_algorithms_LZWDecodeWork work; /**< Work. */
} datamunge_algorithms_LZWDecodeAnalysis;

/** @brief One decoded word (C++: LZWDecodeStep). Strings are library-allocated and NUL-terminated. */
typedef struct datamunge_algorithms_LZWDecodeStep {
  size_t input_index;        /**< Code index. */
  int code;                  /**< Code. */
  bool special;              /**< code == next code. */
  char* entry;               /**< Decoded word. */
  size_t entry_size;         /**< Word length. */
  int learned_code;          /**< Learned code, -1 for the first code. */
  char* learned_entry;       /**< Learned word (empty for the first code). */
  size_t learned_entry_size; /**< Learned word length. */
  size_t output_begin;       /**< Output size before. */
  size_t output_end;         /**< Output size after. */
} datamunge_algorithms_LZWDecodeStep;

/** @brief Decoder record. Release with datamunge_algorithms_LZWDecodeTrace_free(). */
typedef struct datamunge_algorithms_LZWDecodeTrace {
  int* input;                                     /**< Copy of the codes. */
  size_t input_count;                             /**< Number of codes. */
  datamunge_algorithms_LZWDecodeStep* steps;      /**< Decoded words. */
  size_t step_count;                              /**< Number of steps. */
  datamunge_algorithms_LZWDecodeAnalysis analysis; /**< Result. */
  size_t captured_entries;                        /**< Logical capture count. */
} datamunge_algorithms_LZWDecodeTrace;

/** @brief Encodes bytes.
 *  @param data Bytes.
 *  @param n Byte count.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lzw_encode_analyze(const char* data, size_t n,
                                                                         datamunge_algorithms_LZWEncodeAnalysis* out);

/** @brief Encodes with capture.
 *  @param data Bytes.
 *  @param n Byte count.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("LZW: capture quota"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lzw_encode_trace(const char* data, size_t n, size_t max_entries,
                                                                       datamunge_algorithms_LZWEncodeTrace* out);

/** @brief Validates and decodes codes.
 *  @param codes Codes.
 *  @param count Number of codes.
 *  @param max_output_bytes Output cap, 0 for none.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LZW: first code is not a seed byte", "LZW:
 *          unavailable future dictionary code"); DATAMUNGE_LENGTH_ERROR ("LZW: decoded output cap");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lzw_decode_analyze(const int* codes, size_t count,
                                                                         size_t max_output_bytes,
                                                                         datamunge_algorithms_LZWDecodeAnalysis* out);

/** @brief Decodes with capture.
 *  @param codes Codes.
 *  @param count Number of codes.
 *  @param max_output_bytes Output cap, 0 for none.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("LZW: capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lzw_decode_trace(const int* codes, size_t count,
                                                                       size_t max_output_bytes, size_t max_entries,
                                                                       datamunge_algorithms_LZWDecodeTrace* out);

/** @brief The classic example text "TOBEORNOTTOBEORTOBEORNOT".
 *  @return Static NUL-terminated text. */
DATAMUNGE_C_API const char* datamunge_algorithms_lzw_classic_text(void);

/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LZWEncodeAnalysis_free(datamunge_algorithms_LZWEncodeAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LZWEncodeTrace_free(datamunge_algorithms_LZWEncodeTrace* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LZWDecodeAnalysis_free(datamunge_algorithms_LZWDecodeAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LZWDecodeTrace_free(datamunge_algorithms_LZWDecodeTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LZW_H */
