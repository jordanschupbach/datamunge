/** @file lz77.h
 *  @brief LZ77 greedy sliding-window byte encoder (oldest candidate wins ties) and a validated,
 *         overlap-capable decoder, each with optional capture of every comparison or byte.
 *
 *  C++: datamunge/algorithms/lz77.hpp wraps this API (datamunge::algorithms::lz77_encode,
 *  lz77_encode_analyze, lz77_encode_trace, lz77_decode, lz77_decode_analyze, lz77_decode_trace,
 *  lz77_demo_text).
 */
#ifndef DATAMUNGE_ALGORITHMS_LZ77_H
#define DATAMUNGE_ALGORITHMS_LZ77_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One (offset, length, next) tuple (C++: LZ77Token). */
typedef struct datamunge_algorithms_LZ77Token {
  int offset;   /**< Distance back from the token start (0 for pure literals). */
  int length;   /**< Copied bytes. */
  char next;    /**< Literal byte (ignored when literal is false). */
  bool literal; /**< Whether next is appended after the copy. */
} datamunge_algorithms_LZ77Token;

/** @brief Encoder work (C++: LZ77EncodeWork). */
typedef struct datamunge_algorithms_LZ77EncodeWork {
  size_t candidates;   /**< Window candidates visited. */
  size_t comparisons;  /**< Byte comparisons. */
  size_t best_updates; /**< Strict best-length improvements. */
  size_t emissions;    /**< Emitted tokens. */
} datamunge_algorithms_LZ77EncodeWork;

/** @brief Encoder output. Release with datamunge_algorithms_LZ77EncodeAnalysis_free(). */
typedef struct datamunge_algorithms_LZ77EncodeAnalysis {
  datamunge_algorithms_LZ77Token* tokens;  /**< Greedy tuples (library-allocated). */
  size_t token_count;                      /**< Number of tokens. */
  datamunge_algorithms_LZ77EncodeWork work; /**< Work. */
} datamunge_algorithms_LZ77EncodeAnalysis;

/** @brief One byte comparison (C++: LZ77Comparison). */
typedef struct datamunge_algorithms_LZ77Comparison {
  size_t input;     /**< Token start. */
  size_t candidate; /**< Candidate start. */
  size_t length;    /**< Matched length before this comparison. */
  unsigned left;    /**< Candidate byte. */
  unsigned right;   /**< Input byte. */
  bool equal;       /**< Outcome. */
} datamunge_algorithms_LZ77Comparison;

/** @brief One completed candidate (C++: LZ77Candidate). */
typedef struct datamunge_algorithms_LZ77Candidate {
  size_t input;     /**< Token start. */
  size_t candidate; /**< Candidate start. */
  size_t matched;   /**< Match length. */
  bool new_best;    /**< Strict improvement. */
} datamunge_algorithms_LZ77Candidate;

/** @brief One emission (C++: LZ77Emission). */
typedef struct datamunge_algorithms_LZ77Emission {
  size_t input; /**< Token start. */
  size_t next;  /**< One past the consumed input. */
  size_t token; /**< Token index. */
} datamunge_algorithms_LZ77Emission;

/** @brief Encoder record. Release with datamunge_algorithms_LZ77EncodeTrace_free(). */
typedef struct datamunge_algorithms_LZ77EncodeTrace {
  char* input;                                     /**< Copy of the input (NUL-terminated). */
  size_t input_size;                               /**< Input bytes. */
  datamunge_algorithms_LZ77Comparison* comparisons; /**< Comparisons. */
  size_t comparison_count;                         /**< Number of comparisons. */
  datamunge_algorithms_LZ77Candidate* candidates;  /**< Candidates. */
  size_t candidate_count;                          /**< Number of candidates. */
  datamunge_algorithms_LZ77Emission* emissions;    /**< Emissions. */
  size_t emission_count;                           /**< Number of emissions. */
  datamunge_algorithms_LZ77EncodeAnalysis analysis; /**< Result. */
  size_t captured_entries;                         /**< Logical capture count. */
} datamunge_algorithms_LZ77EncodeTrace;

/** @brief Decoder output. Release with datamunge_algorithms_LZ77DecodeAnalysis_free(). */
typedef struct datamunge_algorithms_LZ77DecodeAnalysis {
  char* data;               /**< Decoded bytes (NUL-terminated, library-allocated). */
  size_t size;              /**< Decoded byte count. */
  size_t tokens;            /**< Tokens processed. */
  size_t copied;            /**< Copy bytes. */
  size_t literals;          /**< Literal bytes. */
  size_t overlapping_reads; /**< Copy reads of bytes produced by the same token. */
} datamunge_algorithms_LZ77DecodeAnalysis;

/** @brief One emitted byte (C++: LZ77Byte). */
typedef struct datamunge_algorithms_LZ77Byte {
  size_t token;    /**< Token index. */
  size_t position; /**< Output index. */
  size_t source;   /**< Copy source, SIZE_MAX for a literal. */
  unsigned value;  /**< Byte value. */
} datamunge_algorithms_LZ77Byte;

/** @brief Decoder record. Release with datamunge_algorithms_LZ77DecodeTrace_free(). */
typedef struct datamunge_algorithms_LZ77DecodeTrace {
  datamunge_algorithms_LZ77Token* input;           /**< Copy of the tokens. */
  size_t input_count;                              /**< Number of tokens. */
  datamunge_algorithms_LZ77Byte* bytes;            /**< Byte writes. */
  size_t byte_count;                               /**< Number of byte writes. */
  datamunge_algorithms_LZ77DecodeAnalysis analysis; /**< Result. */
  size_t captured_entries;                         /**< Tokens plus bytes. */
} datamunge_algorithms_LZ77DecodeTrace;

/** @brief Greedy encoding.
 *  @param data Bytes.
 *  @param n Byte count.
 *  @param window Offset cap (>= 0).
 *  @param max_match Match length cap (>= 0).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LZ77: negative window or match cap");
 *          DATAMUNGE_LENGTH_ERROR ("LZ77: input exceeds native int token geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lz77_encode_analyze(const char* data, size_t n, int window,
                                                                          int max_match,
                                                                          datamunge_algorithms_LZ77EncodeAnalysis* out);

/** @brief Greedy encoding with capture.
 *  @param data Bytes.
 *  @param n Byte count.
 *  @param window Offset cap.
 *  @param max_match Match length cap.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("LZ77: encoder trace quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lz77_encode_trace(const char* data, size_t n, int window,
                                                                        int max_match, size_t max_entries,
                                                                        datamunge_algorithms_LZ77EncodeTrace* out);

/** @brief Validates and decodes a token stream.
 *  @param tokens Tokens.
 *  @param count Number of tokens.
 *  @param max_output_bytes Output cap, 0 for none.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LZ77: invalid complete token stream");
 *          DATAMUNGE_LENGTH_ERROR ("LZ77: complete decoded output limit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lz77_decode_analyze(const datamunge_algorithms_LZ77Token* tokens,
                                                                          size_t count, size_t max_output_bytes,
                                                                          datamunge_algorithms_LZ77DecodeAnalysis* out);

/** @brief Decoding with capture.
 *  @param tokens Tokens.
 *  @param count Number of tokens.
 *  @param max_output_bytes Output cap, 0 for none.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("LZ77: complete decoder trace quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lz77_decode_trace(const datamunge_algorithms_LZ77Token* tokens,
                                                                        size_t count, size_t max_output_bytes,
                                                                        size_t max_entries,
                                                                        datamunge_algorithms_LZ77DecodeTrace* out);

/** @brief A short repetitive demonstration text.
 *  @return Static NUL-terminated text. */
DATAMUNGE_C_API const char* datamunge_algorithms_lz77_demo_text(void);

/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LZ77EncodeAnalysis_free(datamunge_algorithms_LZ77EncodeAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LZ77EncodeTrace_free(datamunge_algorithms_LZ77EncodeTrace* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LZ77DecodeAnalysis_free(datamunge_algorithms_LZ77DecodeAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LZ77DecodeTrace_free(datamunge_algorithms_LZ77DecodeTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LZ77_H */
