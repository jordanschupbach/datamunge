/** @file metaphone.h
 *  @brief Original (Philips 1990) style Metaphone phonetic keys with this library's context
 *         rules, plus optional capture of every rule evaluation.
 *
 *  C++: datamunge/algorithms/metaphone.hpp wraps this API (datamunge::algorithms::metaphone,
 *  metaphone_analyze, metaphone_trace, metaphone_demo_words). Case mapping uses tolower/toupper
 *  of the current C locale.
 */
#ifndef DATAMUNGE_ALGORITHMS_METAPHONE_H
#define DATAMUNGE_ALGORITHMS_METAPHONE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Key and work. Release with datamunge_algorithms_MetaphoneAnalysis_free(). */
typedef struct datamunge_algorithms_MetaphoneAnalysis {
  char* normalized;       /**< Lowercased input after onset removal (NUL-terminated, library-allocated). */
  size_t normalized_size; /**< Length of normalized. */
  char* key;              /**< Uppercased key (NUL-terminated, library-allocated). */
  size_t key_size;        /**< Length of key. */
  size_t onset_removed;   /**< 0 or 1. */
  size_t iterations;      /**< Rule evaluations. */
  size_t consumed;        /**< Normalized bytes consumed. */
  size_t emitted;         /**< Output bytes. */
} datamunge_algorithms_MetaphoneAnalysis;

/** @brief One rule evaluation (C++: MetaphoneStep). */
typedef struct datamunge_algorithms_MetaphoneStep {
  size_t begin;          /**< Start in the normalized stream. */
  size_t end;            /**< Past-last consumed position. */
  unsigned char current; /**< Current byte. */
  unsigned char next;    /**< Next byte (0 when absent). */
  unsigned char next2;   /**< Second lookahead byte (0 when absent). */
  bool has_next;         /**< Next position exists. */
  bool has_next2;        /**< Second lookahead position exists. */
  const char* rule;      /**< Branch name (static string). */
  char emitted[3];       /**< Appended output (at most 2 bytes, NUL-terminated). */
  size_t emitted_size;   /**< Length of emitted. */
  size_t output_before;  /**< Output length before. */
  size_t output_after;   /**< Output length after. */
} datamunge_algorithms_MetaphoneStep;

/** @brief Complete record. Release with datamunge_algorithms_MetaphoneTrace_free(). */
typedef struct datamunge_algorithms_MetaphoneTrace {
  char* input;                                   /**< Copy of the input (NUL-terminated). */
  size_t input_size;                             /**< Input length. */
  datamunge_algorithms_MetaphoneAnalysis analysis; /**< Result. */
  datamunge_algorithms_MetaphoneStep* steps;     /**< Rule evaluations. */
  size_t step_count;                             /**< Number of steps. */
  size_t captured_entries;                       /**< Logical capture count. */
} datamunge_algorithms_MetaphoneTrace;

/** @brief Metaphone key and work.
 *  @param name Bytes.
 *  @param n Byte count.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_metaphone_analyze(const char* name, size_t n,
                                                                        datamunge_algorithms_MetaphoneAnalysis* out);

/** @brief Metaphone with capture.
 *  @param name Bytes.
 *  @param n Byte count.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Metaphone complete capture"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_metaphone_trace(const char* name, size_t n, size_t max_entries,
                                                                      datamunge_algorithms_MetaphoneTrace* out);

/** @brief Demonstration words.
 *  @param count Receives the number of words.
 *  @return Static array of NUL-terminated words. */
DATAMUNGE_C_API const char* const* datamunge_algorithms_metaphone_demo_words(size_t* count);

/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MetaphoneAnalysis_free(datamunge_algorithms_MetaphoneAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MetaphoneTrace_free(datamunge_algorithms_MetaphoneTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_METAPHONE_H */
