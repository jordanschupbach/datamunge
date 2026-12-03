/** @file aho_corasick.h
 *  @brief Aho-Corasick multi-pattern string matching: a trie with failure and dictionary links,
 *         built once and scanned over many texts in time linear in text plus matches.
 *
 *  Patterns and texts are byte strings (datamunge_text / pointer + length). Edges are ordered by
 *  the byte value as a (signed) `char`, matching the C++ API. C++:
 *  datamunge/algorithms/aho_corasick.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_AHO_CORASICK_H
#define DATAMUNGE_ALGORITHMS_AHO_CORASICK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One occurrence: pattern @c pattern_index starts at byte @c position. */
typedef struct datamunge_algorithms_AhoCorasickMatch {
  size_t position;      /**< 0-based start byte. */
  size_t pattern_index; /**< Index into the dictionary. */
} datamunge_algorithms_AhoCorasickMatch;

/** @brief Work counters of one scan. */
typedef struct datamunge_algorithms_AhoCorasickScanStats {
  size_t characters;    /**< Characters read. */
  size_t goto_steps;    /**< Trie edges taken. */
  size_t failure_steps; /**< Failure links followed. */
  size_t matches;       /**< Occurrences reported. */
} datamunge_algorithms_AhoCorasickScanStats;

/** @brief Read-only description of one automaton state (pointers valid while the automaton lives). */
typedef struct datamunge_algorithms_AhoCorasickState {
  size_t depth;              /**< Length of the state's prefix. */
  size_t fail;               /**< Failure link. */
  size_t dict;               /**< Dictionary link (0 when none). */
  size_t parent;             /**< Trie parent. */
  char label;                /**< Edge label from the parent (0 for the root). */
  const size_t* outputs;     /**< Patterns ending exactly here, in dictionary order. */
  size_t output_count;       /**< Number of outputs. */
  const char* edge_labels;   /**< Goto labels in ascending (signed char) order. */
  const size_t* edge_targets; /**< Goto targets, parallel to edge_labels. */
  size_t edge_count;         /**< Number of goto edges. */
} datamunge_algorithms_AhoCorasickState;

/** @brief Opaque automaton. */
typedef struct datamunge_algorithms_AhoCorasick datamunge_algorithms_AhoCorasick;

/** @brief Builds the automaton (patterns are copied; empty patterns match nowhere).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_AhoCorasick_create(const datamunge_text* patterns, size_t count,
                                                                          datamunge_algorithms_AhoCorasick** out);
/** @brief Releases the automaton (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_AhoCorasick_destroy(datamunge_algorithms_AhoCorasick* ac);
/** @brief Number of patterns. */
DATAMUNGE_C_API size_t datamunge_algorithms_AhoCorasick_pattern_count(const datamunge_algorithms_AhoCorasick* ac);
/** @brief Pattern @p i (a view into the automaton's copy). */
DATAMUNGE_C_API datamunge_text datamunge_algorithms_AhoCorasick_pattern(const datamunge_algorithms_AhoCorasick* ac,
                                                                        size_t i);
/** @brief Number of trie states including the root. */
DATAMUNGE_C_API size_t datamunge_algorithms_AhoCorasick_state_count(const datamunge_algorithms_AhoCorasick* ac);
/** @brief States in breadth-first order (state_count entries). */
DATAMUNGE_C_API const size_t* datamunge_algorithms_AhoCorasick_bfs_order(const datamunge_algorithms_AhoCorasick* ac);
/** @brief Describes state @p s (< state_count). */
DATAMUNGE_C_API void datamunge_algorithms_AhoCorasick_state(const datamunge_algorithms_AhoCorasick* ac, size_t s,
                                                            datamunge_algorithms_AhoCorasickState* out);
/** @brief Writes the prefix spelled by state @p s into @p buffer (depth bytes, no terminator). */
DATAMUNGE_C_API void datamunge_algorithms_AhoCorasick_prefix(const datamunge_algorithms_AhoCorasick* ac, size_t s,
                                                             char* buffer);

/** @brief Every occurrence, ordered by end position and then dictionary-link order.
 *  @param matches Receives a library-allocated array (release with datamunge_free(); NULL when empty).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_AhoCorasick_search(const datamunge_algorithms_AhoCorasick* ac,
                                                                         const char* text, size_t size,
                                                                         datamunge_algorithms_AhoCorasickMatch** matches,
                                                                         size_t* count);
/** @brief Occurrence counts per pattern into @p counts (pattern_count entries). */
DATAMUNGE_C_API void datamunge_algorithms_AhoCorasick_count(const datamunge_algorithms_AhoCorasick* ac,
                                                            const char* text, size_t size, size_t* counts);
/** @brief Longest pattern starting at each matched position (first such pattern in search order on
 *         ties), ascending by position; library-allocated like search().
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_AhoCorasick_longest_at(
    const datamunge_algorithms_AhoCorasick* ac, const char* text, size_t size,
    datamunge_algorithms_AhoCorasickMatch** matches, size_t* count);
/** @brief Work counters of one scan over @p text. */
DATAMUNGE_C_API void datamunge_algorithms_AhoCorasick_scan_stats(const datamunge_algorithms_AhoCorasick* ac,
                                                                 const char* text, size_t size,
                                                                 datamunge_algorithms_AhoCorasickScanStats* out);
/** @brief One-shot search: builds an automaton for @p patterns and searches @p text.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_aho_corasick_search(const char* text, size_t size,
                                                                          const datamunge_text* patterns, size_t count,
                                                                          datamunge_algorithms_AhoCorasickMatch** matches,
                                                                          size_t* match_count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_AHO_CORASICK_H */
