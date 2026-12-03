/** @file wildcard.h
 *  @brief Restricted-glob matching ('*' any run of bytes, '?' one byte, everything else a
 *         literal byte) with work counters, transition traces, the prefix dynamic program and
 *         its plot (C API).
 *
 *  Texts and patterns are borrowed byte strings (datamunge_text; NUL bytes allowed).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) for a zero budget
 *  ("wildcard_match_trace: zero event budget", "wildcard_dp_table: zero cell budget"),
 *  DATAMUNGE_LENGTH_ERROR (std::length_error) when a budget is exceeded
 *  ("wildcard_match_trace: event budget exceeded", "wildcard_dp_table: cell budget exceeded"),
 *  plot verb errors and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/algorithms/wildcard.hpp (WildcardMatchStats, wildcard_match_stats(),
 *  wildcard_match_trace(), wildcard_dp_table(), wildcard_dp_plot(), wildcard_summary(),
 *  wildcard_filter()) and wildcard_match() of datamunge/algorithms/substrings.hpp wrap this API;
 *  the DataFrame marshalling stays in C++.
 */
#ifndef DATAMUNGE_ALGORITHMS_WILDCARD_H
#define DATAMUNGE_ALGORITHMS_WILDCARD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Result and work counters of the greedy last-star scan (C++ WildcardMatchStats). */
typedef struct datamunge_algorithms_WildcardMatchStats {
  bool matched;            /**< Whole-text acceptance result. */
  size_t steps;            /**< Text-loop iterations plus trailing-star transitions. */
  size_t literal_tests;    /**< Literal byte-equality comparisons. */
  size_t question_matches; /**< Text bytes matched by a question mark. */
  size_t star_steps;       /**< Pattern-star visits, including trailing-star transitions. */
  size_t retries;          /**< Expansions of the most recently remembered star. */
} datamunge_algorithms_WildcardMatchStats;

/** @brief Kind of one recorded transition. */
typedef enum datamunge_algorithms_WildcardAction {
  DATAMUNGE_ALGORITHMS_WILDCARD_STAR_EMPTY = 0,    /**< "star-empty": a star matched nothing (so far). */
  DATAMUNGE_ALGORITHMS_WILDCARD_QUESTION = 1,      /**< "question": '?' consumed a byte. */
  DATAMUNGE_ALGORITHMS_WILDCARD_LITERAL = 2,       /**< "literal": a literal byte matched. */
  DATAMUNGE_ALGORITHMS_WILDCARD_EXPAND_STAR = 3,   /**< "expand-star": the remembered star took one more byte. */
  DATAMUNGE_ALGORITHMS_WILDCARD_REJECT = 4,        /**< "reject": mismatch with no star to retry. */
  DATAMUNGE_ALGORITHMS_WILDCARD_TRAILING_STAR = 5, /**< "trailing-star": a star after the text end. */
  DATAMUNGE_ALGORITHMS_WILDCARD_ACCEPT = 6,        /**< "accept": the whole pattern was consumed. */
  DATAMUNGE_ALGORITHMS_WILDCARD_REJECT_END = 7     /**< "reject-end": pattern left after the text end. */
} datamunge_algorithms_WildcardAction;

/** @brief The trace name of an action ("star-empty", "question", ...); "" for other values. */
DATAMUNGE_C_API const char* datamunge_algorithms_wildcard_action_name(datamunge_algorithms_WildcardAction action);

/** @brief One recorded transition of the scan. */
typedef struct datamunge_algorithms_WildcardEvent {
  datamunge_algorithms_WildcardAction action; /**< Branch or terminal decision. */
  size_t before_i;                            /**< Text offset before the transition. */
  size_t before_j;                            /**< Pattern offset before the transition. */
  size_t after_i;                             /**< Text offset after. */
  size_t after_j;                             /**< Pattern offset after. */
  size_t star;                                /**< Remembered pattern star, SIZE_MAX for none. */
  size_t mark;                                /**< Text endpoint assigned to the remembered star. */
  size_t literal_tests;                       /**< Cumulative literal comparisons after the event. */
} datamunge_algorithms_WildcardEvent;

/** @brief Whole-text restricted-glob match (C++ wildcard_match()).
 *  @param text Text bytes.  @param pattern Pattern bytes.
 *  @return Whether @p pattern accepts all of @p text. */
DATAMUNGE_C_API bool datamunge_algorithms_wildcard_match(datamunge_text text, datamunge_text pattern);

/** @brief Match with work counters (C++ wildcard_match_stats()).
 *  @param text Text bytes.  @param pattern Pattern bytes.
 *  @param out Receives the result and counters. */
DATAMUNGE_C_API void datamunge_algorithms_wildcard_match_stats(datamunge_text text, datamunge_text pattern,
                                                              datamunge_algorithms_WildcardMatchStats* out);

/** @brief Records every transition of the scan (C++ wildcard_match_trace()).
 *  @param text Text bytes.  @param pattern Pattern bytes.
 *  @param max_events Positive event budget.
 *  @param out Receives the events (release with datamunge_free(); NULL when there are none).
 *  @param count Receives the number of events.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a zero budget, DATAMUNGE_LENGTH_ERROR when
 *          the trace exceeds the budget, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wildcard_match_trace(datamunge_text text, datamunge_text pattern,
                                                                          size_t max_events,
                                                                          datamunge_algorithms_WildcardEvent** out,
                                                                          size_t* count);

/** @brief Prefix dynamic program (C++ wildcard_dp_table()): reachable[i (m + 1) + j] tells
 *         whether pattern[0, j) accepts text[0, i), for i <= n and j <= m (text-major).
 *  @param text Text bytes.  @param pattern Pattern bytes.
 *  @param max_cells Positive limit on (n + 1)(m + 1).
 *  @param out Receives the 0/1 grid (release with datamunge_free()).
 *  @param cells Receives (n + 1)(m + 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a zero budget, DATAMUNGE_LENGTH_ERROR for a
 *          grid over the budget, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wildcard_dp_table(datamunge_text text, datamunge_text pattern,
                                                                       size_t max_cells, unsigned char** out,
                                                                       size_t* cells);

/** @brief Plots the reachable prefix states and the final cell (C++ wildcard_dp_plot()).
 *  @param p Builder (normally an empty plot).
 *  @param text Text bytes.  @param pattern Pattern bytes.
 *  @param max_cells Positive grid limit.
 *  @return DATAMUNGE_OK, the errors of datamunge_algorithms_wildcard_dp_table(), a plot verb
 *          error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wildcard_dp_plot(datamunge_plot_PlotBuilder* p,
                                                                      datamunge_text text, datamunge_text pattern,
                                                                      size_t max_cells);

/** @brief Totals of one pattern over many texts (a row of C++ wildcard_summary()). */
typedef struct datamunge_algorithms_WildcardSummary {
  size_t evaluated;     /**< Texts matched. */
  size_t matches;       /**< Accepted texts. */
  size_t text_bytes;    /**< Total text bytes. */
  size_t steps;         /**< Total steps. */
  size_t literal_tests; /**< Total literal comparisons. */
  size_t retries;       /**< Total star retries. */
} datamunge_algorithms_WildcardSummary;

/** @brief Sums the match counters of one pattern over @p n texts.
 *  @param texts The texts.  @param n Their count.  @param pattern Pattern bytes.
 *  @param out Receives the totals (size_t arithmetic wraps as in C++). */
DATAMUNGE_C_API void datamunge_algorithms_wildcard_summary(const datamunge_text* texts, size_t n,
                                                          datamunge_text pattern,
                                                          datamunge_algorithms_WildcardSummary* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_WILDCARD_H */
