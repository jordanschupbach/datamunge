/** @file earley_parser.h
 *  @brief Earley recognition over string-symbol grammars: indexed closure handling nullable
 *         completions in both arrival orders, work counts and a chart trace with first causes.
 *
 *  C++: datamunge/algorithms/earley_parser.hpp wraps this API
 *  (datamunge::algorithms::earley_trace_base_entries, earley_recognize_work, earley_recognize,
 *  earley_chart_sizes, earley_trace). earley_item_text() stays C++ (std::format debug quoting).
 *
 *  Productions use datamunge_algorithms_Production from context_free_grammar.h; nonterminals are
 *  the left-hand sides, and symbols and tokens compare as byte strings.
 */
#ifndef DATAMUNGE_ALGORITHMS_EARLEY_PARSER_H
#define DATAMUNGE_ALGORITHMS_EARLEY_PARSER_H

#include <datamunge/algorithms/context_free_grammar.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Sentinel for an absent column or index. */
#define DATAMUNGE_ALGORITHMS_EARLEY_NO_ITEM SIZE_MAX

/** @brief A dotted production with its origin column. */
typedef struct datamunge_algorithms_EarleyItem {
  int prod;   /**< Production index. */
  int dot;    /**< Matched right-hand symbols. */
  int origin; /**< Column where the match began. */
} datamunge_algorithms_EarleyItem;

/** @brief A chart reference (column, insertion ordinal). */
typedef struct datamunge_algorithms_EarleyLocation {
  size_t column; /**< Column, or DATAMUNGE_ALGORITHMS_EARLEY_NO_ITEM. */
  size_t index;  /**< Ordinal, or DATAMUNGE_ALGORITHMS_EARLEY_NO_ITEM. */
} datamunge_algorithms_EarleyLocation;

/** @brief The operation that first inserted an item. */
typedef enum datamunge_algorithms_EarleyAction {
  DATAMUNGE_ALGORITHMS_EARLEY_SEED = 0,     /**< Start-production seed. */
  DATAMUNGE_ALGORITHMS_EARLEY_PREDICT = 1,  /**< Prediction. */
  DATAMUNGE_ALGORITHMS_EARLEY_SCAN = 2,     /**< Scan. */
  DATAMUNGE_ALGORITHMS_EARLEY_COMPLETE = 3  /**< Completion. */
} datamunge_algorithms_EarleyAction;

/** @brief First cause of an item. */
typedef struct datamunge_algorithms_EarleyReason {
  datamunge_algorithms_EarleyAction action;  /**< Operation. */
  datamunge_algorithms_EarleyLocation first;  /**< Predecessor / waiter (absent for a seed). */
  datamunge_algorithms_EarleyLocation second; /**< Completed item of a completion, else absent. */
} datamunge_algorithms_EarleyReason;

/** @brief Logical work counts. */
typedef struct datamunge_algorithms_EarleyWork {
  uint64_t items_processed;       /**< Items popped. */
  uint64_t prediction_batches;    /**< Distinct (column, nonterminal) predictions. */
  uint64_t predicted_productions; /**< Productions attempted by predictions. */
  uint64_t scan_checks;           /**< Terminal-expecting items. */
  uint64_t scan_matches;          /**< Matching token checks. */
  uint64_t completed_spans;       /**< Distinct completed spans. */
  uint64_t completion_joins;      /**< Waiter/span pairs attempted. */
  uint64_t nullable_joins;        /**< Late joins with zero-width spans. */
  uint64_t insert_attempts;       /**< Insertion attempts. */
  uint64_t duplicate_items;       /**< Attempts whose item existed. */
  uint64_t unique_items;          /**< New items. */
} datamunge_algorithms_EarleyWork;

/** @brief Verdict, column sizes and work. Release with datamunge_algorithms_EarleyResult_free(). */
typedef struct datamunge_algorithms_EarleyResult {
  bool accepted;                        /**< Whether the start symbol spans the input. */
  int* chart_sizes;                     /**< Items per column (column_count entries). */
  size_t column_count;                  /**< token_count + 1. */
  datamunge_algorithms_EarleyWork work; /**< Work counts. */
} datamunge_algorithms_EarleyResult;

/** @brief Chart and first causes; column k holds `items[offsets[k], offsets[k+1])`.
 *  Release with datamunge_algorithms_EarleyTrace_free(). */
typedef struct datamunge_algorithms_EarleyTrace {
  size_t column_count;                       /**< token_count + 1. */
  size_t* offsets;                           /**< column_count + 1 offsets. */
  datamunge_algorithms_EarleyItem* items;    /**< Items in column/insertion order. */
  datamunge_algorithms_EarleyReason* reasons; /**< First causes, parallel to items. */
  bool accepted;                             /**< Verdict. */
  datamunge_algorithms_EarleyWork work;      /**< Work counts. */
  size_t captured_entries;                   /**< Base entries + 2 per item. */
} datamunge_algorithms_EarleyTrace;

/** @brief Releases @p r's array and zeroes it (NULL is allowed).  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_EarleyResult_free(datamunge_algorithms_EarleyResult* r);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed).  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_EarleyTrace_free(datamunge_algorithms_EarleyTrace* t);

/** @brief 2*token_count + productions + total RHS symbols + 2, checked.
 *  @param productions Productions.
 *  @param count Number of productions.
 *  @param token_count Number of tokens.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Earley input or production indices exceed int",
 *          "Earley dot exceeds int", "Earley capture arithmetic overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_earley_trace_base_entries(
    const datamunge_algorithms_Production* productions, size_t count, size_t token_count, size_t* out);

/** @brief Recognizes @p tokens.
 *  @param productions Productions.
 *  @param count Number of productions.
 *  @param start Start nonterminal (no item is seeded when it is not a left-hand side).
 *  @param tokens Tokens.
 *  @param token_count Number of tokens.
 *  @param out Receives the result; release with datamunge_algorithms_EarleyResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR (index limits, "Earley column exceeds int item
 *          count", "Earley work counter overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_earley_recognize_work(
    const datamunge_algorithms_Production* productions, size_t count, datamunge_text start,
    const datamunge_text* tokens, size_t token_count, datamunge_algorithms_EarleyResult* out);

/** @brief As datamunge_algorithms_earley_recognize_work(), recording the chart and first causes.
 *  @param productions Productions.
 *  @param count Number of productions.
 *  @param start Start nonterminal.
 *  @param tokens Tokens.
 *  @param token_count Number of tokens.
 *  @param max_entries Capture cap (0 disables).
 *  @param out Receives the trace; release with datamunge_algorithms_EarleyTrace_free().
 *  @return As the recognizer; DATAMUNGE_LENGTH_ERROR ("Earley base capture cap exceeded",
 *          "Earley unique-item capture cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_earley_trace(const datamunge_algorithms_Production* productions,
                                                                  size_t count, datamunge_text start,
                                                                  const datamunge_text* tokens, size_t token_count,
                                                                  size_t max_entries,
                                                                  datamunge_algorithms_EarleyTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_EARLEY_PARSER_H */
