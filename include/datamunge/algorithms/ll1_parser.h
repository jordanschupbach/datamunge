/** @file ll1_parser.h
 *  @brief LL(1) predictive parsing: fixed-point FIRST/FOLLOW sets, the earliest-rule predictive
 *         table with its conflicts, and a table-driven stack parser with an optional trace.
 *
 *  Symbols are byte strings (datamunge_text) ordered like std::string (bytewise, then by length).
 *  The empty string is the epsilon FIRST marker and "$" the end marker; neither may appear as a
 *  grammar or input symbol. Every text this API returns is a view into the caller's productions,
 *  start symbol or tokens, or into static storage for the two markers.
 *
 *  C++: datamunge/algorithms/ll1_parser.hpp wraps this API (datamunge::algorithms::LL1Parser).
 */
#ifndef DATAMUNGE_ALGORITHMS_LL1_PARSER_H
#define DATAMUNGE_ALGORITHMS_LL1_PARSER_H

#include <datamunge/algorithms/context_free_grammar.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Parse outcome (C++ LL1ParseStatus). */
typedef enum datamunge_algorithms_LL1ParseStatus {
  DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_ACCEPTED = 0,          /**< Complete input accepted. */
  DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_NO_ENTRY = 1,          /**< No table entry. */
  DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_TERMINAL_MISMATCH = 2, /**< Terminal top differs from lookahead. */
  DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_EXTRA_INPUT = 3,       /**< End marker reached with input left. */
  DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_STEP_LIMIT = 4         /**< Action budget exhausted. */
} datamunge_algorithms_LL1ParseStatus;

/** @brief Parser action (C++ LL1ParseAction). */
typedef enum datamunge_algorithms_LL1ParseAction {
  DATAMUNGE_ALGORITHMS_LL1PARSEACTION_EXPAND = 0, /**< Production expansion. */
  DATAMUNGE_ALGORITHMS_LL1PARSEACTION_MATCH = 1,  /**< Terminal consumed. */
  DATAMUNGE_ALGORITHMS_LL1PARSEACTION_ACCEPT = 2, /**< Acceptance. */
  DATAMUNGE_ALGORITHMS_LL1PARSEACTION_REJECT = 3  /**< Rejection. */
} datamunge_algorithms_LL1ParseAction;

/** @brief Construction counters (C++ LL1BuildWork). */
typedef struct datamunge_algorithms_LL1BuildWork {
  size_t first_passes;      /**< FIRST fixed-point passes, including the final no-change pass. */
  size_t follow_passes;     /**< FOLLOW fixed-point passes, including the final no-change pass. */
  size_t first_insertions;  /**< New FIRST members, including terminal self-members. */
  size_t follow_insertions; /**< New FOLLOW members, including the start end-marker seed. */
  size_t table_attempts;    /**< Production-to-cell insertion attempts. */
  size_t conflicts;         /**< Attempts meeting another retained production. */
} datamunge_algorithms_LL1BuildWork;

/** @brief Symbol role in a build. */
typedef enum datamunge_algorithms_LL1SymbolKind {
  DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_MARKER = 0,     /**< Epsilon ("") or end marker ("$"). */
  DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_TERMINAL = 1,   /**< Right-hand-only symbol. */
  DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_NONTERMINAL = 2 /**< Defined left-hand symbol. */
} datamunge_algorithms_LL1SymbolKind;

/** @brief One retained table cell (symbol ids). */
typedef struct datamunge_algorithms_LL1TableEntry {
  size_t nonterminal; /**< Row symbol id. */
  size_t lookahead;   /**< Column symbol id (terminal or "$"). */
  int production;     /**< Earliest production index. */
} datamunge_algorithms_LL1TableEntry;

/** @brief One conflicting insertion attempt (symbol ids; C++ LL1Conflict). */
typedef struct datamunge_algorithms_LL1Conflict {
  size_t nonterminal; /**< Row symbol id. */
  size_t lookahead;   /**< Column symbol id. */
  int retained;       /**< Production kept in the cell. */
  int incoming;       /**< Later distinct production attempted. */
} datamunge_algorithms_LL1Conflict;

/** @brief FIRST/FOLLOW sets, table and conflicts. Symbol ids index @c symbols (sorted). Set
 *  members of symbol s are ids [offsets[s], offsets[s + 1]), ascending. Release with
 *  datamunge_algorithms_LL1Build_free(). */
typedef struct datamunge_algorithms_LL1Build {
  datamunge_text* symbols;  /**< Sorted distinct symbols, including "" and "$". */
  int* kinds;               /**< datamunge_algorithms_LL1SymbolKind per symbol. */
  size_t symbol_count;      /**< Number of symbols. */
  size_t* first_offsets;    /**< symbol_count + 1 offsets (markers have empty FIRST). */
  size_t* first;            /**< FIRST members. */
  size_t* follow_offsets;   /**< symbol_count + 1 offsets (only nonterminals have FOLLOW). */
  size_t* follow;           /**< FOLLOW members. */
  datamunge_algorithms_LL1TableEntry* table; /**< Cells ordered by (nonterminal, lookahead). */
  size_t table_count;                        /**< Number of cells. */
  datamunge_algorithms_LL1Conflict* conflicts; /**< Conflicts in attempt order. */
  size_t conflict_count;                       /**< Number of conflicts. */
  datamunge_algorithms_LL1BuildWork work;      /**< Counters. */
} datamunge_algorithms_LL1Build;

/** @brief Builds FIRST, FOLLOW and the predictive table of a grammar.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LL1 defined nonempty start required",
 *          "LL1 reserved/empty lhs", "LL1 epsilon must be empty rhs; reserved end marker");
 *          DATAMUNGE_LENGTH_ERROR ("LL1 production index geometry", "LL1 count geometry");
 *          DATAMUNGE_NO_MEMORY. @p out is zeroed on failure. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ll1_build(const datamunge_algorithms_Production* productions,
                                                                size_t count, datamunge_text start,
                                                                datamunge_algorithms_LL1Build* out);

/** @brief Releases a build (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_LL1Build_free(datamunge_algorithms_LL1Build* build);

/** @brief A table cell by symbol text, for parsing. */
typedef struct datamunge_algorithms_LL1TextEntry {
  datamunge_text nonterminal; /**< Row symbol. */
  datamunge_text lookahead;   /**< Column symbol. */
  int production;             /**< Production index. */
} datamunge_algorithms_LL1TextEntry;

/** @brief Parse counters (C++ LL1ParseAnalysis). */
typedef struct datamunge_algorithms_LL1ParseAnalysis {
  bool accepted;                              /**< Complete acceptance. */
  datamunge_algorithms_LL1ParseStatus status; /**< Outcome. */
  size_t steps;                               /**< Actions performed, including the final one. */
  size_t consumed;                            /**< Tokens consumed. */
  size_t maximum_stack;                       /**< Largest stack, including the end marker. */
  size_t remaining_stack;                     /**< Stack size on stop. */
} datamunge_algorithms_LL1ParseAnalysis;

/** @brief One parser action; its stacks are ranges of the trace's @c stacks array (bottom to top). */
typedef struct datamunge_algorithms_LL1ParseEvent {
  size_t step;                                /**< Zero-based action index. */
  size_t input_offset;                        /**< Input offset before the action. */
  datamunge_text top;                         /**< Stack top before the action. */
  datamunge_text lookahead;                   /**< Current token or "$". */
  datamunge_algorithms_LL1ParseAction action; /**< Decision. */
  int production;                             /**< Expanded production, else -1. */
  size_t before_offset;                       /**< Stack before: first index in @c stacks. */
  size_t before_count;                        /**< Its size. */
  size_t after_offset;                        /**< Stack after: first index in @c stacks. */
  size_t after_count;                         /**< Its size. */
} datamunge_algorithms_LL1ParseEvent;

/** @brief Parse result; trace arrays are filled only when tracing. Release with
 *  datamunge_algorithms_LL1ParseTrace_free(). */
typedef struct datamunge_algorithms_LL1ParseTrace {
  datamunge_algorithms_LL1ParseAnalysis analysis; /**< Outcome and counters. */
  datamunge_text initial_stack[2];                /**< Trace: "$" and the start symbol. */
  datamunge_algorithms_LL1ParseEvent* events;     /**< Trace: actions in order. */
  size_t event_count;                             /**< Trace: number of actions. */
  datamunge_text* stacks;                         /**< Trace: every recorded stack symbol. */
  size_t stack_count;                             /**< Trace: their number. */
  size_t captured_entries;                        /**< Trace: admitted capture units. */
} datamunge_algorithms_LL1ParseTrace;

/** @brief Runs the predictive parser over @p tokens.
 *  @param productions The grammar.  @param count Production count.  @param start Start symbol.
 *  @param nonterminals Sorted distinct nonterminals.  @param nonterminal_count Their number.
 *  @param table Table cells sorted by (nonterminal, lookahead).  @param table_count Their number.
 *  @param conflict_count Nonzero refuses to parse.  @param tokens Input symbols.
 *  @param token_count Their number.  @param max_steps Action budget.  @param trace Nonzero records
 *  the history.  @param max_entries Trace quota (zero disables).  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_LOGIC_ERROR ("LL1 parsing refuses conflicting table", or
 *          "LL1 tracing ..." when tracing); DATAMUNGE_LENGTH_ERROR ("LL1 input/action geometry",
 *          "LL1 actual capture quota", "LL1 actual stack geometry", "LL1 count geometry");
 *          DATAMUNGE_INVALID_ARGUMENT ("LL1 reserved/empty input token"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ll1_parse(
    const datamunge_algorithms_Production* productions, size_t count, datamunge_text start,
    const datamunge_text* nonterminals, size_t nonterminal_count, const datamunge_algorithms_LL1TextEntry* table,
    size_t table_count, size_t conflict_count, const datamunge_text* tokens, size_t token_count,
    size_t max_steps, int trace, size_t max_entries, datamunge_algorithms_LL1ParseTrace* out);

/** @brief Releases a parse result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_LL1ParseTrace_free(datamunge_algorithms_LL1ParseTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LL1_PARSER_H */
