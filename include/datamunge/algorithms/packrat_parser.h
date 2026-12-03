/** @file packrat_parser.h
 *  @brief Memoizing packrat recognizer for parsing expression grammars (PEG), with work counters,
 *  depth/work/history quotas and chronological event traces.
 *
 *  A grammar is compiled from flat nodes: each node names an operator, carries text (literal bytes
 *  or a referenced rule name) and its children as a contiguous index range of the node array.
 *  Rules are kept in byte-lexicographic name order (std::map order); trace rule ids index that order.
 *
 *  C++: datamunge/algorithms/packrat_parser.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_PACKRAT_PARSER_H
#define DATAMUNGE_ALGORITHMS_PACKRAT_PARSER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief PEG operators (same values as C++ PegOp). */
typedef enum datamunge_algorithms_PegOp {
  DATAMUNGE_ALGORITHMS_PEG_LITERAL = 0, /**< Literal bytes (empty allowed). */
  DATAMUNGE_ALGORITHMS_PEG_REF = 1,     /**< Named rule call. */
  DATAMUNGE_ALGORITHMS_PEG_SEQ = 2,     /**< All children in order. */
  DATAMUNGE_ALGORITHMS_PEG_CHOICE = 3,  /**< First successful child. */
  DATAMUNGE_ALGORITHMS_PEG_STAR = 4,    /**< Zero or more (stops without progress). */
  DATAMUNGE_ALGORITHMS_PEG_PLUS = 5,    /**< One or more. */
  DATAMUNGE_ALGORITHMS_PEG_OPT = 6,     /**< Optional. */
  DATAMUNGE_ALGORITHMS_PEG_AND = 7,     /**< Positive lookahead. */
  DATAMUNGE_ALGORITHMS_PEG_NOT = 8      /**< Negative lookahead. */
} datamunge_algorithms_PegOp;

/** @brief One grammar node (input to compilation; any int op is accepted and validated). */
typedef struct datamunge_algorithms_PegNode {
  int op;             /**< A datamunge_algorithms_PegOp value. */
  datamunge_text text; /**< Literal bytes or referenced rule name. */
  size_t first_child; /**< Index of the first child in the node array. */
  size_t child_count; /**< Number of contiguous children. */
} datamunge_algorithms_PegNode;

/** @brief One named rule (input to compilation). */
typedef struct datamunge_algorithms_PegRule {
  datamunge_text name; /**< Rule name. */
  size_t root;         /**< Root node index. */
} datamunge_algorithms_PegRule;

/** @brief Input, grammar, work, depth and history policies (zero disables). */
typedef struct datamunge_algorithms_PackratOptions {
  size_t max_input_bytes;            /**< Input bytes (default 1000000). */
  size_t max_grammar_nodes;          /**< Grammar nodes (default 1000000). */
  size_t max_rule_evaluations;       /**< Rule bodies evaluated (default 1000000). */
  size_t max_expression_evaluations; /**< Expression visits (default 5000000). */
  size_t max_recursion_depth;        /**< Combined frame depth (default 512). */
  size_t max_trace_entries;          /**< Captured input/event/memo units (default 1000000). */
} datamunge_algorithms_PackratOptions;

/** @brief Decision and work of the last parse (filled even when the parse fails with an error). */
typedef struct datamunge_algorithms_PackratRun {
  bool accepted;                 /**< The start rule matched the whole input. */
  bool matched_prefix;           /**< The start rule matched some prefix. */
  size_t end;                    /**< Matched prefix end. */
  bool completed;                /**< The operation returned normally. */
  size_t rule_evaluations;       /**< Rule bodies evaluated (memo hits excluded). */
  size_t memo_hits;              /**< Results served from the memo. */
  size_t expression_evaluations; /**< Expression visits. */
  size_t max_depth;              /**< Frame depth high-water mark. */
} datamunge_algorithms_PackratRun;

/** @brief Event kinds (same values as C++ PackratEventKind). */
typedef enum datamunge_algorithms_PackratEventKind {
  DATAMUNGE_ALGORITHMS_PACKRAT_RULE_ENTER = 0,        /**< Before a new rule body. */
  DATAMUNGE_ALGORITHMS_PACKRAT_RULE_EXIT = 1,         /**< After storing a rule result. */
  DATAMUNGE_ALGORITHMS_PACKRAT_MEMO_HIT = 2,          /**< Result reused from the memo. */
  DATAMUNGE_ALGORITHMS_PACKRAT_EXPRESSION_RESULT = 3, /**< Expression return (postorder). */
  DATAMUNGE_ALGORITHMS_PACKRAT_CHOICE_TRY = 4,        /**< Before trying an alternative. */
  DATAMUNGE_ALGORITHMS_PACKRAT_CHOICE_ACCEPT = 5      /**< First successful alternative. */
} datamunge_algorithms_PackratEventKind;

/** @brief One trace event. */
typedef struct datamunge_algorithms_PackratEvent {
  datamunge_algorithms_PackratEventKind kind; /**< Emission site. */
  size_t rule;                                /**< Rule id (sorted order). */
  datamunge_algorithms_PegOp op;              /**< Expression kind (Ref for rule events). */
  size_t position;                            /**< Start position. */
  bool matched;                               /**< Result flag. */
  size_t end;                                 /**< Successful end. */
  size_t alternative;                         /**< Choice child index. */
  size_t expression;                          /**< One-based expression-visit id (0 for rule events). */
  size_t depth;                               /**< Frame depth at emission. */
} datamunge_algorithms_PackratEvent;

/** @brief One final memo entry. */
typedef struct datamunge_algorithms_PackratMemoRecord {
  size_t rule;     /**< Rule id. */
  size_t position; /**< Start position. */
  bool matched;    /**< Memoized result. */
  size_t end;      /**< Successful end. */
} datamunge_algorithms_PackratMemoRecord;

/** @brief Events and final memo of one parse. Release with datamunge_algorithms_PackratTrace_free(). */
typedef struct datamunge_algorithms_PackratTrace {
  datamunge_algorithms_PackratEvent* events;    /**< Chronological events. */
  size_t events_size;                           /**< Number of events. */
  datamunge_algorithms_PackratMemoRecord* memo; /**< Memo entries in (rule, position) order. */
  size_t memo_size;                             /**< Number of entries. */
  size_t captured_entries;                      /**< N + 3 + each event/memo (1 + rule-name bytes). */
} datamunge_algorithms_PackratTrace;

/** @brief An opaque validated grammar. */
typedef struct datamunge_algorithms_PackratGrammar datamunge_algorithms_PackratGrammar;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_PackratOptions datamunge_algorithms_PackratOptions_default(void) {
  datamunge_algorithms_PackratOptions o;
  o.max_input_bytes = 1000000;
  o.max_grammar_nodes = 1000000;
  o.max_rule_evaluations = 1000000;
  o.max_expression_evaluations = 5000000;
  o.max_recursion_depth = 512;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Validates and copies a grammar. Nodes are visited in the C++ constructor's order
 *  (rules in name order pushed on a stack, children pushed in order).
 *  @param rules Rules with distinct names (any order).  @param rule_count Count.
 *  @param nodes Nodes.  @param node_count Count.  @param start Start rule name.  @param options Policies.
 *  @param out Receives the grammar; release with datamunge_algorithms_PackratGrammar_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("PEG: ..."); DATAMUNGE_OUT_OF_RANGE for a node index
 *          outside the array; DATAMUNGE_LENGTH_ERROR ("PEG: actual work quota/count geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_PackratGrammar_create(
    const datamunge_algorithms_PegRule* rules, size_t rule_count, const datamunge_algorithms_PegNode* nodes,
    size_t node_count, datamunge_text start, datamunge_algorithms_PackratOptions options,
    datamunge_algorithms_PackratGrammar** out);

/** @brief Releases a grammar (NULL is accepted).  @param grammar The grammar. */
DATAMUNGE_C_API void datamunge_algorithms_PackratGrammar_free(datamunge_algorithms_PackratGrammar* grammar);

/** @brief Name of rule @p id in sorted order.
 *  @param grammar The grammar.  @param id Rule id below the rule count.  @return The name (owned by the grammar). */
DATAMUNGE_C_API datamunge_text datamunge_algorithms_PackratGrammar_rule_name(const datamunge_algorithms_PackratGrammar* grammar,
                                                                             size_t id);

/** @brief Recognizes @p input from the start rule.
 *  @param grammar The grammar.  @param input Bytes.
 *  @param run Receives the decision and work (also on error, with completed = false).
 *  @param trace NULL, or receives the events and memo (release with datamunge_algorithms_PackratTrace_free();
 *               left empty on error).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("PEG: active-key left recursion unsupported");
 *          DATAMUNGE_LENGTH_ERROR for quotas; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_packrat_parse(const datamunge_algorithms_PackratGrammar* grammar,
                                                                    datamunge_text input,
                                                                    datamunge_algorithms_PackratRun* run,
                                                                    datamunge_algorithms_PackratTrace* trace);

/** @brief Releases a trace (NULL is accepted).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PackratTrace_free(datamunge_algorithms_PackratTrace* trace);

/** @brief The balanced fixture a^n b^n.
 *  @param n Half length.  @param max_bytes Cap on 2n (zero disables).
 *  @param out Receives the NUL-terminated string, released with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("PEG fixture: complete2n byte quota"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_packrat_balanced_input(size_t n, size_t max_bytes, char** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PACKRAT_PARSER_H */
