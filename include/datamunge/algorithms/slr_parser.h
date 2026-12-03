/** @file slr_parser.h
 *  @brief SLR(1) parser construction (augmented grammar, FIRST/FOLLOW fixed points, LR(0)
 *         automaton, ACTION/GOTO tables) and table-driven parsing with optional traces.
 *
 *  Symbols are byte strings. "$" (end marker) and "__START__" (augmented start) are reserved; the
 *  empty string denotes epsilon in FIRST sets. Every symbol-ordered output (FIRST/FOLLOW keys and
 *  members, ACTION keys) is in bytewise lexicographic order, shorter strings first on a common prefix.
 *
 *  C++: datamunge/algorithms/slr_parser.hpp wraps this API (datamunge::algorithms::SLRParser).
 *
 *  Reference: F. L. DeRemer (1971), Simple LR(k) grammars, Communications of the ACM 14(7), 453-460;
 *  A. V. Aho, M. S. Lam, R. Sethi and J. D. Ullman (2006), Compilers: Principles, Techniques, and
 *  Tools, 2nd ed., section 4.6.
 */
#ifndef DATAMUNGE_ALGORITHMS_SLR_PARSER_H
#define DATAMUNGE_ALGORITHMS_SLR_PARSER_H

#include <datamunge/algorithms/context_free_grammar.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Construction, parse and history policies (zero disables a policy). */
typedef struct datamunge_algorithms_SLROptions {
  size_t max_grammar_bytes;     /**< Production/start symbol bytes (default 1000000). */
  size_t max_states;            /**< Stored LR states (default 10000). */
  size_t max_items;             /**< Items of one closure and of all stored states (default 100000). */
  size_t max_table_entries;     /**< ACTION plus GOTO keys (default 1000000). */
  size_t max_construction_work; /**< Closure/rule/state visits (default 10000000). */
  size_t max_input_tokens;      /**< Tokens per parse (default 100000). */
  size_t max_actions;           /**< ACTION lookups per parse (default 1000000). */
  size_t max_history_values;    /**< Copied stack entries, string bytes and records (default 1000000). */
} datamunge_algorithms_SLROptions;

/** @brief The default policies.
 *  @return {1000000, 10000, 100000, 1000000, 10000000, 100000, 1000000, 1000000}. */
DATAMUNGE_C_INLINE datamunge_algorithms_SLROptions datamunge_algorithms_SLROptions_default(void) {
  datamunge_algorithms_SLROptions o = {1000000, 10000, 100000, 1000000, 10000000, 100000, 1000000, 1000000};
  return o;
}

/** @brief ACTION kinds (and the parse-only reject). */
typedef enum datamunge_algorithms_SLRActionKind {
  DATAMUNGE_ALGORITHMS_SLR_SHIFT = 0,  /**< Consume the token and push a state. */
  DATAMUNGE_ALGORITHMS_SLR_REDUCE = 1, /**< Pop a right-hand side and push the GOTO state. */
  DATAMUNGE_ALGORITHMS_SLR_ACCEPT = 2, /**< Complete augmented start at the end marker. */
  DATAMUNGE_ALGORITHMS_SLR_REJECT = 3  /**< No ACTION entry (parse records only). */
} datamunge_algorithms_SLRActionKind;

/** @brief An SLR(1) parser (opaque). */
typedef struct datamunge_algorithms_SLRParser datamunge_algorithms_SLRParser;

/** @brief One LR(0) item. */
typedef struct datamunge_algorithms_SLRItemRecord {
  int production; /**< Augmented production index (0 is the synthetic start). */
  int dot;        /**< Recognized right-hand prefix length. */
} datamunge_algorithms_SLRItemRecord;

/** @brief One ACTION entry. */
typedef struct datamunge_algorithms_SLRActionRecord {
  int state;                                /**< Source state. */
  datamunge_text terminal;                  /**< Lookahead (borrowed from the parser). */
  datamunge_algorithms_SLRActionKind action; /**< Shift, reduce or accept. */
  int value;                                /**< Shift state or reduction production (0 for accept). */
} datamunge_algorithms_SLRActionRecord;

/** @brief Symbol-keyed sets: key k has members [offsets[k], offsets[k + 1]). */
typedef struct datamunge_algorithms_SLRSymbolSets {
  size_t count;           /**< Number of keys. */
  datamunge_text* keys;   /**< Keys in symbol order (borrowed texts). */
  size_t* offsets;        /**< count + 1 offsets into members. */
  datamunge_text* members; /**< Members in symbol order (borrowed texts; "" is epsilon). */
} datamunge_algorithms_SLRSymbolSets;

/** @brief Construction snapshot. Texts borrow the parser's storage (valid while it lives); release
 *  the arrays with datamunge_algorithms_SLRConstruction_free(). */
typedef struct datamunge_algorithms_SLRConstruction {
  datamunge_algorithms_Production* productions; /**< Augmented productions in order. */
  size_t production_count;                      /**< Number of productions. */
  datamunge_text* rhs_storage;                  /**< Right-hand symbol views (owned array). */
  datamunge_algorithms_SLRSymbolSets first;     /**< FIRST of every symbol. */
  datamunge_algorithms_SLRSymbolSets follow;    /**< FOLLOW of every nonterminal (incl. the start). */
  size_t state_count;                           /**< Stored LR states. */
  size_t* state_offsets;                        /**< state_count + 1 offsets into items. */
  datamunge_algorithms_SLRItemRecord* items;    /**< Items of each state in (production, dot) order. */
  datamunge_algorithms_SLRActionRecord* actions; /**< ACTION table in (state, terminal) order. */
  size_t action_count;                           /**< Number of ACTION entries. */
  size_t conflicts;                              /**< Different-action insertion attempts. */
  size_t selected_work;                          /**< Construction visit count. */
} datamunge_algorithms_SLRConstruction;

/** @brief One parse action. */
typedef struct datamunge_algorithms_SLRParseStep {
  size_t input_offset;                      /**< Consumed tokens after the action. */
  datamunge_text lookahead;                 /**< Token looked up (borrows the caller's token, or a static "$"). */
  datamunge_algorithms_SLRActionKind action; /**< Kind. */
  int value;                                /**< Shift state or reduction index, else 0. */
  size_t stack_offset;                      /**< First entry of the stack snapshot in the run's @c stacks. */
  size_t stack_size;                        /**< Stack depth after the action. */
} datamunge_algorithms_SLRParseStep;

/** @brief Parse result. Release the arrays with datamunge_algorithms_SLRParseRun_free(). */
typedef struct datamunge_algorithms_SLRParseRun {
  bool accepted;    /**< Accept reached after all tokens. */
  size_t consumed;  /**< Shifted tokens. */
  size_t actions;   /**< ACTION lookups including accept/reject. */
  int* depths;      /**< Initial depth plus each shift/reduce post-depth (trace only). */
  size_t depth_count; /**< Number of depths. */
  datamunge_algorithms_SLRParseStep* steps; /**< Actions in order (trace only). */
  size_t step_count;                        /**< Number of steps. */
  int* stacks;                              /**< Stack snapshots of all steps. */
  size_t stacks_size;                       /**< Number of snapshot entries. */
} datamunge_algorithms_SLRParseRun;

/** @brief Builds the SLR(1) parser of the grammar.
 *  @param productions Productions (in order).
 *  @param count Number of productions.
 *  @param start Start symbol.
 *  @param options Policies.
 *  @param[out] out The parser (release with datamunge_algorithms_SLRParser_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SLR: reserved/empty grammar symbol",
 *          "SLR: undefined start"); DATAMUNGE_LENGTH_ERROR ("SLR: grammar capacity", "SLR: grammar bytes",
 *          "SLR: production indices", "SLR: dot index", "SLR: construction work", "SLR: closure items",
 *          "SLR: states/items", "SLR: stored items", "SLR: table"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_SLRParser_create(const datamunge_algorithms_Production* productions,
                                                                       size_t count, datamunge_text start,
                                                                       const datamunge_algorithms_SLROptions* options,
                                                                       datamunge_algorithms_SLRParser** out);

/** @brief An independent copy of @p parser.
 *  @param parser The parser.
 *  @param[out] out The copy.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_SLRParser_clone(const datamunge_algorithms_SLRParser* parser,
                                                                      datamunge_algorithms_SLRParser** out);

/** @brief Releases a parser (NULL is ignored).
 *  @param parser The parser. */
DATAMUNGE_C_API void datamunge_algorithms_SLRParser_free(datamunge_algorithms_SLRParser* parser);

/** @brief Whether the table has no conflicts.
 *  @param parser The parser.
 *  @return True for an SLR(1) grammar. */
DATAMUNGE_C_API bool datamunge_algorithms_SLRParser_is_slr(const datamunge_algorithms_SLRParser* parser);

/** @brief Number of LR states.
 *  @param parser The parser.
 *  @return The state count. */
DATAMUNGE_C_API size_t datamunge_algorithms_SLRParser_state_count(const datamunge_algorithms_SLRParser* parser);

/** @brief Parses @p tokens (a token equal to "$" rejects immediately with no actions).
 *  @param parser The parser.
 *  @param tokens Tokens.
 *  @param count Number of tokens.
 *  @param capture Whether to record depths and steps.
 *  @param[out] out The run; untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_LOGIC_ERROR ("SLR: conflicted table", "SLR: reduction stack",
 *          "SLR: missing goto"); DATAMUNGE_LENGTH_ERROR ("SLR: input tokens", "SLR: parse actions",
 *          "SLR: history capacity", "SLR: history", "SLR: depth index"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_SLRParser_parse(const datamunge_algorithms_SLRParser* parser,
                                                                      const datamunge_text* tokens, size_t count,
                                                                      bool capture, datamunge_algorithms_SLRParseRun* out);

/** @brief Releases a run's arrays and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SLRParseRun_free(datamunge_algorithms_SLRParseRun* run);

/** @brief Snapshot of the construction.
 *  @param parser The parser.
 *  @param[out] out The snapshot (texts borrow @p parser).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_SLRParser_inspection(const datamunge_algorithms_SLRParser* parser,
                                                                           datamunge_algorithms_SLRConstruction* out);

/** @brief Releases a snapshot's arrays and zeroes it (NULL is ignored).
 *  @param construction The snapshot. */
DATAMUNGE_C_API void datamunge_algorithms_SLRConstruction_free(datamunge_algorithms_SLRConstruction* construction);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SLR_PARSER_H */
