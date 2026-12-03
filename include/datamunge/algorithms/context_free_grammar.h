/** @file context_free_grammar.h
 *  @brief Symbol classification for a context-free grammar given as productions over string symbols.
 *
 *  C++: datamunge/algorithms/context_free_grammar.hpp wraps this API (the member functions of
 *  datamunge::algorithms::ContextFreeGrammar).
 *
 *  A symbol is a nonterminal exactly when it is the left-hand side of some production, and a terminal
 *  otherwise. Symbol sets are returned sorted bytewise (as unsigned bytes, shorter prefix first) without
 *  duplicates; the returned views borrow the caller's production strings.
 *
 *  Reference: J. E. Hopcroft, R. Motwani and J. D. Ullman (2006), Introduction to Automata Theory,
 *  Languages, and Computation, 3rd ed., Addison-Wesley, chapter 5.
 */
#ifndef DATAMUNGE_ALGORITHMS_CONTEXT_FREE_GRAMMAR_H
#define DATAMUNGE_ALGORITHMS_CONTEXT_FREE_GRAMMAR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One rule lhs -> rhs (rhs_count 0 is the empty production). */
typedef struct datamunge_algorithms_Production {
  datamunge_text lhs;        /**< Left-hand nonterminal. */
  const datamunge_text* rhs; /**< Right-hand symbols (may be NULL when rhs_count is 0). */
  size_t rhs_count;          /**< Number of right-hand symbols. */
} datamunge_algorithms_Production;

/** @brief Sorted distinct left-hand sides.
 *  @param productions Productions.
 *  @param count Number of productions.
 *  @param out Receives borrowed views (library-allocated array, release with datamunge_free()).
 *  @param out_count Receives the number of symbols.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cfg_nonterminals(const datamunge_algorithms_Production* productions,
                                                                       size_t count, datamunge_text** out,
                                                                       size_t* out_count);

/** @brief Whether @p symbol is the left-hand side of some production.
 *  @param productions Productions.
 *  @param count Number of productions.
 *  @param symbol Symbol.
 *  @return True for a nonterminal. */
DATAMUNGE_C_API bool datamunge_algorithms_cfg_is_nonterminal(const datamunge_algorithms_Production* productions,
                                                             size_t count, datamunge_text symbol);

/** @brief Sorted distinct right-hand symbols that are not nonterminals.
 *  @param productions Productions.
 *  @param count Number of productions.
 *  @param out Receives borrowed views (library-allocated array, release with datamunge_free()).
 *  @param out_count Receives the number of symbols.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cfg_terminals(const datamunge_algorithms_Production* productions,
                                                                    size_t count, datamunge_text** out,
                                                                    size_t* out_count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CONTEXT_FREE_GRAMMAR_H */
