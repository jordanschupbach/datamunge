/** @file knuth_bendix.h
 *  @brief Strict-shortlex Knuth-Bendix completion of string rewriting systems and rewrite capture.
 *
 *  Words are byte strings; shortlex compares lengths first, then bytes as unsigned char.
 *
 *  C++: datamunge/algorithms/knuth_bendix.hpp wraps this API (datamunge::algorithms::knuth_bendix,
 *  kb_normal_form, kb_rewrite_trace).
 *
 *  Reference: D. E. Knuth and P. B. Bendix (1970), Simple word problems in universal algebras,
 *  Computational Problems in Abstract Algebra, 263-297.
 */
#ifndef DATAMUNGE_ALGORITHMS_KNUTH_BENDIX_H
#define DATAMUNGE_ALGORITHMS_KNUTH_BENDIX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Oriented rule lhs -> rhs (also used for unoriented input equations). */
typedef struct datamunge_algorithms_RewriteRule {
  datamunge_text lhs; /**< Pattern (library-owned in outputs). */
  datamunge_text rhs; /**< Replacement (library-owned in outputs). */
} datamunge_algorithms_RewriteRule;

/** @brief Completion result. Release with datamunge_algorithms_KnuthBendixResult_free(). */
typedef struct datamunge_algorithms_KnuthBendixResult {
  datamunge_algorithms_RewriteRule* rules; /**< Oriented rules in producer order. */
  size_t rule_count;                       /**< Number of rules. */
  bool complete;                           /**< True after a complete no-new-rule critical-pair scan. */
} datamunge_algorithms_KnuthBendixResult;

/** @brief One replacement. */
typedef struct datamunge_algorithms_KBRewriteStep {
  size_t rule_index;     /**< First applicable rule in supplied order. */
  size_t position;       /**< Leftmost occurrence of its lhs. */
  datamunge_text before; /**< Word before (library-owned). */
  datamunge_text after;  /**< Word after (library-owned). */
} datamunge_algorithms_KBRewriteStep;

/** @brief Rewrite history. Release with datamunge_algorithms_KBRewriteTrace_free(). */
typedef struct datamunge_algorithms_KBRewriteTrace {
  datamunge_algorithms_KBRewriteStep* steps; /**< Replacements in order. */
  size_t step_count;                         /**< Number of replacements. */
  datamunge_text normal_form;                /**< Irreducible final word (library-owned). */
  size_t captured_entries;                   /**< Logical initial-word + rule + application records. */
} datamunge_algorithms_KBRewriteTrace;

/** @brief Completes a set of equations into a shortlex rewriting system.
 *  @param equations Unoriented equations (lhs = rhs).
 *  @param equation_count Number of equations.
 *  @param max_rules Positive rule ceiling (C++ default 400); hitting it returns complete = false.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("KB max_rules must be positive"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_knuth_bendix(const datamunge_algorithms_RewriteRule* equations,
                                                                   size_t equation_count, int max_rules,
                                                                   datamunge_algorithms_KnuthBendixResult* out);

/** @brief Normal form of @p word under strict-shortlex @p rules (first rule, leftmost occurrence).
 *  @param word Input bytes.
 *  @param rules Rules in priority order.
 *  @param rule_count Number of rules.
 *  @param out Receives the NUL-terminated normal form (release with datamunge_free()).
 *  @param out_size Receives its length (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("KB requires strict shortlex rules"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kb_normal_form(datamunge_text word,
                                                                     const datamunge_algorithms_RewriteRule* rules,
                                                                     size_t rule_count, char** out, size_t* out_size);

/** @brief Normal form with every replacement recorded.
 *  @param word Input bytes.
 *  @param rules Rules in priority order.
 *  @param rule_count Number of rules.
 *  @param max_entries Logical record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("KB trace quota", "KB trace count");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kb_rewrite_trace(datamunge_text word,
                                                                       const datamunge_algorithms_RewriteRule* rules,
                                                                       size_t rule_count, size_t max_entries,
                                                                       datamunge_algorithms_KBRewriteTrace* out);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_KnuthBendixResult_free(datamunge_algorithms_KnuthBendixResult* result);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KBRewriteTrace_free(datamunge_algorithms_KBRewriteTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KNUTH_BENDIX_H */
