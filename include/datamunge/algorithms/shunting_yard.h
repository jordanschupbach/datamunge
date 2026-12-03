/** @file shunting_yard.h
 *  @brief Dijkstra's shunting-yard infix-to-postfix conversion and checked RPN evaluation.
 *
 *  Grammar: nonnegative decimal literals (digits with at most one dot), binary + - * / ^ ('^'
 *  right-associative, highest precedence), parentheses and ASCII whitespace. RPN tokens are
 *  whitespace-separated and literals may carry one leading sign. Decimal conversion uses strtod
 *  (the "C" numeric locale is assumed).
 *
 *  C++: datamunge/algorithms/shunting_yard.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHUNTING_YARD_H
#define DATAMUNGE_ALGORITHMS_SHUNTING_YARD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Input and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_ShuntingYardOptions {
  size_t max_bytes;          /**< Expression/postfix input bytes (default 1000000). */
  size_t max_history_values; /**< Records plus copied bytes/stack entries (default 1000000). */
} datamunge_algorithms_ShuntingYardOptions;

/** @brief One conversion state (NUL-terminated strings). */
typedef struct datamunge_algorithms_ShuntingYardStep {
  char* token;     /**< Consumed token, or "flush" for the final drain. */
  char* operators; /**< Pending operator stack, bottom to top. */
  char* output;    /**< Emitted postfix prefix. */
} datamunge_algorithms_ShuntingYardStep;

/** @brief One evaluation state. */
typedef struct datamunge_algorithms_RpnStep {
  char* token;       /**< Consumed postfix token. */
  double* stack;     /**< Stack after the token. */
  size_t stack_size; /**< Stack depth. */
} datamunge_algorithms_RpnStep;

/** @brief Conversion, evaluation and optional histories. Release with datamunge_algorithms_ShuntingYardRun_free(). */
typedef struct datamunge_algorithms_ShuntingYardRun {
  char* postfix;                                    /**< Space-separated postfix expression. */
  double value;                                     /**< Evaluated result. */
  size_t tokens;                                    /**< Lexical infix tokens. */
  size_t operator_pops;                             /**< Emitted operators including the final drain. */
  datamunge_algorithms_ShuntingYardStep* conversion; /**< Conversion states (trace only). */
  size_t conversion_size;                           /**< Number of conversion states. */
  datamunge_algorithms_RpnStep* evaluation;         /**< Evaluation states (trace only). */
  size_t evaluation_size;                           /**< Number of evaluation states. */
} datamunge_algorithms_ShuntingYardRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_ShuntingYardOptions datamunge_algorithms_ShuntingYardOptions_default(void) {
  datamunge_algorithms_ShuntingYardOptions o;
  o.max_bytes = 1000000;
  o.max_history_values = 1000000;
  return o;
}

/** @brief Converts infix to postfix and evaluates it (the evaluation has no byte cap).
 *  @param infix Expression.
 *  @param options Policies.
 *  @param capture Nonzero to record conversion and evaluation states.
 *  @param out Receives the run; release with datamunge_algorithms_ShuntingYardRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a malformed expression ("parser: ...",
 *          "rpn: ..."); DATAMUNGE_DOMAIN_ERROR ("rpn: zero divisor", "rpn: nonfinite result");
 *          DATAMUNGE_LENGTH_ERROR for a policy; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shunting_yard_run(datamunge_text infix,
                                                                        datamunge_algorithms_ShuntingYardOptions options,
                                                                        int capture, datamunge_algorithms_ShuntingYardRun* out);

/** @brief Releases a run (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_ShuntingYardRun_free(datamunge_algorithms_ShuntingYardRun* run);

/** @brief Converts infix to postfix with default policies.
 *  @param infix Expression.
 *  @param out Receives the postfix string, released with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shunting_yard_to_postfix(datamunge_text infix, char** out);

/** @brief Evaluates a postfix expression with default policies.
 *  @param postfix Whitespace-separated tokens.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_DOMAIN_ERROR, DATAMUNGE_LENGTH_ERROR or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_evaluate_rpn(datamunge_text postfix, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHUNTING_YARD_H */
