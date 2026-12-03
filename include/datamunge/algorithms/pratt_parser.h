/** @file pratt_parser.h
 *  @brief Checked decimal arithmetic Pratt (top-down operator precedence) evaluation with
 *         binding decisions and evaluation events.
 *
 *  Grammar: ASCII decimal numbers (at most one dot, no exponent), whitespace, parentheses,
 *  unary + and - (parsed as atoms, so -2^2 is 4), binary + - * / and right-associative ^.
 *
 *  C++: datamunge/algorithms/pratt_parser.hpp wraps this API (datamunge::algorithms::
 *  pratt_eval, pratt_run, pratt_trace).
 *
 *  Reference: Pratt (1973), Top down operator precedence, POPL '73, 41-51,
 *  doi:10.1145/512927.512931.
 */
#ifndef DATAMUNGE_ALGORITHMS_PRATT_PARSER_H
#define DATAMUNGE_ALGORITHMS_PRATT_PARSER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Event kinds (values match C++ PrattEventKind). */
typedef enum datamunge_algorithms_PrattEventKind {
  DATAMUNGE_ALGORITHMS_PRATT_BINDING = 0, /**< Infix binding/termination check. */
  DATAMUNGE_ALGORITHMS_PRATT_NUMBER = 1,  /**< Decimal token conversion. */
  DATAMUNGE_ALGORITHMS_PRATT_PREFIX = 2,  /**< Completed unary plus/minus. */
  DATAMUNGE_ALGORITHMS_PRATT_INFIX = 3,   /**< Completed binary operation. */
  DATAMUNGE_ALGORITHMS_PRATT_GROUP = 4    /**< Completed parenthesized expression. */
} datamunge_algorithms_PrattEventKind;

/** @brief Depth, work and history caps; zero disables each (C++ defaults: 512, 1000000, 1000000). */
typedef struct datamunge_algorithms_PrattOptions {
  size_t max_depth;         /**< Maximum simultaneous recursive frames. */
  size_t max_operations;    /**< Frame entries plus events. */
  size_t max_trace_records; /**< Retained events. */
} datamunge_algorithms_PrattOptions;

/** @brief One binding decision or completed evaluation event. */
typedef struct datamunge_algorithms_PrattEvent {
  datamunge_algorithms_PrattEventKind kind; /**< Event kind. */
  size_t offset;                            /**< Operator/token/open-parenthesis byte offset. */
  size_t end;                               /**< Parser position after the event. */
  size_t depth;                             /**< Simultaneous recursive frames. */
  int minimum_binding_power;                /**< parse context of Binding/Infix events. */
  char op;                                  /**< Operator, or 0. */
  int left_binding_power;                   /**< Operator left power. */
  int right_binding_power;                  /**< Operator right power (29 for ^). */
  bool descend;                             /**< Binding decision to parse a right operand. */
  double lhs;                               /**< Left operand. */
  double rhs;                               /**< Right operand or prefix operand. */
  double value;                             /**< Computed value. */
} datamunge_algorithms_PrattEvent;

/** @brief Result and parser work counts. */
typedef struct datamunge_algorithms_PrattRun {
  double value;             /**< Finite result. */
  size_t numbers;           /**< Converted decimal tokens. */
  size_t prefix_operations; /**< Completed unary operations. */
  size_t infix_operations;  /**< Completed binary operations. */
  size_t groups;            /**< Completed parenthesis pairs. */
  size_t binding_checks;    /**< Operator/context comparisons. */
  size_t maximum_depth;     /**< Maximum simultaneous frames. */
  size_t operations;        /**< Frame entries and events. */
  size_t bytes_consumed;    /**< Input length consumed. */
} datamunge_algorithms_PrattRun;

/** @brief Run and events. Release with datamunge_algorithms_PrattTrace_free(). */
typedef struct datamunge_algorithms_PrattTrace {
  datamunge_algorithms_PrattRun run;       /**< Result and counts. */
  datamunge_algorithms_PrattEvent* events; /**< Events in execution order. */
  size_t event_count;                      /**< Number of events. */
} datamunge_algorithms_PrattTrace;

/** @brief Evaluates an expression.
 *  @param expression Bytes.
 *  @param n Number of bytes.
 *  @param options Caps (history cap unused).
 *  @param out Receives the result and counts.
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("pratt embedded NUL", "pratt expected closing
 *          parenthesis", "pratt expected decimal number", "pratt decimal conversion failed",
 *          "pratt incomplete decimal conversion", "pratt trailing bytes"); DATAMUNGE_LENGTH_ERROR
 *          ("pratt work cap", "pratt depth cap"); DATAMUNGE_OVERFLOW ("pratt nonfinite arithmetic");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pratt_run(const char* expression, size_t n,
                                                                datamunge_algorithms_PrattOptions options,
                                                                datamunge_algorithms_PrattRun* out);

/** @brief As datamunge_algorithms_pratt_run(), recording every event.
 *  @param expression Bytes.
 *  @param n Number of bytes.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As pratt_run, plus DATAMUNGE_LENGTH_ERROR ("pratt trace cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pratt_trace(const char* expression, size_t n,
                                                                  datamunge_algorithms_PrattOptions options,
                                                                  datamunge_algorithms_PrattTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PrattTrace_free(datamunge_algorithms_PrattTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PRATT_PARSER_H */
