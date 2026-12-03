/** @file recursive_descent_parser.h
 *  @brief Checked decimal recursive-descent evaluation with optional syntax-tree capture, and the
 *         tree's diagram (C API behind datamunge/algorithms/recursive_descent_parser.hpp).
 *
 *  Grammar: expr = term ((+|-) term)*; term = factor ((*|/) factor)*;
 *  factor = number | (+|-) factor | ( expr ). Decimal tokens have at least one digit and at most
 *  one point, no exponent, and are converted locale-independently; every operation must stay
 *  finite.
 */
#ifndef DATAMUNGE_ALGORITHMS_RECURSIVE_DESCENT_PARSER_H
#define DATAMUNGE_ALGORITHMS_RECURSIVE_DESCENT_PARSER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/diagram.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Syntax-node kind (C++ RecursiveNodeKind). */
typedef enum datamunge_algorithms_RecursiveNodeKind {
  DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_NUMBER = 0, /**< One decimal token. */
  DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_UNARY = 1,  /**< Unary plus/minus. */
  DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_BINARY = 2, /**< Left-associated additive or multiplicative operation. */
  DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_GROUP = 3   /**< Parenthesized expression. */
} datamunge_algorithms_RecursiveNodeKind;

/** @brief One completed syntax node (C++ RecursiveNode). */
typedef struct datamunge_algorithms_RecursiveNode {
  datamunge_algorithms_RecursiveNodeKind kind; /**< Syntax kind. */
  char operation;                              /**< Operator; 0 for Number, '(' for Group. */
  size_t begin;                                /**< First source byte of the span. */
  size_t end;                                  /**< Exclusive end of the span. */
  size_t left;                                 /**< First child id, or SIZE_MAX. */
  size_t right;                                /**< Second child id, or SIZE_MAX outside Binary. */
  double value;                                /**< Finite value at completion. */
} datamunge_algorithms_RecursiveNode;

/** @brief Execution policies (C++ RecursiveDescentOptions); zero disables a cap. */
typedef struct datamunge_algorithms_RecursiveDescentOptions {
  size_t max_bytes; /**< Input byte-length policy (C++ default 1000000). */
  size_t max_depth; /**< Maximum simultaneous grammar calls (512). */
  size_t max_calls; /**< Grammar nonterminal entries (1000000). */
  size_t max_nodes; /**< Retained syntax nodes, trace only (1000000). */
} datamunge_algorithms_RecursiveDescentOptions;

/** @brief The C++ default options.
 *  @return {1000000, 512, 1000000, 1000000}. */
DATAMUNGE_C_API datamunge_algorithms_RecursiveDescentOptions datamunge_algorithms_RecursiveDescentOptions_default(void);

/** @brief Parser result (C++ RecursiveDescentResult). Owns `expression` and `nodes`; release
 *         with datamunge_algorithms_RecursiveDescentResult_free(). */
typedef struct datamunge_algorithms_RecursiveDescentResult {
  double value;                              /**< Finite expression value. */
  char* expression;                          /**< Copy of the source bytes (NUL-terminated). */
  size_t expression_size;                    /**< Source length in bytes. */
  datamunge_algorithms_RecursiveNode* nodes; /**< Postorder completed nodes (trace only), or NULL. */
  size_t n_nodes;                            /**< Number of nodes. */
  size_t root;                               /**< Root node id, SIZE_MAX without capture. */
  size_t calls;                              /**< Grammar nonterminal entries. */
  size_t max_depth;                          /**< Largest simultaneous grammar-call depth. */
  size_t numbers;                            /**< Decimal tokens converted. */
  size_t unary_operations;                   /**< Unary plus/minus operations. */
  size_t binary_operations;                  /**< Additive/multiplicative operations. */
  size_t groups;                             /**< Completed parenthesized expressions. */
} datamunge_algorithms_RecursiveDescentResult;

/** @brief Releases the arrays of a result and zeroes it (NULL is accepted).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_RecursiveDescentResult_free(datamunge_algorithms_RecursiveDescentResult* result);

/** @brief Evaluates decimal arithmetic without capturing the tree (recursive_descent_run()).
 *  @param expression Complete source bytes.
 *  @param options Policies (NULL for the defaults).
 *  @param out Receives the result (untouched on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("recursive descent: embedded NUL", "...: trailing
 *          source", "...: expected closing parenthesis", "...: expected decimal number", "...:
 *          incomplete decimal token"); DATAMUNGE_LENGTH_ERROR ("recursive descent: byte policy",
 *          "recursive descent: call/depth policy"); DATAMUNGE_OVERFLOW ("recursive descent:
 *          nonfinite arithmetic", "recursive descent: decimal outside finite double range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_recursive_descent_run(
    datamunge_text expression, const datamunge_algorithms_RecursiveDescentOptions* options,
    datamunge_algorithms_RecursiveDescentResult* out);

/** @brief As datamunge_algorithms_recursive_descent_run() and also retains every completed node
 *         in postorder (recursive_descent_trace()).
 *  @param expression Complete source bytes.
 *  @param options Policies (NULL for the defaults).
 *  @param out Receives the result (untouched on failure).
 *  @return As the run function, plus DATAMUNGE_LENGTH_ERROR ("recursive descent: node policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_recursive_descent_trace(
    datamunge_text expression, const datamunge_algorithms_RecursiveDescentOptions* options,
    datamunge_algorithms_RecursiveDescentResult* out);

/** @brief The value only, with the default policies (recursive_descent_eval()).
 *  @param expression Complete source bytes.
 *  @param out Receives the value.
 *  @return As datamunge_algorithms_recursive_descent_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_recursive_descent_eval(datamunge_text expression, double* out);

/** @brief Draws a captured syntax tree (recursive_descent_diagram()): validates the postorder
 *         nodes, then lays them out root first with Diagram rooted_tree().
 *  @param expression The source the spans refer to.
 *  @param nodes Postorder nodes.
 *  @param n_nodes Number of nodes.
 *  @param root Root id (must be the last node).
 *  @param max_nodes Node policy (C++ default 1000); 0 disables it.
 *  @param out Receives the new diagram.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("recursive descent diagram: no captured tree",
 *          "...: span/value", "...: number children", "...: child shape", "...: child
 *          ordering/ownership", "...: node kind", "...: root parent", "...: disconnected node");
 *          DATAMUNGE_LENGTH_ERROR ("recursive descent diagram: node policy", Diagram tree
 *          errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_recursive_descent_diagram(
    datamunge_text expression, const datamunge_algorithms_RecursiveNode* nodes, size_t n_nodes, size_t root,
    size_t max_nodes, datamunge_plot_Diagram** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RECURSIVE_DESCENT_PARSER_H */
