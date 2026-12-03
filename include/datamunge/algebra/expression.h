/** @file expression.h
 *  @brief Symbolic expression trees over +, -, *, /, ^ and sin/cos/exp/log: construction,
 *         evaluation, differentiation, antidifferentiation, simplification and text output.
 *
 *  An expression is an immutable, reference-counted node DAG. Every constructor returns a new
 *  node holding one reference and retaining (sharing, never copying) its operand subtrees;
 *  datamunge_algebra_ExprNode_release() drops a reference and frees the nodes that become
 *  unreferenced (iteratively, so arbitrarily deep trees are safe to release). Reference counts
 *  are atomic: nodes may be retained, released and read from several threads at once.
 *
 *  Errors set the thread-local message (datamunge_last_error()) with the C++ exception text.
 *
 *  C++: datamunge/algebra/expression.hpp (datamunge::algebra::Expr) wraps this API.
 */
#ifndef DATAMUNGE_ALGEBRA_EXPRESSION_H
#define DATAMUNGE_ALGEBRA_EXPRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Node operation (C++ detail::ExprOp, same order and values). */
typedef enum datamunge_algebra_ExprOp {
  DATAMUNGE_ALGEBRA_EXPR_CONST = 0, /**< Numeric constant (leaf). */
  DATAMUNGE_ALGEBRA_EXPR_VAR = 1,   /**< Named variable (leaf). */
  DATAMUNGE_ALGEBRA_EXPR_ADD = 2,   /**< left + right. */
  DATAMUNGE_ALGEBRA_EXPR_SUB = 3,   /**< left - right. */
  DATAMUNGE_ALGEBRA_EXPR_MUL = 4,   /**< left * right. */
  DATAMUNGE_ALGEBRA_EXPR_DIV = 5,   /**< left / right. */
  DATAMUNGE_ALGEBRA_EXPR_POW = 6,   /**< left ^ right. */
  DATAMUNGE_ALGEBRA_EXPR_NEG = 7,   /**< -left. */
  DATAMUNGE_ALGEBRA_EXPR_SIN = 8,   /**< sin(left). */
  DATAMUNGE_ALGEBRA_EXPR_COS = 9,   /**< cos(left). */
  DATAMUNGE_ALGEBRA_EXPR_EXP = 10,  /**< exp(left). */
  DATAMUNGE_ALGEBRA_EXPR_LOG = 11   /**< log(left). */
} datamunge_algebra_ExprOp;

/** @brief An immutable, reference-counted expression node (opaque; read with the accessors). */
typedef struct datamunge_algebra_ExprNode datamunge_algebra_ExprNode;

/** @brief Creates a constant leaf.
 *  @param value The constant (any double, including infinity and NaN).
 *  @param out Receives the new node (one reference).
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_ExprNode_constant(double value, datamunge_algebra_ExprNode** out);

/** @brief Creates a variable leaf.
 *  @param name The variable name (copied; may be empty or contain NUL bytes).
 *  @param out Receives the new node (one reference).
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_ExprNode_variable(datamunge_text name,
                                                                     datamunge_algebra_ExprNode** out);

/** @brief Creates a unary node (NEG, SIN, COS, EXP or LOG) sharing @p operand.
 *  No simplification is applied.
 *  @param op The operation.  @param operand The operand (retained).
 *  @param out Receives the new node (one reference).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (not a unary op, or NULL operand), or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_ExprNode_unary(datamunge_algebra_ExprOp op,
                                                                  datamunge_algebra_ExprNode* operand,
                                                                  datamunge_algebra_ExprNode** out);

/** @brief Creates a binary node (ADD, SUB, MUL, DIV or POW) sharing @p left and @p right.
 *  No simplification is applied.
 *  @param op The operation.  @param left Left operand (retained).  @param right Right operand
 *  (retained).  @param out Receives the new node (one reference).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (not a binary op, or a NULL operand), or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_ExprNode_binary(datamunge_algebra_ExprOp op,
                                                                   datamunge_algebra_ExprNode* left,
                                                                   datamunge_algebra_ExprNode* right,
                                                                   datamunge_algebra_ExprNode** out);

/** @brief Adds a reference.
 *  @param node The node (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algebra_ExprNode_retain(datamunge_algebra_ExprNode* node);

/** @brief Drops a reference, freeing every node that becomes unreferenced.
 *  @param node The node (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algebra_ExprNode_release(datamunge_algebra_ExprNode* node);

/** @brief The node's operation.
 *  @param node The node.  @return Its operation. */
DATAMUNGE_C_API datamunge_algebra_ExprOp datamunge_algebra_ExprNode_op(const datamunge_algebra_ExprNode* node);

/** @brief The constant of a CONST node (0 for any other node).
 *  @param node The node.  @return The value. */
DATAMUNGE_C_API double datamunge_algebra_ExprNode_value(const datamunge_algebra_ExprNode* node);

/** @brief The name of a VAR node (empty for any other node).
 *  @param node The node.  @return A view of the name, valid while the node lives. */
DATAMUNGE_C_API datamunge_text datamunge_algebra_ExprNode_name(const datamunge_algebra_ExprNode* node);

/** @brief The left (or only) operand, NULL for leaves.
 *  @param node The node.  @return A borrowed pointer. */
DATAMUNGE_C_API datamunge_algebra_ExprNode* datamunge_algebra_ExprNode_left(const datamunge_algebra_ExprNode* node);

/** @brief The right operand, NULL for leaves and unary nodes.
 *  @param node The node.  @return A borrowed pointer. */
DATAMUNGE_C_API datamunge_algebra_ExprNode* datamunge_algebra_ExprNode_right(const datamunge_algebra_ExprNode* node);

/** @brief Evaluates the tree with variable bindings (C++ Expr::evaluate).
 *
 *  Each VAR binds to the value of the first equal entry of @p names. Operands are evaluated
 *  left before right, except that a power evaluates its exponent before its base; the first
 *  unbound variable met in that order is reported.
 *  @param node The tree.
 *  @param names Variable names.  @param names_count Their number.
 *  @param values Bound values, parallel to @p names.  @param values_count Their number.
 *  @param out Receives the value.
 *  @param unbound Optional; on an unbound variable receives that VAR node (borrowed), else NULL.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("names/values must be the same size",
 *          or "no binding provided for variable '<name>'"). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_ExprNode_evaluate(const datamunge_algebra_ExprNode* node,
                                                                     const datamunge_text* names, size_t names_count,
                                                                     const double* values, size_t values_count,
                                                                     double* out,
                                                                     const datamunge_algebra_ExprNode** unbound);

/** @brief Symbolic derivative with respect to @p var (C++ Expr::differentiate).
 *  @param node The tree.  @param var The variable (other names are constants).
 *  @param out Receives the new tree (one reference).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("differentiation of a non-constant exponent
 *          is not supported"), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_ExprNode_differentiate(const datamunge_algebra_ExprNode* node,
                                                                          datamunge_text var,
                                                                          datamunge_algebra_ExprNode** out);

/** @brief Symbolic antiderivative with respect to @p var (C++ Expr::integrate; see there for
 *         the supported rules).
 *  @param node The tree.  @param var The variable.
 *  @param out Receives the new tree (one reference).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("Expr::integrate: ..." when no rule
 *          applies), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_ExprNode_integrate(const datamunge_algebra_ExprNode* node,
                                                                      datamunge_text var,
                                                                      datamunge_algebra_ExprNode** out);

/** @brief Basic simplification: constant folding plus x+0, 0+x, x-0, x*0, 0*x, x*1, 1*x, x/1,
 *         x^1 and x^0 (C++ Expr::simplify). Unchanged leaves are shared, not copied.
 *  @param node The tree.  @param out Receives the new tree (one reference).
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_ExprNode_simplify(const datamunge_algebra_ExprNode* node,
                                                                     datamunge_algebra_ExprNode** out);

/** @brief Fully parenthesized text (C++ Expr::to_string), e.g. "((x ^ 2) + sin(x))".
 *  Constants print like printf "%.6g" in the C locale, whatever the current locale.
 *  @param node The tree.
 *  @param out Receives the NUL-terminated text, released with datamunge_free().
 *  @param size Optional; receives its length (names may contain NUL bytes).
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_ExprNode_to_string(const datamunge_algebra_ExprNode* node,
                                                                      char** out, size_t* size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_EXPRESSION_H */
