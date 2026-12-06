/** @file tape.h
 *  @brief Reverse-mode scalar computation tape (C++: tape.hpp). */
#ifndef DATAMUNGE_AUTODIFF_TAPE_H
#define DATAMUNGE_AUTODIFF_TAPE_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Append-only node and local derivative storage. */
typedef struct datamunge_autodiff_Tape datamunge_autodiff_Tape;

/** @brief Allocate an empty tape.
 *  @param out Receives ownership of the tape on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_Tape_create(datamunge_autodiff_Tape** out);

/** @brief Copy the nodes and their indices into an independently owned tape.
 *  @param tape Source tape. NULL represents an empty tape.
 *  @param out Receives ownership of the copy on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Tape_clone(const datamunge_autodiff_Tape* tape, datamunge_autodiff_Tape** out);

/** @brief Release a tape and its nodes, invalidating its borrowed variables.
 *  @param tape Tape to release, or NULL. */
DATAMUNGE_C_API void datamunge_autodiff_Tape_free(datamunge_autodiff_Tape* tape);

/** @brief Number of recorded nodes.
 *  @param tape Tape to query, or NULL for an empty tape.
 *  @return Node count. */
DATAMUNGE_C_API size_t datamunge_autodiff_Tape_size(const datamunge_autodiff_Tape* tape);

/** @brief Read the primal value recorded at a node.
 *  @param tape Tape to query, or NULL for an empty tape.
 *  @param index Zero-based node index.
 *  @param out Receives the primal value on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Tape_value_at(const datamunge_autodiff_Tape* tape, size_t index, double* out);

/** @brief Append a leaf with no parent.
 *  @param tape Tape receiving the node.
 *  @param value Primal value.
 *  @param out Receives the node index on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Tape_new_leaf(datamunge_autodiff_Tape* tape, double value, size_t* out);

/** @brief Append a node with one local derivative.
 *  @param tape Tape receiving the node.
 *  @param value Node primal value.
 *  @param a Parent index, validated during the backward sweep.
 *  @param grad_a Local derivative with respect to parent a.
 *  @param out Receives the node index on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_Tape_record_unary(
    datamunge_autodiff_Tape* tape,
    double                   value,
    size_t                   a,
    double                   grad_a,
    size_t*                  out);

/** @brief Append a node with two ordered local derivatives. Parents may repeat.
 *  @param tape Tape receiving the node.
 *  @param value Node primal value.
 *  @param a First parent index, validated during the backward sweep.
 *  @param grad_a Local derivative with respect to parent a.
 *  @param b Second parent index, validated during the backward sweep.
 *  @param grad_b Local derivative with respect to parent b.
 *  @param out Receives the node index on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_Tape_record_binary(
    datamunge_autodiff_Tape* tape,
    double                   value,
    size_t                   a,
    double                   grad_a,
    size_t                   b,
    double                   grad_b,
    size_t*                  out);

/** @brief Seed the output node with one and sweep all nodes in reverse recording order.
 *  @param tape Tape to query, or NULL for an empty tape.
 *  @param output Output index.
 *  @param adjoints Destination array written in node order. A malformed parent may leave partial
 * adjoints.
 *  @param count Length of the destination array, at least the node count.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE for an invalid node index,
 *          or DATAMUNGE_LENGTH_ERROR for a short destination. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_Tape_backward(
    const datamunge_autodiff_Tape* tape,
    size_t                         output,
    double*                        adjoints,
    size_t                         count);

/** @brief Borrowed tape reference and cached primal value for a scalar expression. */
typedef struct datamunge_autodiff_Var {
  datamunge_autodiff_Tape* tape;  /**< Tape receiving subsequent expression nodes. */
  size_t                   index; /**< Index of the producing node. */
  double                   value; /**< Primal value used in subsequent expressions. */
} datamunge_autodiff_Var;

/** @brief Record an independent scalar value.
 *  @param tape Tape receiving the leaf.
 *  @param value Primal value.
 *  @param out Receives the borrowed variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_Var_leaf(
    datamunge_autodiff_Tape* tape,
    double                   value,
    datamunge_autodiff_Var*  out);

/** @brief Add and record its local derivatives.
 *  @param a Borrowed tape variable.
 *  @param b Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_Var_add(
    datamunge_autodiff_Var  a,
    datamunge_autodiff_Var  b,
    datamunge_autodiff_Var* out);

/** @brief Subtract and record its local derivatives.
 *  @param a Borrowed tape variable.
 *  @param b Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_Var_sub(
    datamunge_autodiff_Var  a,
    datamunge_autodiff_Var  b,
    datamunge_autodiff_Var* out);

/** @brief Multiply and record its local derivatives.
 *  @param a Borrowed tape variable.
 *  @param b Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_Var_mul(
    datamunge_autodiff_Var  a,
    datamunge_autodiff_Var  b,
    datamunge_autodiff_Var* out);

/** @brief Divide and record its local derivatives.
 *  @param a Borrowed tape variable.
 *  @param b Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_Var_div(
    datamunge_autodiff_Var  a,
    datamunge_autodiff_Var  b,
    datamunge_autodiff_Var* out);

/** @brief Negate and record its local derivatives.
 *  @param a Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_neg(datamunge_autodiff_Var a, datamunge_autodiff_Var* out);

/** @brief Add and record its local derivatives.
 *  @param a Borrowed tape variable.
 *  @param b Ordinary scalar operand.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_add_scalar(datamunge_autodiff_Var a, double b, datamunge_autodiff_Var* out);

/** @brief Subtract and record its local derivatives.
 *  @param a Borrowed tape variable.
 *  @param b Ordinary scalar operand.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_sub_scalar(datamunge_autodiff_Var a, double b, datamunge_autodiff_Var* out);

/** @brief Subtract and record its local derivatives.
 *  @param a Ordinary scalar operand.
 *  @param b Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_scalar_sub(double a, datamunge_autodiff_Var b, datamunge_autodiff_Var* out);

/** @brief Multiply and record its local derivatives.
 *  @param a Borrowed tape variable.
 *  @param b Ordinary scalar operand.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_mul_scalar(datamunge_autodiff_Var a, double b, datamunge_autodiff_Var* out);

/** @brief Divide and record its local derivatives.
 *  @param a Borrowed tape variable.
 *  @param b Ordinary scalar operand.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_div_scalar(datamunge_autodiff_Var a, double b, datamunge_autodiff_Var* out);

/** @brief Divide and record its local derivatives.
 *  @param a Ordinary scalar operand.
 *  @param b Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_scalar_div(double a, datamunge_autodiff_Var b, datamunge_autodiff_Var* out);

/** @brief Raise to an ordinary scalar power and record its local derivatives.
 *  @param x Borrowed tape variable.
 *  @param p Ordinary scalar operand.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_pow(datamunge_autodiff_Var x, double p, datamunge_autodiff_Var* out);

/** @brief Evaluate the exponential and record its local derivatives.
 *  @param x Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_exp(datamunge_autodiff_Var x, datamunge_autodiff_Var* out);

/** @brief Evaluate the natural logarithm and record its local derivatives.
 *  @param x Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_log(datamunge_autodiff_Var x, datamunge_autodiff_Var* out);

/** @brief Evaluate the square root and record its local derivatives.
 *  @param x Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_sqrt(datamunge_autodiff_Var x, datamunge_autodiff_Var* out);

/** @brief Evaluate the sine and record its local derivatives.
 *  @param x Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_sin(datamunge_autodiff_Var x, datamunge_autodiff_Var* out);

/** @brief Evaluate the cosine and record its local derivatives.
 *  @param x Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_cos(datamunge_autodiff_Var x, datamunge_autodiff_Var* out);

/** @brief Evaluate the tangent and record its local derivatives.
 *  @param x Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_tan(datamunge_autodiff_Var x, datamunge_autodiff_Var* out);

/** @brief Evaluate the hyperbolic tangent and record its local derivatives.
 *  @param x Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_tanh(datamunge_autodiff_Var x, datamunge_autodiff_Var* out);

/** @brief Evaluate the absolute value and record its local derivatives.
 *  @param x Borrowed tape variable.
 *  @param out Receives the recorded variable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_autodiff_Var_abs(datamunge_autodiff_Var x, datamunge_autodiff_Var* out);

DATAMUNGE_C_END
#endif
