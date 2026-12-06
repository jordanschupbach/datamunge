/** @file tape.c
 *  @brief Reverse-mode scalar recording, scalar operations and ordered adjoint accumulation. */
#include <datamunge/autodiff/tape.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief One recorded primal value and up to two ordered parent derivatives. */
typedef struct {
  double value;
  size_t parent_count;
  size_t parents[2];
  double gradients[2];
} Node;

struct datamunge_autodiff_Tape {
  Node*  nodes;
  size_t size;
  size_t capacity;
};

datamunge_status datamunge_autodiff_Tape_create(datamunge_autodiff_Tape** out) {
  datamunge_autodiff_Tape* tape = datamunge_calloc(1, sizeof *tape);
  if (!tape)
    return DATAMUNGE_NO_MEMORY;
  *out = tape;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_autodiff_Tape_clone(
    const datamunge_autodiff_Tape* tape,
    datamunge_autodiff_Tape**      out) {
  datamunge_autodiff_Tape* copy = NULL;
  DATAMUNGE_TRY(datamunge_autodiff_Tape_create(&copy));
  if (tape && tape->size) {
    const size_t bytes = tape->size * sizeof *copy->nodes;
    copy->nodes        = datamunge_alloc(bytes);
    if (!copy->nodes) {
      datamunge_autodiff_Tape_free(copy);
      return DATAMUNGE_NO_MEMORY;
    }
    memcpy(copy->nodes, tape->nodes, bytes);
    copy->size = copy->capacity = tape->size;
  }
  *out = copy;
  return DATAMUNGE_OK;
}

void datamunge_autodiff_Tape_free(datamunge_autodiff_Tape* tape) {
  if (!tape)
    return;
  datamunge_free(tape->nodes);
  datamunge_free(tape);
}

size_t datamunge_autodiff_Tape_size(const datamunge_autodiff_Tape* tape) {
  return tape ? tape->size : 0;
}

datamunge_status
datamunge_autodiff_Tape_value_at(const datamunge_autodiff_Tape* tape, size_t index, double* out) {
  if (index >= datamunge_autodiff_Tape_size(tape))
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tape::value_at: index out of range");
  *out = tape->nodes[index].value;
  return DATAMUNGE_OK;
}

/** @brief Reserve capacity and append the node, leaving the tape unchanged on failure. */
static datamunge_status append(datamunge_autodiff_Tape* tape, Node node, size_t* out) {
  if (!tape)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "autodiff::Var: missing Tape");
  if (tape->size == tape->capacity) {
    const size_t limit = (size_t)PTRDIFF_MAX / sizeof node;
    if (tape->size == limit)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tape: node storage exceeds capacity");
    size_t capacity = tape->size < limit / 2 ? tape->size * 2 : limit;
    if (!capacity)
      capacity = 1;
    Node* nodes = datamunge_realloc(tape->nodes, capacity * sizeof *nodes);
    if (!nodes)
      return DATAMUNGE_NO_MEMORY;
    tape->nodes    = nodes;
    tape->capacity = capacity;
  }
  tape->nodes[tape->size] = node;
  *out                    = tape->size++;
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_autodiff_Tape_new_leaf(datamunge_autodiff_Tape* tape, double value, size_t* out) {
  return append(tape, (Node){.value = value}, out);
}

datamunge_status datamunge_autodiff_Tape_record_unary(
    datamunge_autodiff_Tape* tape,
    double                   value,
    size_t                   a,
    double                   grad_a,
    size_t*                  out) {
  return append(tape, (Node){value, 1, {a}, {grad_a}}, out);
}

datamunge_status datamunge_autodiff_Tape_record_binary(
    datamunge_autodiff_Tape* tape,
    double                   value,
    size_t                   a,
    double                   grad_a,
    size_t                   b,
    double                   grad_b,
    size_t*                  out) {
  return append(tape, (Node){value, 2, {a, b}, {grad_a, grad_b}}, out);
}

datamunge_status datamunge_autodiff_Tape_backward(
    const datamunge_autodiff_Tape* tape,
    size_t                         output,
    double*                        adjoints,
    size_t                         count) {
  const size_t size = datamunge_autodiff_Tape_size(tape);
  if (output >= size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tape::backward: output index out of range");
  if (count < size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tape::backward: adjoint array is too short");
  for (size_t i = 0; i < size; ++i)
    adjoints[i] = 0.0;
  adjoints[output] = 1.0;
  for (size_t i = size; i-- > 0;) {
    const Node* node = &tape->nodes[i];
    for (size_t k = 0; k < node->parent_count; ++k) {
      const size_t parent = node->parents[k];
      if (parent >= size)
        return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tape::backward: parent index out of range");
      adjoints[parent] += node->gradients[k] * adjoints[i];
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_autodiff_Var_leaf(
    datamunge_autodiff_Tape* tape,
    double                   value,
    datamunge_autodiff_Var*  out) {
  size_t index = 0;
  DATAMUNGE_TRY(datamunge_autodiff_Tape_new_leaf(tape, value, &index));
  *out = (datamunge_autodiff_Var){tape, index, value};
  return DATAMUNGE_OK;
}

/** @brief Append an operation with one parent and publish its variable on success. */
static datamunge_status
unary(datamunge_autodiff_Var x, double value, double grad, datamunge_autodiff_Var* out) {
  size_t index = 0;
  DATAMUNGE_TRY(datamunge_autodiff_Tape_record_unary(x.tape, value, x.index, grad, &index));
  *out = (datamunge_autodiff_Var){x.tape, index, value};
  return DATAMUNGE_OK;
}

/** @brief Append an operation with two ordered parents and publish its variable on success. */
static datamunge_status binary(
    datamunge_autodiff_Var  a,
    datamunge_autodiff_Var  b,
    double                  value,
    double                  grad_a,
    double                  grad_b,
    datamunge_autodiff_Var* out) {
  size_t index = 0;
  DATAMUNGE_TRY(datamunge_autodiff_Tape_record_binary(
      a.tape, value, a.index, grad_a, b.index, grad_b, &index));
  *out = (datamunge_autodiff_Var){a.tape, index, value};
  return DATAMUNGE_OK;
}

/** @brief Reject differing origins before evaluating a binary expression. */
static datamunge_status check_tapes(datamunge_autodiff_Var a, datamunge_autodiff_Var b) {
  if (a.tape != b.tape)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "autodiff::Var: operands belong to different Tapes");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_autodiff_Var_add(
    datamunge_autodiff_Var  a,
    datamunge_autodiff_Var  b,
    datamunge_autodiff_Var* out) {
  DATAMUNGE_TRY(check_tapes(a, b));
  const double v = a.value + b.value;
  return binary(a, b, v, 1.0, 1.0, out);
}

datamunge_status datamunge_autodiff_Var_sub(
    datamunge_autodiff_Var  a,
    datamunge_autodiff_Var  b,
    datamunge_autodiff_Var* out) {
  DATAMUNGE_TRY(check_tapes(a, b));
  const double v = a.value - b.value;
  return binary(a, b, v, 1.0, -1.0, out);
}

datamunge_status datamunge_autodiff_Var_mul(
    datamunge_autodiff_Var  a,
    datamunge_autodiff_Var  b,
    datamunge_autodiff_Var* out) {
  DATAMUNGE_TRY(check_tapes(a, b));
  const double v = a.value * b.value;
  return binary(a, b, v, b.value, a.value, out);
}

datamunge_status datamunge_autodiff_Var_div(
    datamunge_autodiff_Var  a,
    datamunge_autodiff_Var  b,
    datamunge_autodiff_Var* out) {
  DATAMUNGE_TRY(check_tapes(a, b));
  const double v      = a.value / b.value;
  const double grad_a = 1.0 / b.value;
  const double grad_b = -a.value / (b.value * b.value);
  return binary(a, b, v, grad_a, grad_b, out);
}

datamunge_status datamunge_autodiff_Var_neg(datamunge_autodiff_Var a, datamunge_autodiff_Var* out) {
  return unary(a, -a.value, -1.0, out);
}

datamunge_status
datamunge_autodiff_Var_add_scalar(datamunge_autodiff_Var a, double b, datamunge_autodiff_Var* out) {
  const double v = a.value + b;
  return unary(a, v, 1.0, out);
}

datamunge_status
datamunge_autodiff_Var_sub_scalar(datamunge_autodiff_Var a, double b, datamunge_autodiff_Var* out) {
  const double v = a.value - b;
  return unary(a, v, 1.0, out);
}

datamunge_status
datamunge_autodiff_Var_scalar_sub(double a, datamunge_autodiff_Var b, datamunge_autodiff_Var* out) {
  const double v = a - b.value;
  return unary(b, v, -1.0, out);
}

datamunge_status
datamunge_autodiff_Var_mul_scalar(datamunge_autodiff_Var a, double b, datamunge_autodiff_Var* out) {
  const double v = a.value * b;
  return unary(a, v, b, out);
}

datamunge_status
datamunge_autodiff_Var_div_scalar(datamunge_autodiff_Var a, double b, datamunge_autodiff_Var* out) {
  const double v = a.value / b;
  return unary(a, v, 1.0 / b, out);
}

datamunge_status
datamunge_autodiff_Var_scalar_div(double a, datamunge_autodiff_Var b, datamunge_autodiff_Var* out) {
  const double v    = a / b.value;
  const double grad = -a / (b.value * b.value);
  return unary(b, v, grad, out);
}

datamunge_status
datamunge_autodiff_Var_pow(datamunge_autodiff_Var x, double p, datamunge_autodiff_Var* out) {
  const double v    = pow(x.value, p);
  const double grad = p * pow(x.value, p - 1.0);
  return unary(x, v, grad, out);
}

datamunge_status datamunge_autodiff_Var_exp(datamunge_autodiff_Var x, datamunge_autodiff_Var* out) {
  const double v = exp(x.value);
  return unary(x, v, v, out);
}

datamunge_status datamunge_autodiff_Var_log(datamunge_autodiff_Var x, datamunge_autodiff_Var* out) {
  const double v = log(x.value);
  return unary(x, v, 1.0 / x.value, out);
}

datamunge_status datamunge_autodiff_Var_sqrt(
    datamunge_autodiff_Var  x,
    datamunge_autodiff_Var* out) {
  const double v = sqrt(x.value);
  return unary(x, v, 1.0 / (2.0 * v), out);
}

datamunge_status datamunge_autodiff_Var_sin(datamunge_autodiff_Var x, datamunge_autodiff_Var* out) {
  const double v = sin(x.value);
  return unary(x, v, cos(x.value), out);
}

datamunge_status datamunge_autodiff_Var_cos(datamunge_autodiff_Var x, datamunge_autodiff_Var* out) {
  const double v = cos(x.value);
  return unary(x, v, -sin(x.value), out);
}

datamunge_status datamunge_autodiff_Var_tan(datamunge_autodiff_Var x, datamunge_autodiff_Var* out) {
  const double v = tan(x.value);
  const double c = cos(x.value);
  return unary(x, v, 1.0 / (c * c), out);
}

datamunge_status datamunge_autodiff_Var_tanh(
    datamunge_autodiff_Var  x,
    datamunge_autodiff_Var* out) {
  const double v = tanh(x.value);
  return unary(x, v, 1.0 - v * v, out);
}

datamunge_status datamunge_autodiff_Var_abs(datamunge_autodiff_Var x, datamunge_autodiff_Var* out) {
  const double v = fabs(x.value);
  return unary(x, v, x.value >= 0.0 ? 1.0 : -1.0, out);
}
