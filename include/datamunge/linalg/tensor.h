/** @file tensor.h
 *  @brief N-dimensional row-major tensor of float64, bool or string elements, with NumPy-style
 *         broadcasting arithmetic, comparisons, reductions and shape operations.
 *
 *  A tensor is an opaque handle created by one of the constructors and released with
 *  datamunge_linalg_Tensor_free(). Operations never modify their inputs: each returns a new
 *  tensor through an out-parameter (except the set functions). Shapes may be empty (a 0-d
 *  tensor holding one element) and dimensions may be zero.
 *
 *  Arithmetic and reductions need a numeric dtype (float64 or bool, where bool counts as 0/1)
 *  and produce float64. Comparisons need equal dtypes and produce bool.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (bad shapes, dtypes, permutations, empty reductions),
 *  DATAMUNGE_OUT_OF_RANGE (indices and axes), DATAMUNGE_LOGIC_ERROR (numeric access to a string
 *  tensor or the reverse), DATAMUNGE_NO_MEMORY. The messages match the C++ exceptions.
 *
 *  C++: datamunge/linalg/tensor.hpp (datamunge::linalg::Tensor wraps this API).
 */
#ifndef DATAMUNGE_LINALG_TENSOR_H
#define DATAMUNGE_LINALG_TENSOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Element type of a tensor. */
typedef enum datamunge_linalg_TensorDType {
  DATAMUNGE_LINALG_TENSOR_FLOAT64 = 0, /**< double elements. */
  DATAMUNGE_LINALG_TENSOR_BOOL = 1,    /**< 0/1 elements stored as uint8_t. */
  DATAMUNGE_LINALG_TENSOR_STRING = 2   /**< Byte-string elements. */
} datamunge_linalg_TensorDType;

/** @brief An n-dimensional tensor (opaque). */
typedef struct datamunge_linalg_Tensor datamunge_linalg_Tensor;

/** @brief Elementwise callback for datamunge_linalg_Tensor_apply().
 *  @param x The element (bool as 0 or 1).
 *  @param result Receives the mapped value.
 *  @param userdata The pointer given to datamunge_linalg_Tensor_apply().
 *  @return DATAMUNGE_OK, or a failure that stops the operation. */
typedef datamunge_status (*datamunge_linalg_TensorFn)(double x, double* result, void* userdata);

/* ---- construction ---- */

/** @brief A zero-filled tensor (false / empty strings for the other dtypes).
 *  @param shape Dimensions (may be NULL when @p ndim is 0).
 *  @param ndim Number of dimensions.
 *  @param dtype Element type.
 *  @param out Receives the tensor.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_create(const size_t* shape, size_t ndim,
                                                                datamunge_linalg_TensorDType dtype,
                                                                datamunge_linalg_Tensor** out);
/** @brief A float64 tensor filled with @p value. Parameters as for create(). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_full(const size_t* shape, size_t ndim, double value,
                                                              datamunge_linalg_Tensor** out);
/** @brief A float64 tensor holding @p count row-major values; INVALID_ARGUMENT when the count
 *         does not match the shape. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_from_values(const size_t* shape, size_t ndim,
                                                                     const double* values, size_t count,
                                                                     datamunge_linalg_Tensor** out);
/** @brief A bool tensor; nonzero values become true. Count rules as for from_values(). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_from_bool_values(const size_t* shape, size_t ndim,
                                                                          const int* values, size_t count,
                                                                          datamunge_linalg_Tensor** out);
/** @brief A string tensor; the texts are copied. Count rules as for from_values(). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_from_string_values(const size_t* shape, size_t ndim,
                                                                            const datamunge_text* values,
                                                                            size_t count,
                                                                            datamunge_linalg_Tensor** out);
/** @brief 1-d float64 values start, start + step, ... while below (above, for a negative step)
 *         @p stop, accumulated by repeated addition; INVALID_ARGUMENT for a zero step. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_arange(double start, double stop, double step,
                                                                datamunge_linalg_Tensor** out);
/** @brief The n x n float64 identity. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_eye(size_t n, datamunge_linalg_Tensor** out);
/** @brief Deep copy. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_clone(const datamunge_linalg_Tensor* t,
                                                               datamunge_linalg_Tensor** out);
/** @brief Releases a tensor (NULL is ignored). */
DATAMUNGE_C_API void datamunge_linalg_Tensor_free(datamunge_linalg_Tensor* t);

/* ---- metadata and raw data ---- */

/** @brief Number of dimensions. */
DATAMUNGE_C_API size_t datamunge_linalg_Tensor_ndim(const datamunge_linalg_Tensor* t);
/** @brief The ndim() dimensions (valid while @p t lives; NULL for a 0-d tensor). */
DATAMUNGE_C_API const size_t* datamunge_linalg_Tensor_shape(const datamunge_linalg_Tensor* t);
/** @brief Number of elements. */
DATAMUNGE_C_API size_t datamunge_linalg_Tensor_size(const datamunge_linalg_Tensor* t);
/** @brief Element type. */
DATAMUNGE_C_API datamunge_linalg_TensorDType datamunge_linalg_Tensor_dtype(const datamunge_linalg_Tensor* t);
/** @brief "float64", "bool" or "string" (static storage). */
DATAMUNGE_C_API const char* datamunge_linalg_Tensor_dtype_name(const datamunge_linalg_Tensor* t);
/** @brief The float64 elements, row-major, or NULL for another dtype (mutable: no copy). */
DATAMUNGE_C_API double* datamunge_linalg_Tensor_f64_data(datamunge_linalg_Tensor* t);
/** @brief The bool elements (0 or 1), or NULL for another dtype. Store only 0 or 1. */
DATAMUNGE_C_API uint8_t* datamunge_linalg_Tensor_bool_data(datamunge_linalg_Tensor* t);

/** @brief Borrow the packed numeric elements of a tensor.
 *  @param t Tensor retaining the storage.
 *  @return A read-only array of double or uint8_t elements according to the dtype,
 *          or NULL for string tensors. Zero-size buffers may also return NULL. */
DATAMUNGE_C_API const void* datamunge_linalg_Tensor_numeric_data(const datamunge_linalg_Tensor* t);

/* ---- element access ---- */

/** @brief Element at a multi-index as a number (bool as 0/1).
 *  @return INVALID_ARGUMENT for a rank mismatch, OUT_OF_RANGE for a bad index,
 *          LOGIC_ERROR for a string tensor. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_at(const datamunge_linalg_Tensor* t, const size_t* index,
                                                            size_t rank, double* value);
/** @brief Sets an element (bool: nonzero is true). Errors as for at(). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_set(datamunge_linalg_Tensor* t, const size_t* index,
                                                             size_t rank, double value);
/** @brief Element of a string tensor (a view valid until the element changes or @p t is freed).
 *  Errors as for at(), with LOGIC_ERROR for a numeric tensor. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_string_at(const datamunge_linalg_Tensor* t,
                                                                   const size_t* index, size_t rank,
                                                                   datamunge_text* value);
/** @brief Sets an element of a string tensor (copied). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_set_string(datamunge_linalg_Tensor* t, const size_t* index,
                                                                    size_t rank, datamunge_text value);
/** @brief at() by row-major position. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_at_flat(const datamunge_linalg_Tensor* t, size_t i,
                                                                 double* value);
/** @brief set() by row-major position. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_set_flat(datamunge_linalg_Tensor* t, size_t i,
                                                                  double value);
/** @brief string_at() by row-major position. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_string_at_flat(const datamunge_linalg_Tensor* t, size_t i,
                                                                        datamunge_text* value);
/** @brief set_string() by row-major position. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_set_string_flat(datamunge_linalg_Tensor* t, size_t i,
                                                                         datamunge_text value);

/* ---- shape operations (every dtype) ---- */

/** @brief Same elements in a new shape of equal total size. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_reshape(const datamunge_linalg_Tensor* t,
                                                                 const size_t* shape, size_t ndim,
                                                                 datamunge_linalg_Tensor** out);
/** @brief 1-d copy. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_flatten(const datamunge_linalg_Tensor* t,
                                                                 datamunge_linalg_Tensor** out);
/** @brief Permutes the axes (output axis i is input axis permutation[i]); @p rank 0 reverses them. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_transpose(const datamunge_linalg_Tensor* t,
                                                                   const size_t* permutation, size_t rank,
                                                                   datamunge_linalg_Tensor** out);
/** @brief Drops every size-1 dimension. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_squeeze(const datamunge_linalg_Tensor* t,
                                                                 datamunge_linalg_Tensor** out);
/** @brief Drops size-1 dimension @p axis. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_squeeze_axis(const datamunge_linalg_Tensor* t, size_t axis,
                                                                      datamunge_linalg_Tensor** out);
/** @brief Inserts a size-1 dimension before @p axis (axis <= ndim). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_expand_dims(const datamunge_linalg_Tensor* t, size_t axis,
                                                                     datamunge_linalg_Tensor** out);
/** @brief Elements start, start + step, ... below stop along @p axis (start <= stop <= dim, step > 0). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_slice(const datamunge_linalg_Tensor* t, size_t axis,
                                                               size_t start, size_t stop, size_t step,
                                                               datamunge_linalg_Tensor** out);
/** @brief The given positions along @p axis, in order (repeats allowed). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_index_select(const datamunge_linalg_Tensor* t, size_t axis,
                                                                      const size_t* indices, size_t count,
                                                                      datamunge_linalg_Tensor** out);
/** @brief Joins tensors of one dtype and rank along an existing axis. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_concatenate(const datamunge_linalg_Tensor* const* tensors,
                                                                     size_t count, size_t axis,
                                                                     datamunge_linalg_Tensor** out);
/** @brief Joins tensors of one shape along a new axis. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_stack(const datamunge_linalg_Tensor* const* tensors,
                                                               size_t count, size_t axis,
                                                               datamunge_linalg_Tensor** out);

/* ---- elementwise arithmetic and comparisons (broadcasting) ---- */

/** @brief Binary operations for datamunge_linalg_Tensor_binary(). */
typedef enum datamunge_linalg_TensorBinaryOp {
  DATAMUNGE_LINALG_TENSOR_ADD,           /**< a + b (float64). */
  DATAMUNGE_LINALG_TENSOR_SUBTRACT,      /**< a - b. */
  DATAMUNGE_LINALG_TENSOR_MULTIPLY,      /**< a * b. */
  DATAMUNGE_LINALG_TENSOR_DIVIDE,        /**< a / b. */
  DATAMUNGE_LINALG_TENSOR_POWER,         /**< pow(a, b). */
  DATAMUNGE_LINALG_TENSOR_EQUAL,         /**< a == b (bool; equal dtypes, strings allowed). */
  DATAMUNGE_LINALG_TENSOR_NOT_EQUAL,     /**< a != b. */
  DATAMUNGE_LINALG_TENSOR_LESS,          /**< a < b (strings: bytewise lexicographic). */
  DATAMUNGE_LINALG_TENSOR_LESS_EQUAL,    /**< a <= b. */
  DATAMUNGE_LINALG_TENSOR_GREATER,       /**< a > b. */
  DATAMUNGE_LINALG_TENSOR_GREATER_EQUAL  /**< a >= b. */
} datamunge_linalg_TensorBinaryOp;

/** @brief Broadcasting binary operation (NumPy rules: trailing dimensions equal or 1). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_binary(const datamunge_linalg_Tensor* a,
                                                                const datamunge_linalg_Tensor* b,
                                                                datamunge_linalg_TensorBinaryOp op,
                                                                datamunge_linalg_Tensor** out);

/** @brief Unary operations for datamunge_linalg_Tensor_unary(); the scalar ones use @p scalar. */
typedef enum datamunge_linalg_TensorUnaryOp {
  DATAMUNGE_LINALG_TENSOR_ADD_SCALAR,      /**< x + scalar. */
  DATAMUNGE_LINALG_TENSOR_SUBTRACT_SCALAR, /**< x - scalar. */
  DATAMUNGE_LINALG_TENSOR_MULTIPLY_SCALAR, /**< x * scalar. */
  DATAMUNGE_LINALG_TENSOR_DIVIDE_SCALAR,   /**< x / scalar. */
  DATAMUNGE_LINALG_TENSOR_POWER_SCALAR,    /**< pow(x, scalar). */
  DATAMUNGE_LINALG_TENSOR_NEGATE,          /**< -x. */
  DATAMUNGE_LINALG_TENSOR_ABS,             /**< fabs(x). */
  DATAMUNGE_LINALG_TENSOR_SQRT,            /**< sqrt(x). */
  DATAMUNGE_LINALG_TENSOR_EXP,             /**< exp(x). */
  DATAMUNGE_LINALG_TENSOR_LOG              /**< log(x). */
} datamunge_linalg_TensorUnaryOp;

/** @brief Elementwise unary operation on a numeric tensor; float64 result. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_unary(const datamunge_linalg_Tensor* t,
                                                               datamunge_linalg_TensorUnaryOp op, double scalar,
                                                               datamunge_linalg_Tensor** out);
/** @brief fn applied to every element of a numeric tensor, in row-major order; float64 result. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_apply(const datamunge_linalg_Tensor* t,
                                                               datamunge_linalg_TensorFn fn, void* userdata,
                                                               datamunge_linalg_Tensor** out);

/* ---- reductions ---- */

/** @brief Whole-tensor reductions for datamunge_linalg_Tensor_reduce(). */
typedef enum datamunge_linalg_TensorReduceOp {
  DATAMUNGE_LINALG_TENSOR_SUM,     /**< Sum (0 when empty). */
  DATAMUNGE_LINALG_TENSOR_MEAN,    /**< Mean (empty: INVALID_ARGUMENT). */
  DATAMUNGE_LINALG_TENSOR_MAX,     /**< Largest element (empty: INVALID_ARGUMENT). */
  DATAMUNGE_LINALG_TENSOR_MIN,     /**< Smallest element (empty: INVALID_ARGUMENT). */
  DATAMUNGE_LINALG_TENSOR_PROD,    /**< Product (1 when empty). */
  DATAMUNGE_LINALG_TENSOR_ARGMAX,  /**< First position of the largest element. */
  DATAMUNGE_LINALG_TENSOR_ARGMIN,  /**< First position of the smallest element. */
  DATAMUNGE_LINALG_TENSOR_ALL,     /**< 1 when no element is zero. */
  DATAMUNGE_LINALG_TENSOR_ANY      /**< 1 when some element is nonzero. */
} datamunge_linalg_TensorReduceOp;

/** @brief Reduces a numeric tensor to one number (positions and booleans as doubles). */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_reduce(const datamunge_linalg_Tensor* t,
                                                                datamunge_linalg_TensorReduceOp op, double* result);
/** @brief Reduces along @p axis (SUM, MEAN, MAX, MIN, PROD, ARGMAX or ARGMIN); float64 result,
 *         with the axis kept as size 1 when @p keepdims is nonzero. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_reduce_axis(const datamunge_linalg_Tensor* t,
                                                                     datamunge_linalg_TensorReduceOp op, size_t axis,
                                                                     int keepdims, datamunge_linalg_Tensor** out);

/* ---- linear algebra ---- */

/** @brief Inner product of two numeric 1-d tensors of equal length. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_dot(const datamunge_linalg_Tensor* a,
                                                             const datamunge_linalg_Tensor* b, double* result);
/** @brief Outer product of two numeric 1-d tensors: [m, n] float64. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_outer(const datamunge_linalg_Tensor* a,
                                                               const datamunge_linalg_Tensor* b,
                                                               datamunge_linalg_Tensor** out);

/* ---- printing ---- */

/** @brief "Tensor(shape=[...], dtype=...)" and a newline, then up to @p max_elements elements
 *         (numbers as printf "%g", strings quoted) and a "... (N more)" note.
 *  @param t The tensor.
 *  @param max_elements Most elements to print.
 *  @param text Receives the string, released with datamunge_free().
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_Tensor_to_string(const datamunge_linalg_Tensor* t,
                                                                   size_t max_elements, char** text);

DATAMUNGE_C_END

#endif /* DATAMUNGE_LINALG_TENSOR_H */
