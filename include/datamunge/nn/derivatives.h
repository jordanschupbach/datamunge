/** @file derivatives.h
 *  @brief Reverse-mode orchestration for derivative products and matrices.
 *  C++: derivatives.hpp. */
#ifndef DATAMUNGE_NN_DERIVATIVES_H
#define DATAMUNGE_NN_DERIVATIVES_H

#include <datamunge/base/status.h>
#include <datamunge/nn/dtype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A tensor value in the caller's backend. NULL denotes an absent value. */
typedef void* datamunge_nn_DerivativeValue;

/** @brief The derivative to compute through the backend. */
typedef enum datamunge_nn_DerivativeKind {
  DATAMUNGE_NN_VJP,      /**< Vector-Jacobian product. */
  DATAMUNGE_NN_JVP,      /**< Jacobian-vector product. */
  DATAMUNGE_NN_JACOBIAN, /**< Full Jacobian, with one row per flattened output element. */
  DATAMUNGE_NN_HESSIAN,  /**< Full Hessian of a scalar-valued function. */
  DATAMUNGE_NN_HVP       /**< Hessian-vector product. */
} datamunge_nn_DerivativeKind;

/** @brief Borrowed shape metadata for one value. */
typedef struct datamunge_nn_DerivativeShape {
  const int64_t* axes; /**< Dimension lengths, valid while the value is alive. */
  size_t         rank; /**< Number of dimensions. Zero denotes a scalar. */
} datamunge_nn_DerivativeShape;

/** @brief Shapes and recording attributes for a zero tensor. */
typedef enum datamunge_nn_DerivativeZeros {
  DATAMUNGE_NN_DERIVATIVE_ZEROS_LIKE, /**< Same shape, dtype and context as the source. */
  DATAMUNGE_NN_DERIVATIVE_ZERO_LEAF,  /**< Same layout, requiring gradients. */
  DATAMUNGE_NN_DERIVATIVE_FLAT_ZEROS  /**< Packed host row with the source dtype and element count.
                                       */
} datamunge_nn_DerivativeZeros;

/** @brief Numerical tensor operations and user evaluation for the native derivative algorithm.
 *
 *  Callbacks take borrowed values. A callback that returns a value must take
 *  a new owned reference even if it aliases an argument. On error it leaves the
 *  output untouched. Gradient may return NULL for an unused input. Release
 *  must preserve any pending diagnostic. The callbacks are invoked synchronously.
 */
typedef struct datamunge_nn_DerivativeBackend {
  void* user; /**< Context supplied to every callback. */
  datamunge_status (
      *leaf)(void* user, datamunge_nn_DerivativeValue x, datamunge_nn_DerivativeValue* out);
  /**< Clone x as a fresh differentiable leaf. */
  datamunge_status (
      *eval)(void* user, datamunge_nn_DerivativeValue x, datamunge_nn_DerivativeValue* out);
  /**< Invoke the user's function. */
  datamunge_status (
      *shape)(void* user, datamunge_nn_DerivativeValue x, datamunge_nn_DerivativeShape* out);
  /**< Borrow the tensor's shape. */
  datamunge_status (*count)(void* user, datamunge_nn_DerivativeValue x, int64_t* out);
  /**< Return the logical element count. */
  datamunge_status (*tracked)(void* user, datamunge_nn_DerivativeValue x, bool* out);
  /**< Whether x requires a gradient. */
  datamunge_status (
      *detach)(void* user, datamunge_nn_DerivativeValue x, datamunge_nn_DerivativeValue* out);
  /**< Separate the value from its recorded history. */
  datamunge_status (*zeros)(
      void*                         user,
      datamunge_nn_DerivativeValue  x,
      datamunge_nn_DerivativeZeros  kind,
      datamunge_nn_DerivativeValue* out);
  /**< Create zeros with the specified layout and recording attribute. */
  datamunge_status (*reshape)(
      void*                         user,
      datamunge_nn_DerivativeValue  x,
      const int64_t*                axes,
      size_t                        rank,
      datamunge_nn_DerivativeValue* out);
  /**< Reshape, retaining any tracked history. */
  datamunge_status (*basis)(
      void*                         user,
      datamunge_nn_DerivativeValue  x,
      int64_t                       index,
      datamunge_nn_DerivativeValue* out);
  /**< Create a host seed shaped like x with a one at the flattened index. */
  datamunge_status (*gradient)(
      void*                         user,
      datamunge_nn_DerivativeValue  y,
      datamunge_nn_DerivativeValue  x,
      datamunge_nn_DerivativeValue  seed,
      bool                          create_graph,
      bool                          retain_graph,
      datamunge_nn_DerivativeValue* out);
  /**< Differentiate y in x with a possibly absent seed. Unused x is allowed. */
  datamunge_status (*inner)(
      void*                         user,
      datamunge_nn_DerivativeValue  a,
      datamunge_nn_DerivativeValue  b,
      datamunge_nn_DerivativeValue* out);
  /**< Return sum(a * b) with its recorded history when enabled. */
  datamunge_status (*stack)(
      void*                               user,
      const datamunge_nn_DerivativeValue* rows,
      size_t                              count,
      datamunge_nn_DerivativeValue*       out);
  /**< Stack the flattened rows along axis zero. Handles may repeat. */
  void (*release)(
      void*                        user,
      datamunge_nn_DerivativeValue value); /**< Release one owned reference. */
} datamunge_nn_DerivativeBackend;

/** @brief Execute a derivative using a caller-provided differentiable tensor backend.
 *  The original point and direction are borrowed. Only product operators require a direction.
 *  @param kind Derivative to compute.
 *  @param backend Borrowed callback table, with each field supplied.
 *  @param x Evaluation point.
 *  @param direction Cotangent for VJP, tangent for JVP or HVP, otherwise NULL.
 *  @param out Receives one owned value on success. Release it via the backend.
 *  @return DATAMUNGE_OK or an argument, length, callback or allocation error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_derivative(
    datamunge_nn_DerivativeKind           kind,
    const datamunge_nn_DerivativeBackend* backend,
    datamunge_nn_DerivativeValue          x,
    datamunge_nn_DerivativeValue          direction,
    datamunge_nn_DerivativeValue*         out);

/** @brief Write a packed default-host one-hot derivative seed.
 *  @param dtype Element representation.
 *  @param count Number of elements.
 *  @param index Flattened index receiving one.
 *  @param out Disjoint writable storage of count elements.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double seed[3];
 *  datamunge_nn_derivative_seed(DATAMUNGE_NN_FLOAT64, 3, 1, seed);
 *  // seed is {0.0, 1.0, 0.0}.
 *  @endcode */
DATAMUNGE_C_API datamunge_status
datamunge_nn_derivative_seed(int dtype, int64_t count, int64_t index, void* out);

DATAMUNGE_C_END
#endif
