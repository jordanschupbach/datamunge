/** @file coo.h
 *  @brief Rectangular multiplication from sparse COO entries. */
#ifndef DATAMUNGE_NN_COO_H
#define DATAMUNGE_NN_COO_H

#include <datamunge/nn/ops.h>
#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief COO operands and dimensions borrowed for a multiplication. */
typedef struct datamunge_nn_CooProblem {
  const void*               coordinates;       /**< CPU storage origin for sparse indices. */
  datamunge_nn_TensorLayout coordinate_layout; /**< Signed strides, dimensions, and index dtype. */
  bool                      coordinates_defined; /**< Whether the coordinate operand is present. */
  bool coordinates_cpu;                 /**< Whether the coordinate storage resides on the host. */
  datamunge_nn_FormulaLayout weights;   /**< One floating value per coordinate. */
  datamunge_nn_FormulaLayout features;  /**< Dense feature matrix. */
  int64_t                    rows;      /**< Number of rows of the original sparse matrix. */
  int64_t                    columns;   /**< Number of columns of the original sparse matrix. */
  bool                       transpose; /**< Use each edge in the reverse direction. */
} datamunge_nn_CooProblem;

/** @brief Tensor operations following native COO validation. */
typedef enum datamunge_nn_CooOp {
  DATAMUNGE_NN_COO_SELECT_SOURCE,   /**< Retain the source vector from coordinate column first. */
  DATAMUNGE_NN_COO_SELECT_RECEIVER, /**< Retain the receiver vector from coordinate column first. */
  DATAMUNGE_NN_COO_GATHER,          /**< Gather the feature rows at the source indices. */
  DATAMUNGE_NN_COO_EXPAND_WEIGHTS,  /**< Add a singleton feature axis to the weights. */
  DATAMUNGE_NN_COO_SCALE_MESSAGES,  /**< Multiply gathered feature rows by the expanded weights. */
  DATAMUNGE_NN_COO_ZEROS,     /**< Allocate a zero result of shape [first, second] like features. */
  DATAMUNGE_NN_COO_ACCUMULATE /**< Accumulate message rows into the result at receiver indices. */
} datamunge_nn_CooOp;

/** @brief Synchronous tensor primitives for the native COO formula. */
typedef struct datamunge_nn_CooBackend {
  void* user; /**< Caller workspace with weights, coordinates, and features. */
  /** @brief Execute an operation, with first and second used as described by the operation. */
  datamunge_status (*apply)(void* user, datamunge_nn_CooOp op, int64_t first, int64_t second);
} datamunge_nn_CooBackend;

/** @brief Validate COO coordinates and scatter weighted feature rows.
 *  Duplicate receivers accumulate in entry order. Coordinate validation rejects negative indices
 *  before any backend operations.
 *  @param problem Sparse and dense metadata and the borrowed coordinate buffer.
 *  @param backend Primitives that read input tensors and retain the result.
 *  @return DATAMUNGE_OK, a shape, range or storage error, or the first backend failure.
 *  @par Example
 *  @code{.c}
 *  // Given a configured problem and backend:
 *  datamunge_nn_coo_matmul(&problem, &backend);
 *  @endcode
 *  @par References
 *  - TensorFlow, SparseTensorDenseMatMul.
 *    https://www.tensorflow.org/api_docs/python/tf/raw_ops/SparseTensorDenseMatMul
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_coo_matmul(
    const datamunge_nn_CooProblem* problem,
    const datamunge_nn_CooBackend* backend);

DATAMUNGE_C_END
#endif
