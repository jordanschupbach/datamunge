/** @file reduce.h
 *  @brief CPU reduction and scan kernels for packed tensor axes. */
#ifndef DATAMUNGE_NN_REDUCE_H
#define DATAMUNGE_NN_REDUCE_H

#include <datamunge/base/status.h>
#include <datamunge/nn/dtype.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Operation applied along each logical row of an axis reduction. */
typedef enum datamunge_nn_ReduceOp {
  DATAMUNGE_NN_SUM,          /**< Sum, zero for an empty row. */
  DATAMUNGE_NN_PRODUCT,      /**< Product, one for an empty row. */
  DATAMUNGE_NN_MAXIMUM,      /**< NaN-propagating maximum. */
  DATAMUNGE_NN_MINIMUM,      /**< NaN-propagating minimum. */
  DATAMUNGE_NN_ANY,          /**< Nonzero predicate combined with OR. */
  DATAMUNGE_NN_ALL,          /**< Nonzero predicate combined with AND. */
  DATAMUNGE_NN_COUNT_NONZERO /**< Count elements unequal to zero. */
} datamunge_nn_ReduceOp;

/** @brief Geometry of a reduction grouped into kept and reduced axes. */
typedef struct datamunge_nn_ReducePlan {
  int64_t rows;     /**< Product of kept dimensions. */
  int64_t width;    /**< Product of reduced dimensions. */
  size_t  kept;     /**< Number of kept axes at the beginning of the permutation. */
  bool    leading;  /**< At least one reduced axis, and all are leading axes. */
  bool    trailing; /**< All reduced axes are trailing axes. */
} datamunge_nn_ReducePlan;

/** @brief Form metadata for packed reduction, with kept axes before reduced axes.
 *  @param shape Borrowed input shape.
 *  @param strides Borrowed input strides in elements.
 *  @param rank Number of input axes.
 *  @param axes Borrowed strictly increasing axis indices.
 *  @param count Number of reduced axes; zero selects no axes.
 *  @param perm_shape Independent output of rank permuted dimensions.
 *  @param perm_strides Independent output of rank permuted strides.
 *  @param keep_shape Independent output of rank dimensions, with reduced axes set to one.
 *  @param out Size and layout flags for the permutation.
 *  @return DATAMUNGE_OK or a shape, argument or element count error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_reduce_plan(
    const int64_t*           shape,
    const int64_t*           strides,
    size_t                   rank,
    const int64_t*           axes,
    size_t                   count,
    int64_t*                 perm_shape,
    int64_t*                 perm_strides,
    int64_t*                 keep_shape,
    datamunge_nn_ReducePlan* out);

/** @brief Reduce each packed row while preserving the input axis's reduction order.
 *  @param input Packed elements, in row-major order unless columns is true.
 *  @param output Disjoint buffer of rows results. Boolean sums, boolean products, and
 *                count-nonzero have Int64 results. Any and all have Bool results.
 *  @param dtype Input datamunge_nn_DType code.
 *  @param rows Number of results.
 *  @param width Number of elements per result.
 *  @param columns When true the physical layout is [width, rows].
 *  @param operation Reduction to apply.
 *  @return DATAMUNGE_OK or a dtype, extent, workspace or scheduler error.
 *  @par Example
 *  @code
 *  const float values[] = {1, 2, 3, 4};
 *  float sums[2];
 *  datamunge_nn_reduce_packed(values, sums, DATAMUNGE_NN_FLOAT32, 2, 2, false, DATAMUNGE_NN_SUM);
 *  // sums is {3, 7}
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_reduce_packed(
    const void*           input,
    void*                 output,
    int                   dtype,
    int64_t               rows,
    int64_t               width,
    bool                  columns,
    datamunge_nn_ReduceOp operation);

/** @brief Find the first extreme position of each packed row. A NaN wins over numbers.
 *  @param input Packed input with rows times width elements.
 *  @param output Disjoint buffer of rows signed 64-bit positions.
 *  @param dtype A datamunge_nn_DType code.
 *  @param rows Number of rows.
 *  @param width Elements per row, positive.
 *  @param maximum True for argmax, false for argmin.
 *  @return DATAMUNGE_OK or an argument, extent or scheduler error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_arg_reduce_packed(
    const void* input,
    int64_t*    output,
    int         dtype,
    int64_t     rows,
    int64_t     width,
    bool        maximum);

/** @brief Compute an inclusive or exclusive sum over each packed input row.
 *  @param input Packed values.
 *  @param output Disjoint packed values of the same layout. Bool inputs produce Int64 output.
 *  @param dtype An input datamunge_nn_DType code.
 *  @param rows Number of rows.
 *  @param width Number of elements per row.
 *  @param columns True for transposed storage of the input and output.
 *  @param exclusive Write the sum before consuming the element.
 *  @param reverse Scan from the end of each row.
 *  @return DATAMUNGE_OK or a dtype, extent or scheduler error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_cumsum_packed(
    const void* input,
    void*       output,
    int         dtype,
    int64_t     rows,
    int64_t     width,
    bool        columns,
    bool        exclusive,
    bool        reverse);

/** @brief Normalize each packed float row into softmax or log-softmax values.
 *  @param input Packed Float32 or Float64 rows.
 *  @param output Disjoint packed rows with the same dtype.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param rows Number of rows.
 *  @param width Positive row length.
 *  @param logarithmic True for log-softmax.
 *  @return DATAMUNGE_OK or an argument, extent or scheduler error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_softmax_packed(
    const void* input,
    void*       output,
    int         dtype,
    int64_t     rows,
    int64_t     width,
    bool        logarithmic);

/** @brief Apply the softmax vector-Jacobian product to packed rows.
 *  @param seed Packed gradient rows.
 *  @param probabilities Packed softmax output of the same shape and dtype.
 *  @param output Disjoint result buffer.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param rows Number of rows.
 *  @param width Positive row length.
 *  @return DATAMUNGE_OK or an argument, extent or scheduler error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_softmax_vjp_packed(
    const void* seed,
    const void* probabilities,
    void*       output,
    int         dtype,
    int64_t     rows,
    int64_t     width);

/** @brief Normalize reduction axes and sort them in increasing order.
 *  @param rank Tensor rank.
 *  @param axes Borrowed indices, or NULL with count zero.
 *  @param count Number of requested axes. Zero means all axes.
 *  @param operation Operation name for error messages.
 *  @param out Disjoint buffer of count entries, or rank entries when count is zero.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_reduce_axes(
    size_t         rank,
    const int64_t* axes,
    size_t         count,
    const char*    operation,
    int64_t*       out);

/** @brief Count elements covered by a normalized set of axes.
 *  @param shape Original dimensions.
 *  @param rank Number of dimensions.
 *  @param axes Borrowed axis indices.
 *  @param count Number of axes.
 *  @param operation Name for an empty-axis error, or NULL to count zero elements.
 *  @param out Receives the element count.
 *  @return DATAMUNGE_OK or an argument or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_reduce_elements(
    const int64_t* shape,
    size_t         rank,
    const int64_t* axes,
    size_t         count,
    const char*    operation,
    int64_t*       out);

/** @brief Move one axis to the end, preserving order elsewhere.
 *  @param rank Number of axes.
 *  @param axis Normalized axis to move.
 *  @param permutation Disjoint buffer of rank entries.
 *  @param inverse Disjoint buffer of rank entries.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_reduce_axis_last(size_t rank, size_t axis, int64_t* permutation, int64_t* inverse);

/** @brief Tensor operation compositions whose gradients are recorded by a backend. */
typedef enum datamunge_nn_ReduceFormula {
  DATAMUNGE_NN_REDUCE_MEAN,          /**< Sum divided by the reduced extent. */
  DATAMUNGE_NN_REDUCE_VARIANCE,      /**< Mean of squared deviations. */
  DATAMUNGE_NN_REDUCE_STD_DEV,       /**< Square root of the variance. */
  DATAMUNGE_NN_REDUCE_NORM,          /**< Square root of the sum of squares. */
  DATAMUNGE_NN_REDUCE_LOGSUMEXP,     /**< Shifted logarithm of a sum of exponentials. */
  DATAMUNGE_NN_REDUCE_SOFTMAX,       /**< Exponential normalization. */
  DATAMUNGE_NN_REDUCE_LOGSOFTMAX,    /**< Logarithmic normalization. */
  DATAMUNGE_NN_REDUCE_EXTREMUM_VJP,  /**< Divide a gradient evenly across tied extrema. */
  DATAMUNGE_NN_REDUCE_PRODUCT_VJP,   /**< Product of all other factors, handling zeros. */
  DATAMUNGE_NN_REDUCE_SOFTMAX_VJP,   /**< Differentiable softmax VJP. */
  DATAMUNGE_NN_REDUCE_LOGSOFTMAX_VJP /**< Differentiable log-softmax VJP. */
} datamunge_nn_ReduceFormula;

/** @brief Primitive tensor operation in a composed reduction. */
typedef enum datamunge_nn_ReducePrimitive {
  DATAMUNGE_NN_REDUCE_OP_FLOAT,        /**< Cast a to the corresponding floating dtype. */
  DATAMUNGE_NN_REDUCE_OP_SUM,          /**< Sum a along the selected axes. */
  DATAMUNGE_NN_REDUCE_OP_MEAN,         /**< Mean of a along the selected axes. */
  DATAMUNGE_NN_REDUCE_OP_MAX,          /**< Maximum of a along the selected axes. */
  DATAMUNGE_NN_REDUCE_OP_PRODUCT,      /**< Product of a along the selected axes. */
  DATAMUNGE_NN_REDUCE_OP_COUNT_DIV,    /**< Divide a by a scalar in its dtype, using number. */
  DATAMUNGE_NN_REDUCE_OP_ADD,          /**< Add a and b. */
  DATAMUNGE_NN_REDUCE_OP_SUB,          /**< Subtract b from a. */
  DATAMUNGE_NN_REDUCE_OP_MUL,          /**< Multiply a and b. */
  DATAMUNGE_NN_REDUCE_OP_DIV,          /**< Divide a by b. */
  DATAMUNGE_NN_REDUCE_OP_SQUARE,       /**< Square a. */
  DATAMUNGE_NN_REDUCE_OP_SQRT,         /**< Take square root of a. */
  DATAMUNGE_NN_REDUCE_OP_EXP,          /**< Exponentiate a. */
  DATAMUNGE_NN_REDUCE_OP_LOG,          /**< Take the natural logarithm of a. */
  DATAMUNGE_NN_REDUCE_OP_DETACH,       /**< Detach a before using it in a nondifferentiable step. */
  DATAMUNGE_NN_REDUCE_OP_IS_FINITE,    /**< Test whether a is finite. */
  DATAMUNGE_NN_REDUCE_OP_EQUAL,        /**< Test a and b for equality. */
  DATAMUNGE_NN_REDUCE_OP_EQUAL_SCALAR, /**< Compare a to number. */
  DATAMUNGE_NN_REDUCE_OP_CAST_LIKE,    /**< Cast a to b's dtype. */
  DATAMUNGE_NN_REDUCE_OP_CAST_INT64,   /**< Cast a to Int64. */
  DATAMUNGE_NN_REDUCE_OP_WHERE_ELSE,   /**< Select b when a is true, otherwise number. */
  DATAMUNGE_NN_REDUCE_OP_WHERE_THEN,   /**< Select number when a is true, otherwise b. */
  DATAMUNGE_NN_REDUCE_OP_WHERE,        /**< Select between tensors b and c using mask a. */
  DATAMUNGE_NN_REDUCE_OP_RESHAPE,      /**< Reshape a to the backend's keep-dimensions shape. */
  DATAMUNGE_NN_REDUCE_OP_BROADCAST,    /**< Broadcast a to the original input shape. */
  DATAMUNGE_NN_REDUCE_OP_SQUEEZE       /**< Remove the selected axes from a. */
} datamunge_nn_ReducePrimitive;

/** @brief One tensor primitive with its operands and recording options. */
typedef struct datamunge_nn_ReduceStep {
  datamunge_nn_ReducePrimitive op;       /**< Primitive to run. */
  size_t                       a;        /**< First operand slot. */
  size_t                       b;        /**< Second operand slot. */
  size_t                       c;        /**< Third operand slot for tensor selection. */
  double                       number;   /**< Scalar operand for scalar primitives. */
  bool                         keepdims; /**< Retain reduced axes when performing a reduction. */
  bool                         no_grad;  /**< Disable recording for this primitive. */
} datamunge_nn_ReduceStep;

/** @brief Workspace size for a composed reduction. */
enum { DATAMUNGE_NN_REDUCE_SLOTS = 24 /**< Input and temporary tensor slots. */ };

/** @brief Synchronous tensor operations over caller-owned values.
 *
 *  Slot 0 holds the original input except for softmax VJPs, where it holds the
 *  incoming gradient. Softmax VJPs also use slot 1 for the forward output.
 *  The extremum and product VJPs use slots 0, 1, and 2 for original input,
 *  forward output and incoming gradient respectively. Store each primitive
 *  in the destination provided by the scheduler. The backend owns stored
 *  tensors and releases its workspace after either success or error. */
typedef struct datamunge_nn_ReduceBackend {
  void* user; /**< Backend state, including the selected axes and tensor shapes. */
  datamunge_status (*apply)(void* user, size_t dest, datamunge_nn_ReduceStep step);
  /**< Evaluate a step with the requested recording policy and store its output. */
  void (*discard)(void* user, size_t slot);
  /**< Optional. Release a temporary after its final use without changing diagnostics. */
} datamunge_nn_ReduceBackend;

/** @brief Execute a composite reduction or differentiable backward composition.
 *  @param formula Formula to evaluate.
 *  @param backend Borrowed tensor primitives and workspace of DATAMUNGE_NN_REDUCE_SLOTS slots.
 *  @param keepdims Whether to retain reduced axes in a forward reduction.
 *  @param count Number of reduced elements for the mean, unused by other formulas.
 *  @param out Receives the output slot after successful evaluation.
 *  @return DATAMUNGE_OK or an argument, workspace, or backend error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_reduce_formula(
    datamunge_nn_ReduceFormula        formula,
    const datamunge_nn_ReduceBackend* backend,
    bool                              keepdims,
    int64_t                           count,
    size_t*                           out);

DATAMUNGE_C_END
#endif
