/** @file segmentation_losses.h
 *  @brief Native segmentation objectives and detached boundary distances. */
#ifndef DATAMUNGE_NN_SEGMENTATION_LOSSES_H
#define DATAMUNGE_NN_SEGMENTATION_LOSSES_H

#include <datamunge/nn/ops.h>
#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief Slots for recorded segmentation losses and their tensor adapters. */
enum {
  DATAMUNGE_NN_SEGMENTATION_INPUT,     /**< Probabilities. */
  DATAMUNGE_NN_SEGMENTATION_TARGET,    /**< Labels or signed distances. */
  DATAMUNGE_NN_SEGMENTATION_RESULT,    /**< Final loss or class view. */
  DATAMUNGE_NN_SEGMENTATION_SLOTS = 19 /**< Inputs, results and scratch values. */
};

/** @brief Primitive tensor operations for segmentation objectives. */
typedef enum datamunge_nn_SegmentationOp {
  DATAMUNGE_NN_SEGMENTATION_FLATTEN,   /**< Reshape a as a vector. */
  DATAMUNGE_NN_SEGMENTATION_COLUMN,    /**< Flatten all but extent classes, then select index. */
  DATAMUNGE_NN_SEGMENTATION_GE_NUMBER, /**< Compare a greater than or equal to number. */
  DATAMUNGE_NN_SEGMENTATION_LE_NUMBER, /**< Compare a less than or equal to number. */
  DATAMUNGE_NN_SEGMENTATION_LT_NUMBER, /**< Compare a less than number. */
  DATAMUNGE_NN_SEGMENTATION_EQ_NUMBER, /**< Compare a equal to number. */
  DATAMUNGE_NN_SEGMENTATION_AND,       /**< Logical intersection of a and b. */
  DATAMUNGE_NN_SEGMENTATION_ALL,       /**< Reduce every predicate to a scalar. */
  DATAMUNGE_NN_SEGMENTATION_CAST_LIKE, /**< Cast a to the dtype of b. */
  DATAMUNGE_NN_SEGMENTATION_FLOAT_SORT_INPUT, /**< Detach a and cast to Float32 for sorting. */
  DATAMUNGE_NN_SEGMENTATION_ADD,              /**< Add a and b. */
  DATAMUNGE_NN_SEGMENTATION_SUBTRACT,         /**< Subtract b from a. */
  DATAMUNGE_NN_SEGMENTATION_MULTIPLY,         /**< Multiply a and b. */
  DATAMUNGE_NN_SEGMENTATION_DIVIDE,           /**< Divide a by b. */
  DATAMUNGE_NN_SEGMENTATION_ADD_NUMBER,       /**< Add number to a. */
  DATAMUNGE_NN_SEGMENTATION_NUMBER_SUB,       /**< Subtract a from number. */
  DATAMUNGE_NN_SEGMENTATION_SCALE_LEFT,       /**< Multiply number times a. */
  DATAMUNGE_NN_SEGMENTATION_SCALE_RIGHT,      /**< Multiply a times number. */
  DATAMUNGE_NN_SEGMENTATION_DIVIDE_NUMBER,    /**< Divide a by number. */
  DATAMUNGE_NN_SEGMENTATION_SUM,              /**< Sum all elements. */
  DATAMUNGE_NN_SEGMENTATION_MEAN,             /**< Average all elements. */
  DATAMUNGE_NN_SEGMENTATION_ABS,              /**< Absolute value of each element. */
  DATAMUNGE_NN_SEGMENTATION_SORT_DESC,        /**< Stable descending order of a. */
  DATAMUNGE_NN_SEGMENTATION_GATHER,           /**< Gather a with indices b. */
  DATAMUNGE_NN_SEGMENTATION_CUMSUM,           /**< Cumulative sum along axis zero. */
  DATAMUNGE_NN_SEGMENTATION_FULL,      /**< Create a scalar with the dtype of a and value number. */
  DATAMUNGE_NN_SEGMENTATION_MAXIMUM,   /**< Elementwise maximum of a and b. */
  DATAMUNGE_NN_SEGMENTATION_ZEROS_ONE, /**< Create a one-element zero vector with dtype of a. */
  DATAMUNGE_NN_SEGMENTATION_PREFIX,    /**< Select the first extent entries of a. */
  DATAMUNGE_NN_SEGMENTATION_CONCAT,    /**< Concatenate a then b along axis zero. */
  DATAMUNGE_NN_SEGMENTATION_DETACH     /**< Return a without recording its history. */
} datamunge_nn_SegmentationOp;

/** @brief One instruction for a segmentation loss backend. */
typedef struct datamunge_nn_SegmentationStep {
  datamunge_nn_SegmentationOp op;     /**< Primitive to execute. */
  size_t                      dest;   /**< Result slot, possibly an operand. */
  size_t                      a;      /**< First tensor operand. */
  size_t                      b;      /**< Second tensor operand. */
  int64_t                     extent; /**< Class count or prefix length. */
  int64_t                     index;  /**< Class index when selecting a column. */
  double                      number; /**< Scalar argument when used. */
} datamunge_nn_SegmentationStep;

/** @brief Synchronous operations and caller-owned Tensor slots. */
typedef struct datamunge_nn_SegmentationBackend {
  void* user; /**< Opaque pointer passed to callbacks. */
  /** @brief Read dimensions and dtype, using dtype -1 for an undefined tensor. */
  datamunge_status (*layout)(void* user, size_t slot, datamunge_nn_FormulaLayout* out);
  /** @brief Execute a step, reading operands before replacing dest. */
  datamunge_status (*apply)(void* user, const datamunge_nn_SegmentationStep* step);
  /** @brief Read one Boolean or numeric scalar as double. */
  datamunge_status (*scalar)(void* user, size_t slot, double* out);
} datamunge_nn_SegmentationBackend;

/** @brief Validate probabilities [...,classes] and aligned integer labels.
 *  @param backend Tensor primitives with probabilities and labels in the input slots.
 *  @param classes Number of classes, at least two.
 *  @return DATAMUNGE_OK or the first geometry, probability or callback error.
 *  @par Example
 *  @code{.c}
 *  // With two classes in the configured backend:
 *  datamunge_nn_segmentation_validate(&backend, 2);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_segmentation_validate(const datamunge_nn_SegmentationBackend* backend, int classes);

/** @brief Read a flat class column while retaining the tensor backend's view semantics.
 *  @param backend Tensor primitives with probabilities in INPUT.
 *  @param classes Trailing class count.
 *  @param index Class index.
 *  @return DATAMUNGE_OK with RESULT holding the view, or a backend error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_segmentation_column(&backend, 2, 1);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_segmentation_column(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes,
    int                                     index);

/** @brief Average soft Tversky overlap over the selected classes.
 *  @param backend Tensor primitives with probabilities and labels.
 *  @param classes Number of classes, at least two.
 *  @param alpha Nonnegative false-positive weight.
 *  @param beta Nonnegative false-negative weight.
 *  @param first_class First included class.
 *  @param epsilon Positive smoothing.
 *  @return DATAMUNGE_OK with a scalar in RESULT, or the first error.
 *  @see https://arxiv.org/abs/1706.05721
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_soft_tversky_loss(&backend, 2, .3, .7, 1, 1e-6);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_soft_tversky_loss(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes,
    double                                  alpha,
    double                                  beta,
    int                                     first_class,
    double                                  epsilon);

/** @brief Average soft Dice loss, with equal false-positive and false-negative weights.
 *  @param backend Tensor primitives with probabilities and labels.
 *  @param classes Number of classes, at least two.
 *  @param first_class First included class.
 *  @param epsilon Positive smoothing.
 *  @return DATAMUNGE_OK with a scalar in RESULT, or the first error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_soft_dice_loss(&backend, 2, 1, 1e-6);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_soft_dice_loss(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes,
    int                                     first_class,
    double                                  epsilon);

/** @brief Average the sorted Jaccard surrogates over present selected classes.
 *  @param backend Tensor primitives with probabilities and labels.
 *  @param classes Number of classes, at least two.
 *  @param first_class First included class.
 *  @return DATAMUNGE_OK with a scalar in RESULT, or the first error.
 *  @see https://arxiv.org/abs/1705.08790
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_lovasz_softmax_loss(&backend, 2, 1);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_lovasz_softmax_loss(
    const datamunge_nn_SegmentationBackend* backend,
    int                                     classes,
    int                                     first_class);

/** @brief Average foreground probability times a detached signed distance.
 *  @param backend Tensor primitives with foreground probabilities and signed distances.
 *  @return DATAMUNGE_OK with a scalar in RESULT, or the first error.
 *  @see https://arxiv.org/abs/1812.07032
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_boundary_loss(&backend);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_boundary_loss(const datamunge_nn_SegmentationBackend* backend);

/** @brief Borrow a signed-stride CPU tensor for detached distance preprocessing. */
typedef struct datamunge_nn_SegmentationView {
  const void*               storage; /**< Origin of the underlying CPU storage. */
  datamunge_nn_TensorLayout layout;  /**< Tensor geometry. Rank SIZE_MAX means undefined. */
  bool                      host;    /**< Whether the storage resides on the CPU. */
} datamunge_nn_SegmentationView;

/** @brief Compute min_j(cost[j] + (i-j)^2) in the legacy tensor precision.
 *  @param input Floating cost vector. Finite values and positive infinity are allowed.
 *  @param out Receives owned Float64 values, or NULL for an empty vector. Release with
 * datamunge_free().
 *  @return DATAMUNGE_OK or the first input, layout or allocation error.
 *  @par Example
 *  @code{.c}
 *  const float costs[] = {0, 10, 10};
 *  const int64_t shape[] = {3};
 *  const datamunge_nn_SegmentationView input = {
 *      costs, {shape, NULL, 1, 0, sizeof costs, DATAMUNGE_NN_FLOAT32}, true};
 *  double* distances;
 *  datamunge_nn_segmentation_squared_distance_1d(input, &distances); // {0, 1, 4}
 *  datamunge_free(distances);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_segmentation_squared_distance_1d(datamunge_nn_SegmentationView input, double** out);

/** @brief Compute squared Euclidean distances to the true sites in a Boolean grid.
 *  @param input Nonempty Boolean matrix.
 *  @param out Receives an owned packed Float64 matrix. Release with datamunge_free().
 *  @return DATAMUNGE_OK or the first input, layout or allocation error.
 *  @see https://theoryofcomputing.org/articles/v008a019/
 *  @par Example
 *  @code{.c}
 *  // With a Boolean seed matrix:
 *  double* distances;
 *  datamunge_nn_segmentation_squared_distance_2d(seeds, &distances);
 *  datamunge_free(distances);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_segmentation_squared_distance_2d(datamunge_nn_SegmentationView input, double** out);

/** @brief Build signed maps for all foreground classes with zero at void pixels.
 *  @param input Nonempty integer [N,H,W] label mask.
 *  @param classes Total classes including background.
 *  @param out Receives owned Float32 [N,H,W,classes-1] maps. Release with datamunge_free().
 *  @return DATAMUNGE_OK or the first input, layout or allocation error.
 *  @par Example
 *  @code{.c}
 *  // With the batch of label masks in labels:
 *  float* maps;
 *  datamunge_nn_segmentation_signed_boundary_distances(labels, 2, &maps);
 *  datamunge_free(maps);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_segmentation_signed_boundary_distances(
    datamunge_nn_SegmentationView input,
    int                           classes,
    float**                       out);

DATAMUNGE_C_END
#endif
