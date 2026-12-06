/** @file attention_variants.h
 *  @brief Kernel attention, random features, local masking and attention entropy. */
#ifndef DATAMUNGE_NN_ATTENTION_VARIANTS_H
#define DATAMUNGE_NN_ATTENTION_VARIANTS_H

#include <datamunge/nn/shape.h>

DATAMUNGE_C_BEGIN

/** @brief Caller workspace slots for attention variant formulas. */
typedef enum datamunge_nn_VariantSlot {
  DATAMUNGE_NN_VARIANT_X,    /**< Query, input samples, or attention weights. */
  DATAMUNGE_NN_VARIANT_Y,    /**< Key or random projection. */
  DATAMUNGE_NN_VARIANT_Z,    /**< Values. */
  DATAMUNGE_NN_VARIANT_A,    /**< Temporary result. */
  DATAMUNGE_NN_VARIANT_B,    /**< Temporary result. */
  DATAMUNGE_NN_VARIANT_C,    /**< Temporary result. */
  DATAMUNGE_NN_VARIANT_OUT,  /**< Final result. */
  DATAMUNGE_NN_VARIANT_SLOTS /**< Number of workspace slots. */
} datamunge_nn_VariantSlot;

/** @brief Tensor operations used by the native attention variants. */
typedef enum datamunge_nn_VariantOp {
  DATAMUNGE_NN_VARIANT_SWAP,       /**< Swap the axes in axis and start. */
  DATAMUNGE_NN_VARIANT_MATMUL,     /**< Matrix multiplication of lhs by rhs. */
  DATAMUNGE_NN_VARIANT_SUM_KEEP,   /**< Sum over axis, retaining it. */
  DATAMUNGE_NN_VARIANT_SUM,        /**< Sum over axis, removing it. */
  DATAMUNGE_NN_VARIANT_MUL,        /**< Multiply lhs and rhs. */
  DATAMUNGE_NN_VARIANT_DIV,        /**< Divide lhs by rhs. */
  DATAMUNGE_NN_VARIANT_SUB,        /**< Subtract rhs from lhs. */
  DATAMUNGE_NN_VARIANT_ADD_SCALAR, /**< Add number to lhs. */
  DATAMUNGE_NN_VARIANT_SCALE,      /**< Multiply lhs by number. */
  DATAMUNGE_NN_VARIANT_EXPAND,     /**< Insert a singleton dimension at axis. */
  DATAMUNGE_NN_VARIANT_SQUEEZE,    /**< Remove the singleton dimension at axis. */
  DATAMUNGE_NN_VARIANT_CUMSUM,     /**< Inclusive prefix sum along axis. */
  DATAMUNGE_NN_VARIANT_NARROW,     /**< Retain count elements along axis, beginning at start. */
  DATAMUNGE_NN_VARIANT_ELU,        /**< Exponential linear unit with alpha one. */
  DATAMUNGE_NN_VARIANT_SQUARE,     /**< Square all elements. */
  DATAMUNGE_NN_VARIANT_SQRT,       /**< Square root of all elements. */
  DATAMUNGE_NN_VARIANT_EXP,        /**< Exponential of all elements. */
  DATAMUNGE_NN_VARIANT_LOG,        /**< Natural logarithm of all elements. */
  DATAMUNGE_NN_VARIANT_NEG,        /**< Negate all elements. */
  DATAMUNGE_NN_VARIANT_GREATER,    /**< Compare lhs against number. */
  DATAMUNGE_NN_VARIANT_WHERE,      /**< Select rhs where lhs is true and number elsewhere. */
  DATAMUNGE_NN_VARIANT_ORTHOGONAL, /**< Sample an orthogonal count-by-count block. */
  DATAMUNGE_NN_VARIANT_NORMAL,     /**< Sample a standard normal count-by-count block. */
  DATAMUNGE_NN_VARIANT_SAVE_BLOCK, /**< Append lhs to the backend's projection blocks. */
  DATAMUNGE_NN_VARIANT_JOIN_BLOCKS /**< Concatenate the blocks along axis zero. */
} datamunge_nn_VariantOp;

/** @brief One synchronous request to the tensor backend. */
typedef struct datamunge_nn_VariantStep {
  datamunge_nn_VariantOp   op;     /**< Primitive to run. */
  datamunge_nn_VariantSlot dest;   /**< Destination slot, possibly an operand slot. */
  datamunge_nn_VariantSlot lhs;    /**< First operand, when used. */
  datamunge_nn_VariantSlot rhs;    /**< Second operand, when used. */
  int64_t                  axis;   /**< Axis for a reduction or shape operation. */
  int64_t                  start;  /**< Start of a slice or second axis of a swap. */
  int64_t                  count;  /**< Extent of a slice or size of a square block. */
  double                   number; /**< Scalar operand. */
} datamunge_nn_VariantStep;

/** @brief Synchronous tensor operations and caller-owned workspace. */
typedef struct datamunge_nn_VariantBackend {
  void* user; /**< Opaque caller state, including the dtype and generator for projection blocks. */
  /** @brief Execute the supplied step and return its status.
   *  Read operands before writing the destination in case a slot is reused. The step
   *  pointer is borrowed for the duration of the call. A failure stops the formula. */
  datamunge_status (*apply)(void* user, const datamunge_nn_VariantStep* step);
} datamunge_nn_VariantBackend;

/** @brief Apply dot-product attention in the supplied feature space.
 *  @param backend Primitives with query, key and value in slots X, Y and Z.
 *  A shape with rank SIZE_MAX represents an undefined operand.
 *  @param query Query shape.
 *  @param key Key shape.
 *  @param value Value shape.
 *  @param causal Use bottom-right aligned causal prefixes.
 *  @param eps Additive denominator stabilizer.
 *  @return DATAMUNGE_OK with the result in OUT, or the first validation or backend error.
 *  @par Example
 *  @code{.c}
 *  const int64_t dims[] = {2, 3};
 *  datamunge_nn_ShapeSpan shape = {dims, 2};
 *  // With a configured backend and X, Y and Z filled with 2-by-3 tensors:
 *  datamunge_nn_kernel_attention(&backend, shape, shape, shape, true, 1e-6);
 *  @endcode
 *  @par References
 *  - Katharopoulos et al. (2020), Transformers are RNNs.
 *    https://proceedings.mlr.press/v119/katharopoulos20a.html
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_kernel_attention(
    const datamunge_nn_VariantBackend* backend,
    datamunge_nn_ShapeSpan             query,
    datamunge_nn_ShapeSpan             key,
    datamunge_nn_ShapeSpan             value,
    bool                               causal,
    double                             eps);

/** @brief Apply the positive ELU-plus-one feature map to X and place the result in OUT.
 *  @param backend Tensor primitives with the input in X.
 *  @return DATAMUNGE_OK or the first validation or backend error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_elu_feature_map(&backend); // With the input in X, write the features to OUT.
 *  @endcode
 *  @see datamunge_nn_kernel_attention() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_elu_feature_map(const datamunge_nn_VariantBackend* backend);

/** @brief Evaluate normalized positive exponential random features.
 *  @param backend Tensor primitives with samples in X and projection rows in Y.
 *  @param input Sample shape, with the feature width on the last axis.
 *  @param projection Projection shape [features, width].
 *  @param scale Positive input scale, or a nonpositive value to use the inverse square root of
 * width.
 *  @return DATAMUNGE_OK with the result in OUT, or the first validation or backend error.
 *  @par Example
 *  @code{.c}
 *  const int64_t dims[] = {1, 1};
 *  datamunge_nn_ShapeSpan shape = {dims, 2};
 *  datamunge_nn_positive_random_features(&backend, shape, shape, 1.0);
 *  @endcode
 *  @par References
 *  - Choromanski et al. (2021), Rethinking Attention with Performers.
 *    https://arxiv.org/abs/2009.14794 */
DATAMUNGE_C_API datamunge_status datamunge_nn_positive_random_features(
    const datamunge_nn_VariantBackend* backend,
    datamunge_nn_ShapeSpan             input,
    datamunge_nn_ShapeSpan             projection,
    double                             scale);

/** @brief Draw orthogonal blocks with independent chi-distributed row lengths.
 *  Each block, including a partially retained final block, consumes two full square draws.
 *  @param backend Generator, floating dtype and tensor primitives with an initially empty block
 * list.
 *  @param rows Positive number of projection rows.
 *  @param width Positive number of columns and block side length.
 *  @return DATAMUNGE_OK with the result in OUT, or the first validation or backend error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_orthogonal_gaussian_projection(&backend, 1, 1); // A single scalar projection.
 *  @endcode
 *  @par References
 *  - Yu et al. (2016), Orthogonal Random Features.
 *    https://proceedings.neurips.cc/paper_files/paper/2016/hash/53adaf494dc89ef7196d73636eb2451b-Abstract.html
 *  @see datamunge_nn_positive_random_features() */
DATAMUNGE_C_API datamunge_status datamunge_nn_orthogonal_gaussian_projection(
    const datamunge_nn_VariantBackend* backend,
    int64_t                            rows,
    int64_t                            width);

/** @brief Fill a dense bottom-right aligned local attention mask.
 *  Keep keys strictly inside the window and, in causal mode, no later than the aligned query.
 *  @param queries Nonnegative query count.
 *  @param keys Nonnegative key count.
 *  @param window Positive window width.
 *  @param causal Exclude keys after the aligned query.
 *  @param output Caller-owned Boolean buffer for queries times keys entries, nullable when empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  bool keep[3];
 *  datamunge_nn_local_keep_mask(1, 3, 2, true, keep); // {false, true, true}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_local_keep_mask(
    int64_t queries,
    int64_t keys,
    int64_t window,
    bool    causal,
    bool*   output);

/** @brief Compute entropy over the last axis, treating zero weights as zero contributions.
 *  @param backend Tensor primitives with weights in X.
 *  @return DATAMUNGE_OK with the result in OUT, or the first validation or backend error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_attention_entropy(&backend); // Read weights from X and write entropy to OUT.
 *  @endcode */
DATAMUNGE_C_API datamunge_status
datamunge_nn_attention_entropy(const datamunge_nn_VariantBackend* backend);

DATAMUNGE_C_END
#endif
