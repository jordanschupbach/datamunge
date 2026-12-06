/** @file survival_losses.h
 *  @brief Cox and DeepHit formulas with explicit risk sets and caller-provided tensor primitives.
 */
#ifndef DATAMUNGE_NN_SURVIVAL_LOSSES_H
#define DATAMUNGE_NN_SURVIVAL_LOSSES_H

#include <datamunge/nn/ops.h>

DATAMUNGE_C_BEGIN

/** @brief Slots shared by the survival formulas and their tensor backend. */
enum {
  DATAMUNGE_NN_SURVIVAL_INPUT,     /**< Risk vector for Cox, or mass matrix for DeepHit. */
  DATAMUNGE_NN_SURVIVAL_TIME,      /**< Observed times. */
  DATAMUNGE_NN_SURVIVAL_EVENT,     /**< Event indicator or cause label. */
  DATAMUNGE_NN_SURVIVAL_NLL,       /**< Result slot for the Cox objective or DeepHit likelihood. */
  DATAMUNGE_NN_SURVIVAL_RANKING,   /**< Result slot for the DeepHit ranking contribution. */
  DATAMUNGE_NN_SURVIVAL_SLOTS = 19 /**< Inputs, results and scratch tensors. */
};

/** @brief Primitive operations used by the survival formulas. */
typedef enum datamunge_nn_SurvivalOp {
  DATAMUNGE_NN_SURVIVAL_EXPAND,       /**< Insert a dimension at integer. */
  DATAMUNGE_NN_SURVIVAL_GE,           /**< Compare a greater than or equal to b. */
  DATAMUNGE_NN_SURVIVAL_GT,           /**< Compare a greater than b. */
  DATAMUNGE_NN_SURVIVAL_LE,           /**< Compare a less than or equal to b. */
  DATAMUNGE_NN_SURVIVAL_EQUAL,        /**< Compare a equal to b. */
  DATAMUNGE_NN_SURVIVAL_GE_NUMBER,    /**< Compare a greater than or equal to number. */
  DATAMUNGE_NN_SURVIVAL_LE_NUMBER,    /**< Compare a less than or equal to number. */
  DATAMUNGE_NN_SURVIVAL_GT_NUMBER,    /**< Compare a greater than number. */
  DATAMUNGE_NN_SURVIVAL_EQUAL_NUMBER, /**< Compare a equal to number. */
  DATAMUNGE_NN_SURVIVAL_AND,          /**< Logical intersection of a and b. */
  DATAMUNGE_NN_SURVIVAL_BROADCAST,    /**< Broadcast a to an integer-by-integer matrix. */
  DATAMUNGE_NN_SURVIVAL_WHERE,        /**< Select b or c according to Boolean condition a. */
  DATAMUNGE_NN_SURVIVAL_WHERE_NUMBER, /**< Select b or number according to Boolean condition a. */
  DATAMUNGE_NN_SURVIVAL_CAST_LIKE,    /**< Convert a to the dtype of b. */
  DATAMUNGE_NN_SURVIVAL_CAST_INT64,   /**< Convert a to Int64. */
  DATAMUNGE_NN_SURVIVAL_SUM,          /**< Sum all values. */
  DATAMUNGE_NN_SURVIVAL_SUM_COLUMNS,  /**< Sum axis one. */
  DATAMUNGE_NN_SURVIVAL_SUM_COLUMNS_KEEP, /**< Sum axis one, retaining the axis. */
  DATAMUNGE_NN_SURVIVAL_LOGSUMEXP,        /**< Reduce axis one by log-sum-exp. */
  DATAMUNGE_NN_SURVIVAL_SUBTRACT,         /**< Subtract b from a. */
  DATAMUNGE_NN_SURVIVAL_MULTIPLY,         /**< Multiply a and b with broadcasting. */
  DATAMUNGE_NN_SURVIVAL_DIVIDE,           /**< Divide a by b with broadcasting. */
  DATAMUNGE_NN_SURVIVAL_DIVIDE_NUMBER,    /**< Divide a by number. */
  DATAMUNGE_NN_SURVIVAL_MAXIMUM,          /**< Elementwise maximum of a and b. */
  DATAMUNGE_NN_SURVIVAL_ONES_LIKE,  /**< Allocate ones with the same geometry and dtype as a. */
  DATAMUNGE_NN_SURVIVAL_ZEROS_LIKE, /**< Allocate zeros with the same geometry and dtype as a. */
  DATAMUNGE_NN_SURVIVAL_FULL_LIKE,  /**< Allocate number with the same geometry and dtype as a. */
  DATAMUNGE_NN_SURVIVAL_CLIP,       /**< Clip a to [0,number]. */
  DATAMUNGE_NN_SURVIVAL_ARANGE,     /**< Make Int64 values from zero to integer, exclusive. */
  DATAMUNGE_NN_SURVIVAL_APPEND_LIKELIHOOD, /**< Retain a in the likelihood mask's column list. */
  DATAMUNGE_NN_SURVIVAL_APPEND_PREFIX,     /**< Retain a in the ranking mask's column list. */
  DATAMUNGE_NN_SURVIVAL_JOIN_LIKELIHOOD, /**< Concatenate the likelihood columns along axis one. */
  DATAMUNGE_NN_SURVIVAL_JOIN_PREFIX,     /**< Concatenate the ranking columns along axis one. */
  DATAMUNGE_NN_SURVIVAL_LOG,             /**< Elementwise natural logarithm. */
  DATAMUNGE_NN_SURVIVAL_EXP,             /**< Elementwise exponential. */
  DATAMUNGE_NN_SURVIVAL_MEAN,            /**< Mean of all values. */
  DATAMUNGE_NN_SURVIVAL_NEGATE,          /**< Negate each element. */
  DATAMUNGE_NN_SURVIVAL_MATMUL_NT /**< Matrix multiplication with the right operand transposed. */
} datamunge_nn_SurvivalOp;

/** @brief One synchronous instruction in a survival formula. */
typedef struct datamunge_nn_SurvivalStep {
  datamunge_nn_SurvivalOp op; /**< Primitive requested by the formula. */
  size_t  dest;    /**< Result slot, potentially also an operand. Ignored by append operations. */
  size_t  a;       /**< First slot, when used. */
  size_t  b;       /**< Second slot, when used. */
  size_t  c;       /**< Third slot, when used. */
  int64_t integer; /**< Axis, matrix extent or bin count when used. */
  double  number;  /**< Scalar argument when used. */
} datamunge_nn_SurvivalStep;

/** @brief Caller-supplied tensor primitives and storage for the formula.
 *  For DeepHit, begin with empty likelihood and prefix column lists. */
typedef struct datamunge_nn_SurvivalBackend {
  void* user; /**< Opaque context passed to callbacks. */
  /** @brief Read metadata for one input, with dtype -1 for undefined inputs. */
  datamunge_status (*layout)(void* user, size_t slot, datamunge_nn_FormulaLayout* out);
  /** @brief Execute one step. Read operands before replacing dest when a slot is reused. */
  datamunge_status (*apply)(void* user, const datamunge_nn_SurvivalStep* step);
  /** @brief Test whether every entry in the requested predicate slot is true. Needed by DeepHit. */
  datamunge_status (*all)(void* user, size_t slot, bool* out);
} datamunge_nn_SurvivalBackend;

/** @brief Evaluate the mean negative Cox partial log likelihood with inclusive risk sets.
 *  @param backend Tensor primitives with risk, time and event vectors in the input slots.
 *  @return DATAMUNGE_OK with a scalar in NLL, or the first validation or callback error.
 *  @par Example
 *  @code{.c}
 *  // With a backend holding risk [0,0], time [1,2] and event [1,0]:
 *  datamunge_nn_cox_partial_nll(&backend); // NLL is log(2).
 *  @endcode
 *  @par References
 *  - Cox (1972), Regression Models and Life-Tables.
 *    https://doi.org/10.1111/j.2517-6161.1972.tb00899.x
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_cox_partial_nll(const datamunge_nn_SurvivalBackend* backend);

/** @brief Evaluate the discrete competing-risk likelihood and ranking penalty.
 *  Use cause-major mass bins followed by a common beyond-horizon bin. Censored likelihoods
 *  include bins strictly after the censoring bin. Comparable times for ranking are strictly later.
 *  @param backend Tensor primitives with probability mass, time and cause in the input slots.
 *  @param causes Positive number of competing causes.
 *  @param bins Positive number of time bins per cause.
 *  @return DATAMUNGE_OK with live scalars in NLL and RANKING, or the first error.
 *  @par Example
 *  @code{.c}
 *  // With one censored subject, mass [0.5,0.5], and time zero:
 *  datamunge_nn_deep_hit_loss(&backend, 1, 1); // NLL is log(2) and ranking is zero.
 *  @endcode
 *  @par References
 *  - Lee et al. (2018), DeepHit: A Deep Learning Approach to Survival Analysis With Competing
 * Risks. https://doi.org/10.1609/aaai.v32i1.11842
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_deep_hit_loss(const datamunge_nn_SurvivalBackend* backend, int causes, int bins);

DATAMUNGE_C_END
#endif
