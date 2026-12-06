/** @file positional_variants.h
 *  @brief Native rotary frequencies, positional tables, and clipped relative buckets. */
#ifndef DATAMUNGE_NN_POSITIONAL_VARIANTS_H
#define DATAMUNGE_NN_POSITIONAL_VARIANTS_H

#include <datamunge/nn/shape.h>

DATAMUNGE_C_BEGIN

/** @brief Scaling applied to the inverse frequencies of rotary position encoding. */
typedef enum datamunge_nn_RopeScaling {
  DATAMUNGE_NN_ROPE_NONE,                   /**< Original frequencies. */
  DATAMUNGE_NN_ROPE_POSITION_INTERPOLATION, /**< Divide every frequency by the extension factor. */
  DATAMUNGE_NN_ROPE_NTK                     /**< Increase the base using the extension factor. */
} datamunge_nn_RopeScaling;

/** @brief Validated input to a rotary frequency table. */
typedef struct datamunge_nn_RopePlan {
  int64_t count;   /**< Number of frequency pairs. */
  double  base;    /**< Base after optional NTK scaling. */
  double  divisor; /**< Position interpolation divisor, or one. */
} datamunge_nn_RopePlan;

/** @brief Validate a rotary configuration and prepare its frequency parameters.
 *  @param width Even feature width of at least two, or at least four for NTK.
 *  @param base Positive unscaled base.
 *  @param scaling A datamunge_nn_RopeScaling code.
 *  @param factor Extension factor, at least one for scaled configurations.
 *  @param plan Receives the validated parameters on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_RopePlan plan;
 *  datamunge_nn_rope_plan(8, 10000.0, DATAMUNGE_NN_ROPE_NONE, 1.0, &plan);
 *  // plan.count is 4.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_rope_plan(
    int64_t                width,
    double                 base,
    int                    scaling,
    double                 factor,
    datamunge_nn_RopePlan* plan);

/** @brief Write inverse frequencies in pair order.
 *  @param plan Parameters produced by datamunge_nn_rope_plan.
 *  @param output Buffer of plan.count double values.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_RopePlan plan;
 *  double frequency[4];
 *  datamunge_nn_rope_plan(8, 10000.0, DATAMUNGE_NN_ROPE_POSITION_INTERPOLATION, 4.0, &plan);
 *  datamunge_nn_rope_frequencies(&plan, frequency);
 *  // frequency[0] is 0.25.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_rope_frequencies(const datamunge_nn_RopePlan* plan, double* output);

/** @brief Dimensions of dense rotary angle tables. */
typedef struct datamunge_nn_RotaryPlan {
  int64_t rows;  /**< Number of input positions. */
  int64_t pairs; /**< Number of feature pairs per position. */
} datamunge_nn_RotaryPlan;

/** @brief Validate last-axis feature pairs and the number of positions.
 *  @param input Tensor shape [..., T, d].
 *  @param positions Count of real valued positions.
 *  @param frequencies Count of inverse frequencies.
 *  @param plan Receives the prepared table shape on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t shape[] = {1, 2, 8};
 *  datamunge_nn_RotaryPlan plan;
 *  datamunge_nn_rotary_at_plan((datamunge_nn_ShapeSpan){shape, 3}, 2, 4, &plan);
 *  // Both angle tables have shape [2, 4].
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_rotary_at_plan(
    datamunge_nn_ShapeSpan   input,
    size_t                   positions,
    size_t                   frequencies,
    datamunge_nn_RotaryPlan* plan);

/** @brief Write dense cosines and sines of position times inverse frequency.
 *  @param plan Shape produced by datamunge_nn_rotary_at_plan.
 *  @param positions Plan.rows positions.
 *  @param frequencies Plan.pairs frequencies.
 *  @param cosine Destination in row-major order.
 *  @param sine Destination in row-major order, disjoint from cosine and the inputs.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_RotaryPlan plan = {1, 1};
 *  const double position = 0.0, frequency = 1.0;
 *  double c, s;
 *  datamunge_nn_rotary_at_tables(&plan, &position, &frequency, &c, &s);
 *  // c is 1 and s is 0.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_rotary_at_tables(
    const datamunge_nn_RotaryPlan* plan,
    const double*                  positions,
    const double*                  frequencies,
    double*                        cosine,
    double*                        sine);

/** @brief Validate dimensions of the flattened, row-major sinusoidal grid.
 *  @param height Positive grid height.
 *  @param width Positive grid width.
 *  @param features Positive feature width divisible by four.
 *  @param base Finite positive sinusoidal base.
 *  @param rows Receives height times width on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t rows;
 *  datamunge_nn_sinusoidal_grid_rows(3, 4, 8, 10000.0, &rows);
 *  // rows is 12 and the table shape is [12, 8].
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_sinusoidal_grid_rows(
    int64_t  height,
    int64_t  width,
    int64_t  features,
    double   base,
    int64_t* rows);

/** @brief Write a grid sinusoidal table, with row features followed by column features.
 *  @param height Positive grid height.
 *  @param width Positive grid width.
 *  @param features Positive feature width divisible by four.
 *  @param base Finite positive sinusoidal base.
 *  @param output Buffer of height times width times features double values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double table[8];
 *  datamunge_nn_sinusoidal_grid(1, 2, 4, 10000.0, table);
 *  // The first grid cell is {0, 1, 0, 1}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_sinusoidal_grid(
    int64_t height,
    int64_t width,
    int64_t features,
    double  base,
    double* output);

/** @brief Validate clipped relative-bias dimensions and compute the number of buckets.
 *  @param heads Positive attention head count.
 *  @param queries Positive query count.
 *  @param keys Positive key count.
 *  @param radius Nonnegative clipping distance.
 *  @param buckets Receives the trainable bucket count on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code{.c}
 *  int64_t buckets;
 *  datamunge_nn_relative_bias_buckets(2, 3, 4, 1, &buckets);
 *  // buckets is 3.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_relative_bias_buckets(
    int64_t  heads,
    int64_t  queries,
    int64_t  keys,
    int64_t  radius,
    int64_t* buckets);

/** @brief Write clipped key-minus-query buckets in query-major order.
 *  @param queries Positive query count.
 *  @param keys Positive key count.
 *  @param radius Nonnegative clipping distance.
 *  @param output Buffer with queries times keys signed 64-bit slots.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code{.c}
 *  int64_t bucket[6];
 *  datamunge_nn_relative_bias_lookup(2, 3, 1, bucket);
 *  // bucket is {1, 2, 2, 0, 1, 2}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_relative_bias_lookup(int64_t queries, int64_t keys, int64_t radius, int64_t* output);

DATAMUNGE_C_END
#endif
