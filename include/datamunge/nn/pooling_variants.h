/** @file pooling_variants.h
 *  @brief Native pooling window geometry and blur filter coefficients. */
#ifndef DATAMUNGE_NN_POOLING_VARIANTS_H
#define DATAMUNGE_NN_POOLING_VARIANTS_H

#include <datamunge/nn/conv.h>

DATAMUNGE_C_BEGIN

/** @brief Output dimensions and spatial padding for a square pooling window. */
typedef struct datamunge_nn_PoolWindowPlan {
  int64_t out_height; /**< Number of output rows. */
  int64_t out_width;  /**< Number of output columns. */
  int64_t top;        /**< Padding before the height axis. */
  int64_t bottom;     /**< Padding after the height axis. */
  int64_t left;       /**< Padding before the width axis. */
  int64_t right;      /**< Padding after the width axis. */
} datamunge_nn_PoolWindowPlan;

/** @brief Plan log-sum-exp pooling for a channels-last input.
 *  @param input Shape [N,H,W,C].
 *  @param window Positive square window length.
 *  @param stride Positive step on both spatial axes.
 *  @param padding VALID or SAME padding.
 *  @param plan Output geometry, written on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  const int64_t shape[] = {1, 5, 5, 1};
 *  datamunge_nn_PoolWindowPlan plan;
 *  datamunge_nn_logsumexp_pool_plan((datamunge_nn_ShapeSpan){shape, 4}, 2, 2,
 *      DATAMUNGE_NN_CONV_SAME, &plan);
 *  // Output size is 3 by 3, with one row and column padded after the input.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_logsumexp_pool_plan(
    datamunge_nn_ShapeSpan       input,
    int64_t                      window,
    int64_t                      stride,
    datamunge_nn_ConvPadding     padding,
    datamunge_nn_PoolWindowPlan* plan);

/** @brief Visit one adaptive pooling cell with half-open input ranges.
 *  @param user Borrowed callback context.
 *  @param h0 Inclusive input row.
 *  @param h1 Exclusive input row.
 *  @param w0 Inclusive input column.
 *  @param w1 Exclusive input column.
 *  @param last_column True at the end of each output row.
 *  @return DATAMUNGE_OK to continue or an error to stop.
 */
typedef datamunge_status (*datamunge_nn_AdaptivePoolCell)(
    void*   user,
    int64_t h0,
    int64_t h1,
    int64_t w0,
    int64_t w1,
    bool    last_column);

/** @brief Visit adaptive pooling windows in output row order.
 *  @param input Shape [N,H,W,C].
 *  @param out_height Number of output rows, from one to H.
 *  @param out_width Number of output columns, from one to W.
 *  @param maximum Select the adaptive max operation name for diagnostics.
 *  @param visit Required synchronous cell callback.
 *  @param user Callback context borrowed for the visit.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback error.
 *  @par Example
 *  @code{.c}
 *  static datamunge_status count_rows(
 *      void* user, int64_t h0, int64_t h1, int64_t w0, int64_t w1, bool last_column) {
 *    if (last_column && h1 > h0 && w1 > w0)
 *      ++*(int*)user;
 *    return DATAMUNGE_OK;
 *  }
 *
 *  static void visit_grid(void) {
 *    const int64_t shape[] = {1, 5, 3, 1};
 *    int rows = 0;
 *    datamunge_nn_adaptive_pool_visit((datamunge_nn_ShapeSpan){shape, 4},
 *        3, 2, false, count_rows, &rows);
 *    // rows is 3.
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_adaptive_pool_visit(
    datamunge_nn_ShapeSpan        input,
    int64_t                       out_height,
    int64_t                       out_width,
    bool                          maximum,
    datamunge_nn_AdaptivePoolCell visit,
    void*                         user);

/** @brief Plan the reflection or symmetric padding of a binomial blur filter.
 *  @param input Shape [N,H,W,C].
 *  @param stride Positive step on both axes.
 *  @param filter_size Binomial row length, from one to seven.
 *  @param plan Output geometry, written on success.
 *  @param reflect Receives true when reflection padding fits on both axes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  const int64_t shape[] = {1, 5, 5, 1};
 *  datamunge_nn_PoolWindowPlan plan;
 *  bool reflect;
 *  datamunge_nn_blur_pool_plan((datamunge_nn_ShapeSpan){shape, 4}, 2, 3, &plan, &reflect);
 *  // Output size is 3 by 3 with one reflected entry on every border.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_blur_pool_plan(
    datamunge_nn_ShapeSpan       input,
    int64_t                      stride,
    int64_t                      filter_size,
    datamunge_nn_PoolWindowPlan* plan,
    bool*                        reflect);

/** @brief Write a normalized depthwise binomial filter as double values.
 *  @param filter_size Binomial row length, from one to seven.
 *  @param channels Number of input channels.
 *  @param weights Destination with shape [filter_size,filter_size,channels,1].
 *         May be NULL for zero channels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double weights[9];
 *  datamunge_nn_blur_pool_weights(3, 1, weights);
 *  // The middle coefficient is 0.25.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_blur_pool_weights(int64_t filter_size, int64_t channels, double* weights);

DATAMUNGE_C_END
#endif
