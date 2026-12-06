/** @file forecast_losses.h
 *  @brief Ordered quantile forecasts and the mean pinball objective. */
#ifndef DATAMUNGE_NN_FORECAST_LOSSES_H
#define DATAMUNGE_NN_FORECAST_LOSSES_H

#include <datamunge/nn/ops.h>
#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief Tensor primitives for slicing and joining forecast columns. */
typedef struct datamunge_nn_ForecastBackend {
  datamunge_nn_FormulaBackend tensor; /**< Shared workspace and tensor primitives. */
  /** @brief Borrow column from source, retaining its dimension, and write it to dest. */
  datamunge_status (*column)(void* user, size_t dest, size_t source, int64_t rows, int64_t column);
  /** @brief Concatenate the three column operands into dest in argument order. */
  datamunge_status (*join)(void* user, size_t dest, size_t lower, size_t middle, size_t upper);
} datamunge_nn_ForecastBackend;

/** @brief Decode a center and two positive softplus gaps.
 *  @param backend Configured tensor primitives with [rows,3] floating data in the first input slot.
 *  @param host Whether the raw tensor resides on the CPU.
 *  @return DATAMUNGE_OK with lower, center, upper columns in RESULT, or the first error.
 *  @par Example
 *  @code{.c}
 *  // Given a backend with a nonempty [rows,3] CPU input:
 *  datamunge_nn_ordered_quantile_forecast(&backend, true);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_ordered_quantile_forecast(const datamunge_nn_ForecastBackend* backend, bool host);

/** @brief Evaluate a mean pinball loss with strict open-interval quantile levels.
 *  @param backend With forecast, actual, and levels in consecutive input slots.
 *  @param host Whether all three operands reside on the CPU.
 *  @param levels Borrowed level storage, matching the tensor in the third input slot.
 *  @param level_layout Signed-stride CPU layout of that vector.
 *  @return DATAMUNGE_OK with a scalar in RESULT, or the first validation or callback error.
 *  @par Example
 *  @code{.c}
 *  // Forecast and actual have shape [1,1] and the third input has the single level 0.5.
 *  datamunge_nn_quantile_forecast_loss(&backend, true, levels, layout);
 *  @endcode
 *  @par References
 *  - Koenker and Bassett (1978), Regression Quantiles. https://doi.org/10.2307/1913643
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_quantile_forecast_loss(
    const datamunge_nn_FormulaBackend* backend,
    bool                               host,
    const void*                        levels,
    datamunge_nn_TensorLayout          level_layout);

DATAMUNGE_C_END
#endif
