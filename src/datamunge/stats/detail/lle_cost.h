/** @file lle_cost.h
 *  @brief Internal batched row adapter for the C++ LLE model's ragged graph.
 */
#ifndef DATAMUNGE_STATS_DETAIL_LLE_COST_H
#define DATAMUNGE_STATS_DETAIL_LLE_COST_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Fills borrowed contiguous graph row pointers for the cost calculation.
 *  @param context User state.
 *  @param first First fitted row requested.
 *  @param count Number of consecutive rows requested.
 *  @param neighbors Receives count pointers to neighbour-index rows.
 *  @param weights Receives count pointers to parallel weight rows.
 *  @return DATAMUNGE_OK or a caller status. The data must remain valid until the next callback returns.
 */
typedef datamunge_status (*datamunge_stats_LLECostRows)(void* context, size_t first, size_t count,
    const size_t** neighbors, const double** weights);

/** @brief Computes the reconstruction cost with graph rows supplied in batches.
 *  @param read_rows Callback supplying borrowed rows synchronously.
 *  @param context User state passed to the callback.
 *  @param rows Number of fitted rows.
 *  @param n_neighbors Number of contiguous indices and weights in every supplied row.
 *  @param values One candidate coordinate per fitted row.
 *  @param out Receives the squared normalized reconstruction residual.
 *  @return The statuses of datamunge_stats_lle_cost(), or a callback status.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_lle_cost_rows(datamunge_stats_LLECostRows read_rows, void* context,
    size_t rows, size_t n_neighbors, datamunge_cvec_f64 values, double* out);

DATAMUNGE_C_END
#endif
