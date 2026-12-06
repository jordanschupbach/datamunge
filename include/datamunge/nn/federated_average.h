/** @file federated_average.h
 *  @brief Average compatible floating client tensors by sample count. */
#ifndef DATAMUNGE_NN_FEDERATED_AVERAGE_H
#define DATAMUNGE_NN_FEDERATED_AVERAGE_H

#include <datamunge/nn/ops.h>

DATAMUNGE_C_BEGIN

/** @brief Average compatible floating client tensors by sample count.
 *  RESULT receives the weighted mean. Clients with a zero count contribute no
 *  operations or gradients. Validate all client layouts before computing the mean.
 *  @param backend Formula backend with one input per client.
 *  @param counts Nonnegative sample counts in client order, with a positive total.
 *  @param count_length Number of entries in counts.
 *  @param clients Number of clients.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first backend failure.
 *  @par Example
 *  @code{.c}
 *  // With a configured backend and its matching inputs:
 *  const int64_t counts[] = {1, 3};
 *  datamunge_nn_federated_average(&backend, counts, 2, 2);
 *  @endcode
 *  @par References
 *  - McMahan et al. (2017), Communication-Efficient Learning of Deep Networks from
 *    Decentralized Data. https://proceedings.mlr.press/v54/mcmahan17a.html
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_federated_average(
    const datamunge_nn_FormulaBackend* backend,
    const int64_t*                     counts,
    size_t                             count_length,
    size_t                             clients);

DATAMUNGE_C_END
#endif
