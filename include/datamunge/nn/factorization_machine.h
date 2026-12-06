/** @file factorization_machine.h
 *  @brief Compute second-order feature interactions with shared latent factors. */
#ifndef DATAMUNGE_NN_FACTORIZATION_MACHINE_H
#define DATAMUNGE_NN_FACTORIZATION_MACHINE_H

#include <datamunge/nn/ops.h>

DATAMUNGE_C_BEGIN

/** @brief Compute second-order feature interactions with shared latent factors.
 *  Inputs are matching floating matrices [rows, features] and [features, rank]
 *  on the same device. RESULT receives a [rows, 1] tensor.
 *  @param backend Formula backend with feature rows and factors in the first two input slots.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first backend failure.
 *  @par Example
 *  @code{.c}
 *  // With a configured backend and its matching inputs:
 *  datamunge_nn_factorized_interactions(&backend);
 *  @endcode
 *  @par References
 *  - Rendle (2010), Factorization Machines. https://doi.org/10.1109/ICDM.2010.127
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_factorized_interactions(const datamunge_nn_FormulaBackend* backend);

DATAMUNGE_C_END
#endif
