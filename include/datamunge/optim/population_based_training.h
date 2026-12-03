/** @file population_based_training.h
 *  @brief Exploit step of population-based training (Jaderberg et al. 2017): pair the best
 *         workers as donors with the worst as recipients.
 *
 *  C++: datamunge/optim/population_based_training.hpp wraps this API
 *  (detail::population_sources). The training driver itself stays a C++ template over arbitrary
 *  copyable checkpoint types, whose explore callback receives the caller-visible
 *  std::mt19937_64.
 */
#ifndef DATAMUNGE_OPTIM_POPULATION_BASED_TRAINING_H
#define DATAMUNGE_OPTIM_POPULATION_BASED_TRAINING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Ranks a same-fidelity population and pairs good donors with the worst recipients.
 *
 *  Workers are stably sorted by loss (ties keep worker order); the i-th worst of the
 *  @p replacements worst workers receives the i-th best worker, everyone else keeps itself.
 *  @param losses Finite validation losses in worker order.  @param size Number of workers.
 *  @param replacements Workers to replace, at most size / 2.
 *  @param sources Receives @p size donor indices in destination order (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("Invalid population losses or replacement
 *          count") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_population_sources(const double* losses, size_t size,
                                                                    size_t replacements, size_t* sources);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_POPULATION_BASED_TRAINING_H */
