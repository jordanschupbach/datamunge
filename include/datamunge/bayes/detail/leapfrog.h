/** @file leapfrog.h
 *  @brief Leapfrog integration step and Hamiltonian for an identity mass matrix, shared by HMC
 *         and NUTS.
 *
 *  C++: datamunge/bayes/detail/leapfrog.hpp (detail::leapfrog_step, detail::hamiltonian) wraps
 *  this API.
 */
#ifndef DATAMUNGE_BAYES_DETAIL_LEAPFROG_H
#define DATAMUNGE_BAYES_DETAIL_LEAPFROG_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One full leapfrog step: half-step momentum, full-step position, half-step momentum.
 *
 *  The gradient is recomputed at both half-steps (no caching across calls).
 *  @param log_posterior Log density and its gradient (which must return exactly @p d values).
 *  @param q Position (@p d values).  @param d Dimension.
 *  @param p Momentum (@p p_size values; the first @p d are updated, the rest are copied).
 *  @param p_size Momentum length, at least @p d.  @param step_size Step size.
 *  @param q_out Receives the new position (@p d values; may alias @p q).
 *  @param p_out Receives the new momentum (@p p_size values; may alias @p p).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("leapfrog gradient dimension does not match
 *          the current point", "leapfrog gradient dimension does not match the proposed point",
 *          "leapfrog momentum is shorter than the current point"); or the callback's status
 *          (the outputs are then unspecified). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_leapfrog_step(const datamunge_optim_DifferentiableFunction* log_posterior,
                                                               const double* q, size_t d, const double* p,
                                                               size_t p_size, double step_size, double* q_out,
                                                               double* p_out);

/** @brief H(q, p) = -log_posterior(q) + 0.5 |p|^2 (identity mass matrix).
 *  @param log_posterior Log density (only evaluate is used).
 *  @param q Position (@p q_size values).  @param q_size Its length.
 *  @param p Momentum (@p p_size values).  @param p_size Its length.
 *  @param out Receives H.
 *  @return DATAMUNGE_OK or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_hamiltonian(const datamunge_optim_DifferentiableFunction* log_posterior,
                                                             const double* q, size_t q_size, const double* p,
                                                             size_t p_size, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_DETAIL_LEAPFROG_H */
