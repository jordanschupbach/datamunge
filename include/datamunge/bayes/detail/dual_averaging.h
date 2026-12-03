/** @file dual_averaging.h
 *  @brief Nesterov dual-averaging step-size adaptation (Hoffman and Gelman 2014, Algorithm 5),
 *         shared by HMC and NUTS warmup.
 *
 *  C++: datamunge/bayes/detail/dual_averaging.hpp wraps this API (detail::DualAveraging).
 */
#ifndef DATAMUNGE_BAYES_DETAIL_DUAL_AVERAGING_H
#define DATAMUNGE_BAYES_DETAIL_DUAL_AVERAGING_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Dual-averaging state (gamma = 0.05, t0 = 10, kappa = 0.75). Copy to fork it. */
typedef struct datamunge_bayes_DualAveraging {
  double mu;                 /**< Shrinkage target log(10 * initial step size). */
  double target_accept_rate; /**< Desired mean acceptance probability. */
  double step_size;          /**< Current step size. */
  double h_bar;              /**< Running average of the acceptance shortfall. */
  double log_step_size_bar;  /**< Averaged log step size. */
  size_t count;              /**< Updates so far. */
} datamunge_bayes_DualAveraging;

/** @brief Initialises @p self from an initial step size and a target acceptance rate. */
DATAMUNGE_C_API void datamunge_bayes_DualAveraging_init(datamunge_bayes_DualAveraging* self, double initial_step_size,
                                                        double target_accept_rate);

/** @brief One warmup iteration with observed acceptance probability @p accept_prob. */
DATAMUNGE_C_API void datamunge_bayes_DualAveraging_update(datamunge_bayes_DualAveraging* self, double accept_prob);

/** @brief The averaged step size exp(log_step_size_bar), to use after warmup. */
DATAMUNGE_C_API double datamunge_bayes_DualAveraging_finalized_step_size(const datamunge_bayes_DualAveraging* self);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_DETAIL_DUAL_AVERAGING_H */
