/** @file inla_integration_strategy.h
 *  @brief Treatment of hyperparameter uncertainty in Gaussian-strategy INLA: finite grid or
 *         mode-only empirical Bayes.
 *
 *  C++: datamunge/bayes/inla_integration_strategy.hpp (INLAIntegrationStrategy, whose values
 *  match these constants).
 */
#ifndef DATAMUNGE_BAYES_INLA_INTEGRATION_STRATEGY_H
#define DATAMUNGE_BAYES_INLA_INTEGRATION_STRATEGY_H

#include <datamunge/base/export.h>

DATAMUNGE_C_BEGIN

/** @brief Treatment of hyperparameter uncertainty (C++ INLAIntegrationStrategy). */
typedef enum datamunge_bayes_INLAIntegrationStrategy {
  DATAMUNGE_BAYES_INLA_GRID            = 0, /**< Integrate the bounded hyperposterior on a rotated tensor grid. */
  DATAMUNGE_BAYES_INLA_EMPIRICAL_BAYES = 1  /**< Use only the selected mode; no integrated evidence. */
} datamunge_bayes_INLAIntegrationStrategy;

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_INLA_INTEGRATION_STRATEGY_H */
