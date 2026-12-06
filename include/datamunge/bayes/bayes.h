/** @file bayes.h
 *  @brief Umbrella header for native Bayesian inference and model diagnostics.
 *
 *  Provides the C APIs for the models, samplers and diagnostics in bayes.hpp.
 *  C callers supply optimizer callbacks where the C++ umbrella offers autodiff adapters.
 */
#ifndef DATAMUNGE_BAYES_BAYES_H
#define DATAMUNGE_BAYES_BAYES_H

#include <datamunge/bayes/advi.h>
#include <datamunge/bayes/diagnostics.h>
#include <datamunge/bayes/discrete_network.h>
#include <datamunge/bayes/distributions.h>
#include <datamunge/bayes/evidence.h>
#include <datamunge/bayes/gibbs.h>
#include <datamunge/bayes/grid_posterior.h>
#include <datamunge/bayes/hmc.h>
#include <datamunge/bayes/importance_sampling.h>
#include <datamunge/bayes/inla.h>
#include <datamunge/bayes/inla_diagnostics.h>
#include <datamunge/bayes/map.h>
#include <datamunge/bayes/normal_models.h>
#include <datamunge/bayes/nuts.h>
#include <datamunge/bayes/psis_loo.h>
#include <datamunge/bayes/rwm.h>
#include <datamunge/bayes/sbc.h>
#include <datamunge/bayes/slice_sampling.h>
#include <datamunge/bayes/smc.h>

#endif
