/// @file cma_es.cpp
/// @brief CMAES and CMASearch as wrappers over the C implementation (cma_es.h).
#include <datamunge/optim/cma_es.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/cma_es.hpp>
#include <datamunge/optim/cma_es_variants.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

CMAES::CMAES(CMAESOptions options) : options_(options) {}

double CMAES::optimize(ArbitraryFunction& function, std::vector<double>& coordinates) const {
    const datamunge_optim_CMAESOptions o{options_.population_size, options_.initial_step_size,
                                         options_.max_generations, options_.tolerance, options_.seed};
    detail::FunctionBridge bridge(&coordinates);
    const auto             table = bridge.arbitrary(function);
    double                 value = 0.0;
    base::check(datamunge_optim_CMAES_optimize(&o, &table, coordinates.data(), coordinates.size(), &value));
    return value;
}

CMASearch::CMASearch(CMASearchOptions options) : options_(options) {}

double CMASearch::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                           const std::vector<double>& lower, const std::vector<double>& upper) const {
    datamunge_optim_CMASearchOptions o{};
    o.evaluations             = options_.evaluations;
    o.seed                    = options_.seed;
    o.method                  = static_cast<datamunge_optim_CMASearchMethod>(options_.method);
    o.population              = options_.population;
    o.initial_scale           = options_.initial_scale;
    o.tolerance               = options_.tolerance;
    o.generations_per_restart = options_.generations_per_restart;
    detail::FunctionBridge bridge;
    const auto             table = bridge.arbitrary(function);
    double                 value = 0.0;
    base::check(datamunge_optim_CMASearch_optimize(&o, &table, coordinates.data(), coordinates.size(), lower.data(),
                                                   lower.size(), upper.data(), upper.size(), &value));
    return value;
}

} // namespace datamunge::optim
