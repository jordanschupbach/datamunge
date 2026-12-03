/// @file whale_optimization.cpp
/// @brief WhaleOptimization wrapper over the C implementation (whale_optimization.h).
#include <datamunge/optim/whale_optimization.hpp>
#include <datamunge/optim/whale_optimization.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

WhaleOptimization::WhaleOptimization(WhaleOptimizationOptions options) : options_(options) {}

double WhaleOptimization::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                    const std::vector<double>& lower_bound, const std::vector<double>& upper_bound) const {
    const datamunge_optim_WhaleOptimizationOptions options{options_.population_size, options_.spiral_constant,
                                                           options_.max_iterations, options_.tolerance, options_.seed};
    detail::FunctionBridge bridge;
    const auto table = bridge.arbitrary(function);
    double value = 0.0;
    base::check(datamunge_optim_WhaleOptimization_optimize(&options, &table, coordinates.data(), coordinates.size(),
                                                           lower_bound.data(), lower_bound.size(), upper_bound.data(),
                                                           upper_bound.size(), &value));
    return value;
}

} // namespace datamunge::optim
