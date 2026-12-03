/// @file map.cpp
/// @brief C++ wrapper over the C MAP estimator (map.h).
#include <datamunge/bayes/map.h>
#include <datamunge/bayes/map.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::bayes {

MAP::MAP(MAPOptions options) : options_(options) {}

double MAP::optimize(optim::DifferentiableFunction& log_posterior, std::vector<double>& coordinates) const {
    const datamunge_bayes_MAPOptions options{options_.max_iterations, options_.tolerance, options_.history_size};
    optim::detail::FunctionBridge    bridge(&coordinates);
    const auto                       table = bridge.differentiable(log_posterior);
    double                           value = 0.0;
    base::check(datamunge_bayes_map_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
    return value;
}

} // namespace datamunge::bayes
