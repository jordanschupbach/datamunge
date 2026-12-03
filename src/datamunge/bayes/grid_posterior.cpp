/// @file grid_posterior.cpp
/// @brief grid_posterior() wrapper over the C implementation (grid_posterior.h).

#include <datamunge/bayes/grid_posterior.h>
#include <datamunge/bayes/grid_posterior.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::bayes {

GridPosterior grid_posterior(optim::ArbitraryFunction& log_density, const std::vector<double>& lower,
                             const std::vector<double>& upper, const std::size_t points) {
    optim::detail::FunctionBridge bridge;
    const auto table = bridge.arbitrary(log_density);
    datamunge_bayes_GridPosterior r{};
    base::check(datamunge_bayes_grid_posterior(&table, lower.data(), lower.size(), upper.data(), upper.size(), points, &r));
    struct Release {
        datamunge_bayes_GridPosterior* p;
        ~Release() { datamunge_bayes_GridPosterior_free(p); }
    } release{&r};
    const std::size_t d = r.dim, n = r.points;
    auto rows = [](const double* data, std::size_t count, std::size_t width) {
        std::vector<std::vector<double>> m(count);
        for (std::size_t i = 0; i < count; ++i) m[i].assign(data + i * width, data + (i + 1) * width);
        return m;
    };
    GridPosterior out;
    out.log_evidence = r.log_evidence;
    out.mean.assign(r.mean, r.mean + d);
    out.sd.assign(r.sd, r.sd + d);
    out.covariance = rows(r.covariance, d, d);
    out.marginal_grid = rows(r.marginal_grid, d, n);
    out.marginal_density = rows(r.marginal_density, d, n);
    if (r.joint_density) out.joint_density = rows(r.joint_density, n, n);
    out.edge_mass = r.edge_mass;
    return out;
}

} // namespace datamunge::bayes
