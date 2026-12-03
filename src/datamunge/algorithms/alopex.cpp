/// @file alopex.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/alopex.h).

#include <datamunge/algorithms/alopex.h>
#include <datamunge/algorithms/alopex.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::algorithms {
namespace {

using CostFn = std::function<double(const std::vector<double>&)>;

datamunge_status cost_trampoline(const double* w, std::size_t dim, void* user, double* out) {
    return base::guard([&] { *out = (*static_cast<const CostFn*>(user))(std::vector<double>(w, w + dim)); });
}

} // namespace

AlopexResult alopex_minimize(const std::function<double(const std::vector<double>&)>& cost,
                             std::size_t dim, const std::vector<double>& init,
                             const AlopexParameters& params) {
    const datamunge_algorithms_AlopexParameters p{params.step,       params.temperature, params.cooling,
                                                  params.iterations, params.seed,        params.record_path};
    struct Owner {
        datamunge_algorithms_AlopexResult c{};
        ~Owner() { datamunge_algorithms_AlopexResult_free(&c); }
    } owner;
    base::check(datamunge_algorithms_alopex_minimize(cost_trampoline, const_cast<CostFn*>(&cost), dim, init.data(),
                                                     init.size(), &p, &owner.c));
    const auto&  c = owner.c;
    AlopexResult r;
    r.best_parameters.assign(c.best_parameters, c.best_parameters + c.dim);
    r.best_cost = c.best_cost;
    r.cost_history.assign(c.cost_history, c.cost_history + c.iterations);
    r.initial_cost = c.initial_cost;
    r.temperature_history.assign(c.temperature_history, c.temperature_history + c.iterations);
    r.parameter_history.reserve(c.path_rows);
    for (std::size_t n = 0; n < c.path_rows; ++n)
        r.parameter_history.emplace_back(c.parameter_history + n * c.dim, c.parameter_history + (n + 1) * c.dim);
    return r;
}

std::vector<std::vector<double>> alopex_correlations(const AlopexResult& result,
                                                     const std::vector<double>& init) {
    const auto&       path = result.parameter_history;
    const std::size_t dim  = init.size();
    std::vector<const double*> rows;
    rows.reserve(path.size());
    for (const auto& row : path) {
        if (row.size() < dim) throw std::invalid_argument("alopex_correlations: path rows shorter than init");
        rows.push_back(row.data());
    }
    std::vector<double> flat(path.size() * dim);
    base::check(datamunge_algorithms_alopex_correlations(rows.data(), rows.size(), result.cost_history.data(),
                                                         result.cost_history.size(), result.initial_cost, init.data(),
                                                         dim, flat.data()));
    std::vector<std::vector<double>> C(path.size());
    for (std::size_t n = 0; n < path.size(); ++n) C[n].assign(flat.begin() + n * dim, flat.begin() + (n + 1) * dim);
    return C;
}

}  // namespace datamunge::algorithms
