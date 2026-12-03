/// @file almeida_pineda.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/almeida_pineda.h).

#include <datamunge/algorithms/almeida_pineda.h>
#include <datamunge/algorithms/almeida_pineda.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::algorithms {
namespace {

using CNet = datamunge_algorithms_AlmeidaPinedaNetwork;

/// @brief A C view of a C++ network (flattened weights; the output list is borrowed).
struct NetView {
    std::vector<double> W;
    CNet c{};
    explicit NetView(const AlmeidaPinedaNetwork& net) {
        const std::size_t n = net.num_units;
        W.assign(n * n, 0.0);
        for (std::size_t i = 0; i < n && i < net.W.size(); ++i) {
            const auto& row = net.W[i];
            if (i >= net.num_inputs && row.size() < n)
                throw std::invalid_argument("almeida_pineda: W must be num_units x num_units");
            for (std::size_t j = 0; j < n && j < row.size(); ++j) W[i * n + j] = row[j];
        }
        if (net.W.size() < n && net.num_inputs < n)
            throw std::invalid_argument("almeida_pineda: W must be num_units x num_units");
        c.num_units = n;
        c.num_inputs = net.num_inputs;
        c.output_units = const_cast<std::size_t*>(net.output_units.data());
        c.output_count = net.output_units.size();
        c.W = W.data();
    }
};

datamunge_algorithms_AlmeidaPinedaSettleOptions c_options(const AlmeidaPinedaSettleOptions& o) {
    return {o.max_iterations, o.tolerance, o.relax};
}

std::vector<std::vector<double>> square(const double* data, std::size_t n) {
    std::vector<std::vector<double>> out(n, std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) out[i][j] = data[i * n + j];
    return out;
}

AlmeidaPinedaNetwork from_c(const CNet& c) {
    AlmeidaPinedaNetwork net;
    net.num_units = c.num_units;
    net.num_inputs = c.num_inputs;
    net.output_units.assign(c.output_units, c.output_units + c.output_count);
    net.W = square(c.W, c.num_units);
    return net;
}

AlmeidaPinedaState from_c(const datamunge_algorithms_AlmeidaPinedaState& c) {
    AlmeidaPinedaState s;
    s.x.assign(c.x, c.x + c.num_units);
    s.a.assign(c.a, c.a + c.num_units);
    s.iterations = c.iterations;
    s.residuals.assign(c.residuals, c.residuals + c.iterations);
    s.converged = c.converged;
    return s;
}

} // namespace

AlmeidaPinedaNetwork almeida_pineda_network(std::size_t num_units, std::size_t num_inputs,
                                            std::vector<std::size_t> output_units, double init_sd, std::uint64_t seed) {
    struct Owner {
        CNet c{};
        ~Owner() { datamunge_algorithms_AlmeidaPinedaNetwork_free(&c); }
    } owner;
    base::check(datamunge_algorithms_almeida_pineda_network(num_units, num_inputs, output_units.data(),
                                                            output_units.size(), init_sd, seed, &owner.c));
    return from_c(owner.c);
}

AlmeidaPinedaState almeida_pineda_settle(const AlmeidaPinedaNetwork& net, const std::vector<double>& input,
                                         const AlmeidaPinedaSettleOptions& options) {
    if (input.size() < net.num_inputs)
        throw std::invalid_argument("almeida_pineda_settle: input shorter than num_inputs");
    const NetView view(net);
    const auto o = c_options(options);
    struct Owner {
        datamunge_algorithms_AlmeidaPinedaState c{};
        ~Owner() { datamunge_algorithms_AlmeidaPinedaState_free(&c); }
    } owner;
    base::check(datamunge_algorithms_almeida_pineda_settle(&view.c, input.data(), input.size(), &o, &owner.c));
    return from_c(owner.c);
}

AlmeidaPinedaGradient almeida_pineda_gradient(const AlmeidaPinedaNetwork& net, const std::vector<double>& input,
                                              const std::vector<double>& target,
                                              const AlmeidaPinedaSettleOptions& options) {
    if (target.size() != net.output_units.size())
        throw std::invalid_argument("almeida_pineda_gradient: one target per output unit is needed");
    if (input.size() < net.num_inputs)
        throw std::invalid_argument("almeida_pineda_settle: input shorter than num_inputs");
    const NetView view(net);
    const auto o = c_options(options);
    struct Owner {
        datamunge_algorithms_AlmeidaPinedaGradient c{};
        ~Owner() { datamunge_algorithms_AlmeidaPinedaGradient_free(&c); }
    } owner;
    base::check(datamunge_algorithms_almeida_pineda_gradient(&view.c, input.data(), input.size(), target.data(),
                                                             target.size(), &o, &owner.c));
    const auto& c = owner.c;
    AlmeidaPinedaGradient g;
    g.error = c.error;
    g.dW = square(c.dW, net.num_units);
    g.forward = from_c(c.forward);
    g.y.assign(c.y, c.y + net.num_units);
    g.adjoint_iterations = c.adjoint_iterations;
    g.adjoint_residuals.assign(c.adjoint_residuals, c.adjoint_residuals + c.adjoint_iterations);
    g.converged = c.converged;
    return g;
}

AlmeidaPinedaResult almeida_pineda_train(const std::vector<std::vector<double>>& inputs,
                                         const std::vector<std::vector<double>>& targets, std::size_t num_units,
                                         std::size_t num_inputs, const std::vector<std::size_t>& output_units,
                                         std::size_t epochs, double learning_rate, std::uint64_t seed,
                                         std::size_t settle_iters, double relax) {
    std::vector<const double*> in_rows, tg_rows;
    std::vector<std::size_t>   in_sizes, tg_sizes;
    for (const auto& r : inputs) {
        in_rows.push_back(r.data());
        in_sizes.push_back(r.size());
    }
    for (const auto& r : targets) {
        tg_rows.push_back(r.data());
        tg_sizes.push_back(r.size());
    }
    struct Owner {
        datamunge_algorithms_AlmeidaPinedaResult c{};
        ~Owner() { datamunge_algorithms_AlmeidaPinedaResult_free(&c); }
    } owner;
    base::check(datamunge_algorithms_almeida_pineda_train(
        in_rows.data(), in_sizes.data(), inputs.size(), tg_rows.data(), tg_sizes.data(), targets.size(), num_units,
        num_inputs, output_units.data(), output_units.size(), epochs, learning_rate, seed, settle_iters, relax,
        &owner.c));
    AlmeidaPinedaResult res;
    res.net = from_c(owner.c.net);
    res.error_history.assign(owner.c.error_history, owner.c.error_history + owner.c.epochs);
    return res;
}

std::vector<double> almeida_pineda_predict(const AlmeidaPinedaNetwork& net, const std::vector<double>& input,
                                           std::size_t settle_iters, double relax) {
    if (input.size() < net.num_inputs)
        throw std::invalid_argument("almeida_pineda_settle: input shorter than num_inputs");
    const NetView view(net);
    std::vector<double> out(net.output_units.size());
    base::check(datamunge_algorithms_almeida_pineda_predict(&view.c, input.data(), input.size(), settle_iters, relax,
                                                            out.data()));
    return out;
}

}  // namespace datamunge::algorithms
