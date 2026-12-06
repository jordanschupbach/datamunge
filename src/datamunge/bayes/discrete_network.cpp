/// @file discrete_network.cpp
/// @brief C++ adapters for the native categorical network.
#include "discrete_network_bridge.hpp"
#include <datamunge/base/bridge.hpp>

#include "../causal/dag.hpp"

namespace datamunge::bayes {

/// @brief Container and graph adapters for the native network.
namespace {

/// @brief Native model ownership shared by copies of the C++ facade.
using Network = std::shared_ptr<const datamunge_bayes_DiscreteBayesianNetwork>;
/// @brief Observation or sample matrix in row-major order.
using Cases = linalg::DenseMatrix<std::size_t>;

/// @brief Borrows the contiguous count vector.
datamunge_cvec_sz count_view(const std::vector<std::size_t>& counts) {
    return datamunge_cvec_sz_of(counts.data(), counts.size());
}

/// @brief Borrows the row-major categorical matrix.
datamunge_cmat_sz case_view(const Cases& data) {
    return datamunge_cmat_sz_of(data.data().data(), data.rows(), data.cols());
}

/// @brief Takes ownership of a C model returned by a successful call.
Network own(datamunge_bayes_DiscreteBayesianNetwork* model) {
    return Network(model, datamunge_bayes_DiscreteBayesianNetwork_free);
}

/// @brief Constructs an immutable C model using borrowed C++ input views.
Network create(const causal::DAG& graph, const std::vector<std::size_t>& counts,
               const std::vector<std::vector<double>>& probabilities) {
    std::vector<datamunge_cvec_f64> tables;
    tables.reserve(probabilities.size());
    for (const auto& table : probabilities) tables.push_back(base::cview(table));
    datamunge_bayes_DiscreteBayesianNetwork* model = nullptr;
    base::check(datamunge_bayes_DiscreteBayesianNetwork_create(causal::DAGAccess::get(graph), count_view(counts),
        tables.data(), tables.size(), &model));
    return own(model);
}

/// @brief Reconstructs the C++ graph facade for a learned native structure.
causal::DAG copy_graph(const datamunge_causal_DAG* graph) {
    const auto n = datamunge_causal_DAG_size(graph);
    std::vector<std::pair<std::size_t, std::size_t>> edges;
    if (n) edges.reserve(n - 1);
    for (std::size_t node = 0; node < n; ++node) {
        const auto parents = datamunge_causal_DAG_parents(graph, node);
        for (std::size_t p = 0; p < parents.size; ++p)
            edges.emplace_back(datamunge_cvec_sz_get(parents, p), node);
    }
    return causal::DAG(n, edges);
}

} // namespace

DiscreteBayesianNetwork::DiscreteBayesianNetwork(const causal::DAG& graph, const std::vector<std::size_t>& counts,
    const std::vector<std::vector<double>>& probabilities)
    : DiscreteBayesianNetwork(graph, create(graph, counts, probabilities)) {}

DiscreteBayesianNetwork::DiscreteBayesianNetwork(causal::DAG graph, Network native)
    : native_(std::move(native)), graph_(std::move(graph)) {
    const auto n = graph_.size();
    cardinalities_.resize(n);
    tables_.reserve(n);
    for (std::size_t node = 0; node < n; ++node) {
        const auto row = datamunge_bayes_DiscreteBayesianNetwork_table(native_.get(), node, &cardinalities_[node]);
        tables_.emplace_back(row.data, row.data + row.size);
    }
}

std::vector<double> DiscreteBayesianNetwork::marginal(std::size_t query, const DiscreteAssignments& evidence,
    const DiscreteAssignments& intervention, std::size_t max_assignments) const {
    const auto observed = native_assignments(evidence), fixed = native_assignments(intervention);
    double* values = nullptr;
    base::check(datamunge_bayes_DiscreteBayesianNetwork_marginal(native_.get(), query, observed.data(), observed.size(),
        fixed.data(), fixed.size(), max_assignments, &values));
    const base::CBuffer<double> owned(values);
    return {values, values + cardinalities_[query]};
}

Cases DiscreteBayesianNetwork::sample(std::size_t n, std::uint64_t seed, const DiscreteAssignments& intervention) const {
    const auto fixed = native_assignments(intervention);
    std::size_t* values = nullptr;
    base::check(datamunge_bayes_DiscreteBayesianNetwork_sample(native_.get(), n, seed, fixed.data(), fixed.size(), &values));
    const base::CBuffer<std::size_t> owned(values);
    const auto columns = graph_.size();
    if (!values) return Cases(n, columns);
    return Cases(n, columns, std::vector<std::size_t>(values, values + n * columns));
}

DiscreteBayesianNetwork fit_discrete_network(const causal::DAG& graph, const std::vector<std::size_t>& cardinalities,
                                             const linalg::DenseMatrix<std::size_t>& data, double alpha) {
    datamunge_bayes_DiscreteBayesianNetwork* model = nullptr;
    base::check(datamunge_bayes_fit_discrete_network(causal::DAGAccess::get(graph), count_view(cardinalities),
        case_view(data), alpha, &model));
    return DiscreteBayesianNetwork(graph, own(model));
}

DiscreteBayesianNetwork fit_chow_liu(const linalg::DenseMatrix<std::size_t>& data,
                                     const std::vector<std::size_t>& cardinalities, std::size_t root, double alpha) {
    datamunge_bayes_DiscreteBayesianNetwork* model = nullptr;
    base::check(datamunge_bayes_fit_chow_liu(case_view(data), count_view(cardinalities), root, alpha, &model));
    auto native = own(model);
    auto graph = copy_graph(datamunge_bayes_DiscreteBayesianNetwork_graph(native.get()));
    return DiscreteBayesianNetwork(std::move(graph), std::move(native));
}

} // namespace datamunge::bayes
