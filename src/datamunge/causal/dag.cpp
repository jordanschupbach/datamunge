/// @file dag.cpp
/// @brief C++ wrappers for the native immutable DAG.

#include "dag.hpp"

#include "../plot/detail/diagram.hpp"

namespace datamunge::causal {

/// @brief Native DAG and immutable vector caches required by the C++ reference accessors.
struct DAG::Storage {
    base::Handle<datamunge_causal_DAG, datamunge_causal_DAG_free> graph; ///< Native graph owner.
    std::vector<std::vector<std::size_t>> parents; ///< Sorted parent lists.
    std::vector<std::size_t> order; ///< Cached topological traversal.
};

const datamunge_causal_DAG* DAGAccess::get(const DAG& graph) noexcept {
    return graph.storage_ ? graph.storage_->graph.get() : nullptr;
}

DAG::DAG(std::size_t nodes, const std::vector<std::pair<std::size_t, std::size_t>>& edges) {
    const auto native_edges = native_dag_edges(edges);
    datamunge_causal_DAG* graph = nullptr;
    base::check(datamunge_causal_DAG_create(nodes, native_edges.data(), native_edges.size(), &graph));
    base::Handle<datamunge_causal_DAG, datamunge_causal_DAG_free> owned(graph);
    auto storage = std::make_shared<Storage>();
    storage->graph = std::move(owned);
    storage->parents.resize(nodes);
    for (std::size_t v = 0; v < nodes; ++v) {
        const auto parents = datamunge_causal_DAG_parents(graph, v);
        storage->parents[v].assign(parents.data, parents.data + parents.size);
    }
    const auto order = datamunge_causal_DAG_order(graph);
    storage->order.assign(order.data, order.data + order.size);
    storage_ = std::move(storage);
}

std::size_t DAG::size() const noexcept {
    return datamunge_causal_DAG_size(storage_ ? storage_->graph.get() : nullptr);
}

const std::vector<std::size_t>& DAG::parents(std::size_t node) const {
    static const std::vector<std::vector<std::size_t>> empty; ///< Parent lists of a moved-from graph.
    return (storage_ ? storage_->parents : empty).at(node);
}

const std::vector<std::size_t>& DAG::order() const noexcept {
    static const std::vector<std::size_t> empty; ///< Topological order of a moved-from graph.
    return storage_ ? storage_->order : empty;
}

bool DAG::d_separated(std::size_t x, std::size_t y, const std::vector<std::size_t>& given) const {
    bool result = false;
    base::check(datamunge_causal_DAG_d_separated(storage_ ? storage_->graph.get() : nullptr,
                                               x, y, given.data(), given.size(), &result));
    return result;
}

bool DAG::is_backdoor_adjustment(std::size_t exposure, std::size_t outcome, const std::vector<std::size_t>& given) const {
    bool result = false;
    base::check(datamunge_causal_DAG_is_backdoor_adjustment(storage_ ? storage_->graph.get() : nullptr,
        exposure, outcome, given.data(), given.size(), &result));
    return result;
}

std::optional<std::vector<std::size_t>> DAG::backdoor_adjustment(
    std::size_t exposure, std::size_t outcome, std::size_t max_size, std::size_t max_sets) const {
    std::size_t* indices = nullptr;
    std::size_t size = 0;
    bool found = false;
    base::check(datamunge_causal_DAG_backdoor_adjustment(storage_ ? storage_->graph.get() : nullptr,
        exposure, outcome, max_size, max_sets, &indices, &size, &found));
    const base::CBuffer<std::size_t> owned(indices);
    if (!found) return std::nullopt;
    if (!size) return std::vector<std::size_t>{};
    return std::vector<std::size_t>(indices, indices + size);
}

graphics::Diagram DAG::diagram(const std::vector<graphics::DiagramPoint>& positions,
                               const std::vector<std::string>& labels) const {
    std::vector<datamunge_text> names;
    names.reserve(labels.size());
    for (const auto& label : labels) names.push_back(base::text(label));
    datamunge_plot_Diagram* diagram = nullptr;
    base::check(datamunge_causal_DAG_diagram(storage_ ? storage_->graph.get() : nullptr, graphics::c_points(positions),
        positions.size(), names.data(), names.size(), &diagram));
    return graphics::DiagramAccess::adopt(diagram);
}

std::vector<DagPath> dag_paths(const DAG& graph, std::size_t from, std::size_t to, const std::vector<std::size_t>& given,
                              std::size_t max_paths) {
    datamunge_causal_DagPaths paths{};
    base::check(datamunge_causal_dag_paths(DAGAccess::get(graph),
                                          from, to, given.data(), given.size(), max_paths, &paths));
    const base::Handle<datamunge_causal_DagPaths, datamunge_causal_DagPaths_free> owned(&paths);
    std::vector<DagPath> result;
    result.reserve(paths.size);
    for (std::size_t i = 0; i < paths.size; ++i) {
        const auto& path = paths.paths[i];
        result.push_back({std::vector<std::size_t>(path.nodes, path.nodes + path.size), path.causal, path.backdoor, path.open});
    }
    return result;
}

} // namespace datamunge::causal
