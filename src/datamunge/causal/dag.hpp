#pragma once
/// @file dag.hpp
/// @brief Private bridge from a C++ DAG to the underlying native handle.

#include <datamunge/causal/dag.h>
#include <datamunge/causal/dag.hpp>

namespace datamunge::causal {

/// @brief Native handle access for C++ wrappers around causal graph routines.
struct DAGAccess {
    /// @brief Borrows the C graph behind a C++ DAG.
    /// @param graph The owner of the native graph.
    /// @return The handle, or null for a moved-from DAG.
    static const datamunge_causal_DAG* get(const DAG& graph) noexcept;
};

/// @brief Copies C++ edge pairs into native edge records without changing their order.
/// @param edges The parent-child or undirected pairs.
/// @return The native records.
inline std::vector<datamunge_causal_DagEdge> native_dag_edges(
    const std::vector<std::pair<std::size_t, std::size_t>>& edges) {
    std::vector<datamunge_causal_DagEdge> result;
    result.reserve(edges.size());
    for (const auto& [from, to] : edges) result.push_back({from, to});
    return result;
}

} // namespace datamunge::causal
