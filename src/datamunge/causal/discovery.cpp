/// @file discovery.cpp
/// @brief C++ wrappers for native Gaussian conditional independence and PC-stable discovery.

#include <datamunge/causal/discovery.h>
#include <datamunge/causal/discovery.hpp>

#include "dag.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::causal {

/// @brief Private conversions between C++ records and native discovery inputs.
namespace {

/// @brief Borrows a row-major data matrix for one native call.
datamunge_cmat_f64 data_view(const linalg::DenseMatrix<double>& data) {
    return datamunge_cmat_f64_of(data.data().data(), data.rows(), data.cols());
}

/// @brief Converts native edge records to the public C++ pairs.
std::vector<std::pair<std::size_t, std::size_t>> cpp_edges(const datamunge_causal_DagEdge* edges, std::size_t size) {
    std::vector<std::pair<std::size_t, std::size_t>> result;
    result.reserve(size);
    for (std::size_t i = 0; i < size; ++i) result.emplace_back(edges[i].from, edges[i].to);
    return result;
}

} // namespace

GaussianCITest gaussian_ci_test(const linalg::DenseMatrix<double>& data, std::size_t x, std::size_t y,
                                const std::vector<std::size_t>& given) {
    datamunge_causal_GaussianCITest result{};
    base::check(datamunge_causal_gaussian_ci_test(data_view(data), x, y, given.data(), given.size(), &result));
    return {result.correlation, result.p_value};
}

PCResult pc_stable(const linalg::DenseMatrix<double>& data, PCOptions options) {
    const datamunge_causal_PCOptions native{options.alpha, options.max_conditioning, options.max_tests};
    datamunge_causal_PCResult result{};
    base::check(datamunge_causal_pc_stable(data_view(data), &native, &result));
    const base::Handle<datamunge_causal_PCResult, datamunge_causal_PCResult_free> owned(&result);
    return {result.nodes, cpp_edges(result.directed, result.n_directed),
            cpp_edges(result.undirected, result.n_undirected), result.tests, result.orientation_conflicts};
}

graphics::Diagram PCResult::diagram(const std::vector<graphics::DiagramPoint>& positions,
                                    const std::vector<std::string>& labels) const {
    const auto arrows = native_dag_edges(directed), links = native_dag_edges(undirected);
    std::vector<datamunge_text> names;
    names.reserve(labels.size());
    for (const auto& label : labels) names.push_back(base::text(label));
    datamunge_plot_Diagram* diagram = nullptr;
    base::check(datamunge_causal_pc_diagram(nodes, arrows.data(), arrows.size(), links.data(), links.size(),
        graphics::c_points(positions), positions.size(), names.data(), names.size(), &diagram));
    return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::causal
