/// @file graph_pooling.cpp
/// @brief Record the native graph pooling formulas with Tensor primitives.

#include "datamunge/nn/graph_pooling.hpp"

#include <datamunge/nn/graph_pooling.h>

#include "ops_impl.hpp"

namespace datamunge::nn {

/// @brief Private top-k and one-hot adapters for hard assignment.
namespace {

/// @brief Select stable top-k node indices with the standard Tensor operation.
datamunge_status top_indices(void* user, std::size_t dest, std::size_t scores, std::int64_t keep) {
  return base::guard([&] {
    auto& workspace = *static_cast<detail::FormulaWorkspace*>(user);
    workspace.store(dest, top_k(workspace.operand(scores), keep).second);
  });
}

/// @brief Form one-hot assignment rows in the requested dtype.
datamunge_status
assignment(void* user, std::size_t dest, std::size_t indices, std::int64_t nodes, int dtype) {
  return base::guard([&] {
    auto& workspace = *static_cast<detail::FormulaWorkspace*>(user);
    workspace.store(
        dest, one_hot(workspace.operand(indices), nodes, 1.0, 0.0, static_cast<DType>(dtype)));
  });
}

} // namespace

GraphPool coarsen_graph(const Tensor& features, const Tensor& adjacency, const Tensor& assignment) {
  const Tensor             inputs[] = {features, adjacency, assignment};
  detail::FormulaWorkspace workspace(inputs);
  const auto               backend = workspace.backend();
  base::check(datamunge_nn_coarsen_graph(&backend));
  return {
      workspace.operand(DATAMUNGE_NN_FORMULA_RESULT),
      workspace.operand(DATAMUNGE_NN_FORMULA_TEMP),
      assignment};
}

GraphPool graph_topk_pool(
    const Tensor& features,
    const Tensor& adjacency,
    const Tensor& scores,
    std::int64_t  keep) {
  const Tensor                        inputs[] = {features, adjacency, scores};
  detail::FormulaWorkspace            workspace(inputs);
  const datamunge_nn_GraphPoolBackend backend{workspace.backend(), top_indices, assignment};
  base::check(datamunge_nn_graph_topk_pool(&backend, keep));
  return {
      workspace.operand(DATAMUNGE_NN_FORMULA_RESULT),
      workspace.operand(DATAMUNGE_NN_FORMULA_TEMP),
      workspace.operand(DATAMUNGE_NN_FORMULA_AUX)};
}

} // namespace datamunge::nn
