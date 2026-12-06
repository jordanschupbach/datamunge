/// @file index_calculus_analysis.cpp
/// @brief C++ adapters for native illustrative models and preparation diagrams.
#include <datamunge/algorithms/index_calculus_analysis.h>

#include <datamunge/algorithms/index_calculus_analysis.hpp>

#include "../plot/detail/diagram.hpp"
#include "index_calculus_impl.hpp"

namespace datamunge::algorithms {
namespace {
/// @brief Return relation metadata without copying a powers vector.
datamunge_algorithms_IndexCalculusRelationShape relation_at(
    const void* context,
    std::size_t index) noexcept {
  const auto& relation =
      static_cast<const IndexCalculusPreparationTrace*>(context)->relations[index];
  return {relation.attempt, relation.exponent, relation.residue, relation.powers.size()};
}
/// @brief Return stage metadata without copying a solution vector.
datamunge_algorithms_IndexCalculusStage stage_at(const void* context, std::size_t index) noexcept {
  const auto& stage = static_cast<const IndexCalculusPreparationTrace*>(context)->stages[index];
  return {stage.prime, stage.modulus, stage.rank, nullptr, stage.solution.size()};
}
} // namespace

std::vector<IndexCalculusModelPoint> index_calculus_cost_models(
    const std::vector<double>& bits,
    double                     c) {
  datamunge_algorithms_IndexCalculusModelPoint* native = nullptr;
  base::check(
      datamunge_algorithms_index_calculus_cost_models(bits.data(), bits.size(), c, &native));
  const base::CBuffer<datamunge_algorithms_IndexCalculusModelPoint> owner(native);
  std::vector<IndexCalculusModelPoint>                              points;
  points.reserve(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i)
    points.push_back({native[i].bits, native[i].index_log10, native[i].generic_log10});
  return points;
}

graphics::Diagram index_calculus_preparation_diagram(
    const IndexCalculusPreparationTrace& trace,
    std::size_t                          max_variables,
    std::size_t                          max_stages) {
  const auto table = index_calculus_detail::table_view(trace.table);
  const datamunge_algorithms_IndexCalculusHistoryView history{
      &trace, trace.relations.size(), relation_at, trace.stages.size(), stage_at};
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_index_calculus_preparation_diagram(
      &table, history, max_variables, max_stages, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}
} // namespace datamunge::algorithms
