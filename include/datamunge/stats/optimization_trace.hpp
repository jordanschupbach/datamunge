#pragma once
/// @file optimization_trace.hpp
/// @brief A record of an iterative embedding optimisation: loss by iteration and snapshots.

#include <datamunge/linalg/dense_matrix.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Loss values and embedding snapshots recorded while an iterative method runs.
///
/// Filled by methods that support tracing (e.g. TSNE with TSNEOptions::trace_every and
/// TSNEOptions::snapshot_iterations); any optimiser can fill one by hand for plot_optimization_trace().
struct OptimizationTrace {
  std::string loss_name{"loss"};                  ///< Name of the recorded loss, e.g. "KL(P||Q)".
  std::vector<std::size_t> iteration;             ///< Steps taken when each loss value was recorded.
  std::vector<double> loss;                       ///< Loss values, aligned with iteration.
  std::vector<std::size_t> snapshot_iteration;    ///< Steps taken when each snapshot was stored.
  std::vector<linalg::DenseMatrix<double>> snapshots; ///< Embeddings, aligned with snapshot_iteration.
  std::size_t phase_change{0};                    ///< Step at which the optimiser changes phase (e.g. end of early exaggeration); 0 for none.
  std::string phase_label;                        ///< Label for the phase change.
};

} // namespace datamunge::stats
