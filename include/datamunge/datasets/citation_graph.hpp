/// @file
/// @brief Verified Cora citation graph and stratified classification split.
#pragma once

#include <datamunge/nn/tensor.hpp>

#include <filesystem>

namespace datamunge::datasets {

/// @brief Own normalized features, sparse graph entries, and label splits for Cora.
///
/// Edges are sorted by receiver then source, with a single undirected
/// connection per pair and one self-loop per node.
/// @par Example
/// @code
/// const auto data = dm::datasets::load_cora();
/// std::println("Training labels {}", data.training.size(0)); // 140
/// @endcode
/// @par References
/// - Kipf and Welling, Cora fixture for pygcn,
///   https://github.com/tkipf/pygcn/tree/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora
/// @see load_cora()
struct CoraCitationGraph {
  nn::Tensor features; ///< Float32 [2708,1433] row-normalized bag-of-words features.
  nn::Tensor labels; ///< Int32 [2708] class IDs, numbered in first-occurrence order.
  nn::Tensor coordinates; ///< Int64 [E,2] receiver and source indices.
  nn::Tensor weights; ///< Float32 [E] symmetrically degree-normalized edge weights.
  nn::Tensor training; ///< Int32 [140] training node indices, 20 per class.
  nn::Tensor test; ///< Int32 [2568] remaining node indices.
};

/// @brief Load the checksum-verified Cora graph and its reproducible label split.
///
/// Fetches the two original Cora tables if absent. Feature rows sum to one
/// when nonempty. Citations are symmetrized and deduplicated, then unit
/// self-loops are added. Each edge receives weight 1/sqrt(degree[i]*degree[j]).
/// Class groups are shuffled with MT19937 seed 49301 and the first 20
/// members of each group provide training labels.
/// @param directory Dataset cache path. Empty uses data_home()/cora.
/// @return Owned CPU tensors with the normalized graph, labels and split.
/// @throws std::runtime_error For download, checksum, I/O or malformed dataset errors.
/// @par Example
/// @code
/// const auto data = dm::datasets::load_cora();
/// std::println("Held-out labels {}", data.test.size(0)); // 2568
/// @endcode
/// @par References
/// - Kipf and Welling, Semi-Supervised Classification with Graph Convolutional Networks,
///   https://arxiv.org/abs/1609.02907
/// - Pinned original Cora files, https://github.com/tkipf/pygcn/tree/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora
/// @see CoraCitationGraph, fetch_file()
CoraCitationGraph load_cora(const std::filesystem::path& directory = {});

} // namespace datamunge::datasets
