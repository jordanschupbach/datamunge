#pragma once
/// @file upgma.hpp
/// @brief Checked native upgma and actual producing diagnostics.
#include <cmath>
#include <cstddef>
#include <datamunge/plot/plot.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace datamunge::algorithms {
/// @brief One actual size-weighted cluster merge.
/// @par Example
/// @code
/// dm::algorithms::UPGMAMerge m{};
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct UPGMAMerge {
  int    left{0};       ///< Actual first child ID, leaf IDs below n.
  int    right{0};      ///< Actual second child ID.
  double height{0};     ///< Half the actual selected distance.
  int    id{0};         ///< New cluster ID, n+merge index.
  int    left_size{0};  ///< Actual leaf count in left cluster.
  int    right_size{0}; ///< Actual leaf count in right cluster.
};
/// @brief Actual UPGMA merge sequence and selected work.
/// @par Example
/// @code
/// auto r=dm::algorithms::upgma({{0,2},{2,0}});
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct UPGMAResult {
  std::vector<UPGMAMerge> merges;              ///< Actual producer merge order, root last.
  std::size_t             pair_checks{0};      ///< Actual active-cluster distance inspections.
  std::size_t             distance_updates{0}; ///< Actual new-cluster weighted averages.
};
/// @brief Build a size-weighted average-linkage rooted tree.
/// Active-row first encounter breaks equal-distance ties. Weighted means use long double intermediate arithmetic. O(n^3) pair scanning and O(n^2) storage. Leaf heights0; ultrametric output does not establish a molecular clock in the data.
/// @param dist Owned finite nonnegative exactly symmetric square matrix, zero diagonal, <=500 leaves.
/// @return Actual merges, cluster sizes and counters;0/1 leaf yields no merges.
/// @throws std::invalid_argument Invalid matrix shape, symmetry or distances.
/// @throws std::length_error More than500 leaves.
/// @par Example
/// @code
/// auto r=dm::algorithms::upgma({{0,2},{2,0}}); //height1
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
UPGMAResult upgma(std::vector<std::vector<double>> dist);

/// @brief Draw a canonical UPGMA merge result with actual branch heights.
/// Iterative traversal lays each subtree over a contiguous leaf interval. O(n) layout; caller owns saving the figure.
/// @param result Unmodified output of upgma.
/// @param n Original leaf count.
/// @param labels One label per leaf, or empty for numeric labels.
/// @return Owned native dendrogram plot.
/// @throws std::invalid_argument Result/label shape mismatch.
/// @par Example
/// @code
/// auto r=dm::algorithms::upgma({{0,2},{2,0}});auto p=dm::algorithms::upgma_plot(r,2);
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
graphics::RPlot
upgma_plot(const UPGMAResult& result, std::size_t n, const std::vector<std::string>& labels = {});

} // namespace datamunge::algorithms
