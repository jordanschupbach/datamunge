#pragma once
/// @file tree_structure.hpp
/// @brief A model-independent view of a fitted binary axis-aligned decision tree, shared by the
/// tree models and the tree plots.

#include <cstddef>
#include <vector>

namespace datamunge::stats {

/// @brief One node of a fitted binary tree whose internal nodes ask \f$x_j\le c\f$.
///
/// Node 0 is the root. Rows with \f$x_j\le c\f$ go to `left`, the others to `right`.
struct BinaryTreeNode {
    bool leaf{true};                  ///< True for a leaf.
    std::size_t feature{0};           ///< Split predictor index (internal nodes).
    double threshold{0.0};            ///< Split threshold (internal nodes).
    std::size_t left{0};              ///< Left child index (internal nodes).
    std::size_t right{0};             ///< Right child index (internal nodes).
    std::size_t depth{0};             ///< Depth; the root has depth 0.
    std::size_t samples{0};           ///< Training rows reaching the node.
    double value{0.0};                ///< Prediction: the mean response (regression) or the class index (classification).
    double impurity{0.0};             ///< Node impurity: mean squared error (regression) or the split criterion (classification).
    std::vector<double> class_counts; ///< Training rows per class (classification); empty for regression.
};

} // namespace datamunge::stats
