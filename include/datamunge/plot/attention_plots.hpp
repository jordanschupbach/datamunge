#pragma once
/// @file attention_plots.hpp
/// @brief Attention weights as query × key heatmaps per head and layer on one shared scale, and a
///        helper to spread patch-token attention over image pixels.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief One attention head: queries × keys weights (row-major), each row a distribution.
struct AttentionHead {
  std::string title;            ///< Panel title, e.g. "layer 1, head 2".
  std::vector<double> weights;  ///< queries·keys nonnegative weights.
};

/// @brief Options for plot_attention_heads().
struct AttentionHeadsOptions {
  std::vector<std::string> query_labels;  ///< One per query (empty: indices).
  std::vector<std::string> key_labels;    ///< One per key (empty: indices).
  std::size_t columns{0};                 ///< Panels per layout row (0: all in one row).
};

/// @brief Mean entropy, in bits, of a head's attention rows (each row renormalised; zero rows skipped).
/// @param weights queries × keys weights.
/// @param keys Keys per row.
/// @return Mean entropy over nonzero rows.
/// @throws std::invalid_argument If the size is not a multiple of keys or a weight is negative or not finite.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::attention_entropy({0.5, 0.5, 1, 0}, 2)); // 0.5
/// @endcode
/// @see plot_attention_heads()
[[nodiscard]] double attention_entropy(const std::vector<double>& weights, std::size_t keys);

/// @brief Draws each head as a heatmap with queries down the rows and keys across the columns, all
///        on one scale from 0 to the largest weight in any head (colour bar on the last panel), so
///        heads and layers can be compared directly.
///
/// Each panel's subtitle reads "entropy E bits; max W", the mean row entropy (log2 of the keys is
/// uniform attention) and the largest weight.
/// @param heads Heads (at least one), each queries × keys.
/// @param queries Rows per head.
/// @param keys Columns per head.
/// @param options Labels and wrapping.
/// @return The layout.
/// @throws std::invalid_argument For empty input, sizes that disagree, or negative or non-finite weights.
/// @par Example
/// @code
/// const auto l = dm::graphics::plot_attention_heads({{"h", {0.5, 0.5, 1, 0}}}, 2, 2);
/// std::println("{}", l.panel(0).subtitle_text()); // entropy 0.50 bits; max 1
/// @endcode
/// @par References
/// - K. Clark, U. Khandelwal, O. Levy and C. D. Manning (2019). What does BERT look at? An analysis of BERT's attention. BlackboxNLP, 276–286.
/// @see attention_entropy(), expand_patch_map()
[[nodiscard]] RLayout plot_attention_heads(const std::vector<AttentionHead>& heads, std::size_t queries, std::size_t keys,
                                           const AttentionHeadsOptions& options = {});

/// @brief Spreads one value per patch (grid_rows × grid_cols, raster order) over an image of
///        height × width pixels, each pixel taking its patch's value; the image sides must be
///        multiples of the grid sides.
/// @param patch_values grid_rows·grid_cols values.
/// @param grid_rows Patch rows.
/// @param grid_cols Patch columns.
/// @param height Image rows.
/// @param width Image columns.
/// @return height·width values, row-major.
/// @throws std::invalid_argument If sizes do not match or do not divide.
/// @par Example
/// @code
/// const auto m = dm::graphics::expand_patch_map({1, 2}, 1, 2, 2, 4);
/// std::println("{} {}", m[1], m[6]); // 1 2
/// @endcode
/// @see plot_attribution_overlays()
[[nodiscard]] std::vector<double> expand_patch_map(const std::vector<double>& patch_values, std::size_t grid_rows, std::size_t grid_cols,
                                                   std::size_t height, std::size_t width);

} // namespace datamunge::graphics
