/// @file dendrogram_plots.cpp
/// @brief C++ vector and plot adapters for native dendrogram calculations.

#include <datamunge/stats/dendrogram_plots.hpp>

#include <datamunge/stats/dendrogram_plots.h>

#include "../plot/detail/builder.hpp"

#include <stdexcept>

namespace datamunge::stats {

/// @brief Adapters for C++ matrices and merge records.
namespace {

/// @brief Owns the converted records while lending their storage to C.
struct NativeTree {
  std::vector<datamunge_stats_AgglomerativeClustering_Merge> merges; ///< Converted merge history.
  std::size_t leaves;                                               ///< Number of original observations.

  /// @brief Converts history records and retains the declared leaf count.
  NativeTree(const MergeHistory& history, std::size_t n) : leaves(n) {
    merges.reserve(history.size());
    for (const auto& m : history) merges.push_back({m.cluster_a, m.cluster_b, m.distance, m.size});
  }

  /// @brief Borrows the records for a native operation.
  datamunge_stats_MergeHistory view() const { return {merges.data(), merges.size(), leaves}; }
};

/// @brief Copies native merge records into the original C++ value type.
MergeHistory copy_merges(const std::vector<datamunge_stats_AgglomerativeClustering_Merge>& merges) {
  MergeHistory result;
  result.reserve(merges.size());
  for (const auto& m : merges) result.push_back({m.cluster_a, m.cluster_b, m.distance, m.size});
  return result;
}

/// @brief Copies a nested C++ matrix to contiguous storage while checking its shape.
struct NativeMatrix {
  std::vector<double> values; ///< Contiguous row-major elements.
  std::size_t rows;           ///< Number of observations.
  std::size_t cols;           ///< Number of features per observation.

  /// @brief Preserves row/column order and reports ragged input with the caller's message.
  NativeMatrix(const std::vector<std::vector<double>>& matrix, const char* ragged)
      : rows(matrix.size()), cols(rows ? matrix.front().size() : 0) {
    if (rows && cols > values.max_size() / rows) throw std::length_error("dendrogram: matrix is too large");
    values.reserve(rows * cols);
    for (const auto& row : matrix) {
      if (row.size() != cols) throw std::invalid_argument(ragged);
      values.insert(values.end(), row.begin(), row.end());
    }
  }

  /// @brief Borrows the contiguous storage in a C matrix view.
  datamunge_cmat_f64 view() const { return datamunge_cmat_f64_of(values.data(), rows, cols); }
};

/// @brief Converts a C++ linkage without passing unknown enum values across the C ABI.
datamunge_stats_LinkageCriterion native_linkage(LinkageCriterion linkage) {
  switch (linkage) {
    case LinkageCriterion::Single: return DATAMUNGE_STATS_LINKAGE_SINGLE;
    case LinkageCriterion::Complete: return DATAMUNGE_STATS_LINKAGE_COMPLETE;
    case LinkageCriterion::Average: return DATAMUNGE_STATS_LINKAGE_AVERAGE;
    case LinkageCriterion::Ward: return DATAMUNGE_STATS_LINKAGE_WARD;
  }
  return DATAMUNGE_STATS_LINKAGE_UNKNOWN;
}

/// @brief Converts the tree's grow direction to its native enum.
datamunge_stats_DendrogramSide native_side(DendrogramSide side) {
  switch (side) {
    case DendrogramSide::Left: return DATAMUNGE_STATS_DENDROGRAM_LEFT;
    case DendrogramSide::Top: return DATAMUNGE_STATS_DENDROGRAM_TOP;
    case DendrogramSide::Right: return DATAMUNGE_STATS_DENDROGRAM_RIGHT;
    default: return DATAMUNGE_STATS_DENDROGRAM_BOTTOM;
  }
}

} // namespace

std::vector<std::size_t> dendrogram_order(const MergeHistory& m, std::size_t n) {
  const NativeTree tree(m, n);
  std::vector<std::size_t> order(n);
  base::check(datamunge_stats_dendrogram_order(tree.view(), datamunge_vec_sz_of(order.data(), order.size())));
  return order;
}

void add_dendrogram(graphics::RPlot& plot, const MergeHistory& m, std::size_t n, DendrogramSide side,
    double base, double depth, graphics::RGBA color, double width, const std::vector<graphics::RGBA>& merge_colors) {
  const NativeTree tree(m, n);
  const datamunge_stats_DendrogramStyle style{native_side(side), base, depth, graphics::detail::c(color), width};
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_add_dendrogram(builder.c(), tree.view(), style,
      graphics::detail::c(merge_colors), merge_colors.size()));
}

std::vector<std::size_t> cut_tree(const MergeHistory& m, std::size_t n, std::size_t k) {
  const NativeTree tree(m, n);
  std::vector<std::size_t> labels(n);
  base::check(datamunge_stats_cut_tree(tree.view(), k, datamunge_vec_sz_of(labels.data(), labels.size())));
  return labels;
}

graphics::RPlot plot_dendrogram_cut(const MergeHistory& m, std::size_t n, std::size_t k,
    const std::vector<std::string>& leaf_labels, std::optional<double> cophenetic) {
  const NativeTree tree(m, n);
  const graphics::detail::TextArray text(leaf_labels);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_dendrogram_cut(builder.c(), tree.view(), k,
      text.data(), text.size(), cophenetic ? &*cophenetic : nullptr));
  return plot;
}

MergeHistory rotate_to_match(const MergeHistory& tree, std::size_t n, const std::vector<std::size_t>& reference) {
  NativeTree native(tree, n);
  base::check(datamunge_stats_rotate_to_match(native.view(), datamunge_cvec_sz_of(reference.data(), reference.size()),
      native.merges.data(), native.merges.size()));
  return copy_merges(native.merges);
}

double entanglement(const MergeHistory& a, const MergeHistory& b, std::size_t n) {
  const NativeTree left(a, n), right(b, n);
  double result = 0;
  base::check(datamunge_stats_entanglement(left.view(), right.view(), &result));
  return result;
}

graphics::RPlot plot_tanglegram(const MergeHistory& a, const MergeHistory& b, std::size_t n,
    const std::vector<std::string>& leaf_labels, const std::string& left_title,
    const std::string& right_title, std::size_t k) {
  const NativeTree left(a, n), right(b, n);
  const graphics::detail::TextArray text(leaf_labels);
  const datamunge_stats_TanglegramOptions options{
      text.data(), text.size(), base::text(left_title), base::text(right_title), k};
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_tanglegram(builder.c(), left.view(), right.view(), &options));
  return plot;
}

MergeHistory merge_history(const std::vector<std::vector<double>>& data, LinkageCriterion linkage) {
  if (data.size() < 2 || data[0].empty()) throw std::invalid_argument("merge_history: need at least 2 non-empty rows");
  const NativeMatrix matrix(data, "merge_history: ragged rows");
  std::vector<datamunge_stats_AgglomerativeClustering_Merge> merges(data.size() - 1);
  base::check(datamunge_stats_merge_history(matrix.view(), native_linkage(linkage), merges.data(), merges.size()));
  return copy_merges(merges);
}

double cophenetic_correlation(const std::vector<std::vector<double>>& x, const MergeHistory& m) {
  if (x.size() < 3) throw std::invalid_argument("cophenetic_correlation: need at least 3 rows");
  const NativeMatrix matrix(x, "cophenetic_correlation: ragged rows");
  const NativeTree tree(m, x.size());
  double result = 0;
  base::check(datamunge_stats_cophenetic_correlation(matrix.view(), tree.view(), &result));
  return result;
}

graphics::RPlot plot_clustered_heatmap(const std::vector<std::vector<double>>& values, const std::vector<std::string>& row_labels,
    const std::vector<std::string>& col_labels, const ClusteredHeatmapOptions& o) {
  if (values.size() < 2 || values[0].size() < 2)
    throw std::invalid_argument("plot_clustered_heatmap: need at least a 2 x 2 matrix");
  const NativeMatrix matrix(values, "plot_clustered_heatmap: ragged matrix");
  const graphics::detail::TextArray row_text(row_labels), col_text(col_labels);
  const datamunge_stats_ClusteredHeatmapOptions options{
      native_linkage(o.linkage), o.standardize_columns, base::text(o.title), base::text(o.color_bar_label)};
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_clustered_heatmap(builder.c(), matrix.view(), row_text.data(), row_text.size(),
      col_text.data(), col_text.size(), &options));
  return plot;
}

} // namespace datamunge::stats
