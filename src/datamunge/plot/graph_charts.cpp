/// @file graph_charts.cpp
/// @brief Dendrograms, network layouts, Sankey/alluvial diagrams, UpSet and correlation plots.

#include <datamunge/plot/graph_charts.hpp>
#include <datamunge/plot/correlation_plot.h>
#include <datamunge/plot/dendrogram.h>
#include <datamunge/plot/network_layout.h>
#include <datamunge/plot/sankey.h>
#include <datamunge/plot/upset.h>

#include "detail/builder.hpp"

namespace datamunge::graphics {

/// @brief File-local adapters for the C chart APIs.
namespace {

/// @brief Copies merge records into their native representation.
std::vector<datamunge_plot_DendrogramMerge> native_merges(const std::vector<DendrogramMerge>& merges) {
  std::vector<datamunge_plot_DendrogramMerge> native;
  native.reserve(merges.size());
  for (const auto& merge : merges) native.push_back({merge.left, merge.right, merge.height});
  return native;
}

/// @brief Keeps borrowed stage label views alive while a native flow chart is drawn.
class FlowStages {
 public:
  /// @brief Builds native stage views over the input strings.
  explicit FlowStages(const std::vector<std::vector<std::string>>& stages) {
    labels_.reserve(stages.size());
    rows.reserve(stages.size());
    for (const auto& stage : stages) {
      const auto& labels = labels_.emplace_back(stage);
      rows.push_back({labels.data(), labels.size()});
    }
  }

  std::vector<datamunge_plot_FlowStage> rows; ///< Native stage views.

 private:
  std::vector<detail::TextArray> labels_; ///< Owns each stage's view array.
};

} // namespace

std::vector<DendrogramMerge> average_linkage(const std::vector<std::vector<double>>& distances) {
  const auto rows = detail::rows(distances);
  std::vector<datamunge_plot_DendrogramMerge> native(rows.empty() ? 0 : rows.size() - 1);
  base::check(datamunge_plot_average_linkage(rows.data(), rows.size(), native.data()));
  std::vector<DendrogramMerge> out;
  out.reserve(native.size());
  for (const auto& merge : native) out.push_back({merge.left, merge.right, merge.height});
  return out;
}

std::vector<std::size_t> dendrogram_order(const std::vector<DendrogramMerge>& merges) {
  const auto native = native_merges(merges);
  std::vector<std::size_t> out(native.size() + 1);
  base::check(datamunge_plot_dendrogram_order(native.data(), native.size(), out.data()));
  return out;
}

std::vector<std::size_t> cut_dendrogram(const std::vector<DendrogramMerge>& merges, double height) {
  const auto native = native_merges(merges);
  std::vector<std::size_t> out(native.size() + 1);
  base::check(datamunge_plot_cut_dendrogram(native.data(), native.size(), height, out.data()));
  return out;
}

RPlot dendrogram(const std::vector<DendrogramMerge>& merges, const DendrogramOptions& options) {
  const auto native = native_merges(merges);
  const detail::TextArray labels(options.labels);
  const datamunge_plot_DendrogramOptions copt{labels.data(), labels.size(), options.cut_height, options.horizontal,
      detail::c(options.palette), options.palette.size(), detail::c(options.color)};
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_dendrogram(builder.c(), native.data(), native.size(), &copt));
  return plot;
}

namespace {

/// @brief Converts a C++ layout choice, using force placement for unknown modes.
datamunge_plot_NetworkLayout native_layout(NetworkLayout layout) {
  switch (layout) {
    case NetworkLayout::force: return DATAMUNGE_PLOT_NETWORK_FORCE;
    case NetworkLayout::circular: return DATAMUNGE_PLOT_NETWORK_CIRCULAR;
    case NetworkLayout::layered: return DATAMUNGE_PLOT_NETWORK_LAYERED;
  }
  return DATAMUNGE_PLOT_NETWORK_FORCE;
}

} // namespace

std::vector<std::array<double, 2>> network_layout(const std::vector<std::vector<double>>& adjacency, NetworkLayout layout,
                                                  unsigned seed, std::size_t iterations) {
  const auto rows = detail::rows(adjacency);
  std::vector<datamunge_plot_DiagramPoint> native(rows.size());
  base::check(datamunge_plot_network_layout(rows.data(), rows.size(), native_layout(layout), seed, iterations, native.data()));
  std::vector<std::array<double, 2>> positions;
  positions.reserve(native.size());
  for (const auto& point : native) positions.push_back({point.x, point.y});
  return positions;
}

RPlot network_plot(const std::vector<std::vector<double>>& adjacency, const NetworkOptions& options) {
  const auto rows = detail::rows(adjacency);
  const detail::TextArray labels(options.labels);
  const datamunge_plot_NetworkOptions native{labels.data(), labels.size(), native_layout(options.layout), options.directed,
      options.max_edge_width, options.signed_colors, detail::c(options.node_colors), options.node_colors.size(), options.seed};
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_network_plot(builder.c(), rows.data(), rows.size(), &native));
  return plot;
}

RPlot sankey(const std::vector<std::vector<std::string>>& stage_nodes, const std::vector<SankeyFlow>& flows,
             const std::vector<RGBA>& palette) {
  const FlowStages stages(stage_nodes);
  std::vector<datamunge_plot_SankeyFlow> native;
  native.reserve(flows.size());
  for (const auto& f : flows) native.push_back({f.stage, f.from, f.to, f.value, f.group});
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_sankey(builder.c(), stages.rows.data(), stages.rows.size(),
      native.data(), native.size(), detail::c(palette), palette.size()));
  return plot;
}

RPlot alluvial(const std::vector<std::vector<std::string>>& assignments, const std::vector<std::string>& stage_titles) {
  const FlowStages stages(assignments);
  const detail::TextArray titles(stage_titles);
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_alluvial(builder.c(), stages.rows.data(), stages.rows.size(), titles.data(), titles.size()));
  return plot;
}

namespace {

/// @brief Unpacks vector<bool> rows into native byte views.
class MembershipRows {
 public:
  /// @brief Stores every row separately to preserve input widths for C validation.
  explicit MembershipRows(const std::vector<std::vector<bool>>& membership) {
    storage_.reserve(membership.size());
    rows.reserve(membership.size());
    for (const auto& flags : membership) {
      const auto& row = storage_.emplace_back(flags.begin(), flags.end());
      rows.push_back(datamunge_cvec_u8_of(row.data(), row.size()));
    }
  }

  std::vector<datamunge_cvec_u8> rows; ///< Native views over the bytes.

 private:
  std::vector<std::vector<uint8_t>> storage_; ///< Unpacked Boolean flags.
};

/// @brief Releases owned native intersections even when constructing a C++ result throws.
struct OwnedIntersections {
  datamunge_plot_UpsetIntersections result{}; ///< Native counts and flags.

  /// @brief Releases the native result.
  ~OwnedIntersections() { datamunge_plot_upset_intersections_free(&result); }
};

} // namespace

std::vector<UpsetIntersection> upset_intersections(const std::vector<std::vector<bool>>& membership) {
  const MembershipRows rows(membership);
  OwnedIntersections native;
  base::check(datamunge_plot_upset_intersections(rows.rows.data(), rows.rows.size(), &native.result));
  std::vector<UpsetIntersection> out;
  out.reserve(native.result.count);
  for (std::size_t i = 0; i < native.result.count; ++i) {
    const auto* flags = native.result.members + i * native.result.width;
    out.push_back({std::vector<bool>(flags, flags + native.result.width), native.result.counts[i]});
  }
  return out;
}

RPlot upset_plot(const std::vector<std::vector<bool>>& membership, const std::vector<std::string>& set_names,
                 std::size_t max_intersections) {
  const MembershipRows rows(membership);
  const detail::TextArray names(set_names);
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_upset_plot(builder.c(), rows.rows.data(), rows.rows.size(), names.data(), names.size(),
      max_intersections));
  return plot;
}

std::vector<std::size_t> correlation_order(const std::vector<std::vector<double>>& r, bool cluster) {
  const auto rows = cluster && r.size() >= 3 ? detail::rows(r) : std::vector<datamunge_cvec_f64>{};
  std::vector<std::size_t> order(r.size());
  base::check(datamunge_plot_correlation_order(rows.data(), r.size(), cluster, order.data()));
  return order;
}

RPlot correlation_plot(const std::vector<std::vector<double>>& r, const std::vector<std::string>& labels,
                       const CorrelationPlotOptions& options) {
  const auto rows = detail::rows(r);
  const auto probabilities = detail::rows(options.p_values);
  const detail::TextArray names(labels);
  const datamunge_plot_CorrelationPlotOptions native{static_cast<datamunge_plot_CorrelationGlyph>(options.glyph),
      options.cluster, probabilities.data(), probabilities.size(), options.alpha, options.lower_only, options.color_bar};
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_correlation_plot(builder.c(), rows.data(), rows.size(), names.data(), names.size(), &native));
  return plot;
}

} // namespace datamunge::graphics
