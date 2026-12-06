/// @file clustering_diagnostics.cpp
/// @brief C++ DataFrame and agglomerative-fit adapters for native clustering diagnostics.
#include <datamunge/stats/clustering_diagnostics.hpp>

#include <datamunge/stats/clustering_diagnostics.h>

#include "../plot/detail/builder.hpp"

#include <memory>
#include <stdexcept>

namespace datamunge::stats {

ClusterAgreement cluster_agreement(const std::vector<int>& labels, const std::vector<std::string>& truth) {
  const graphics::detail::TextArray names(truth);
  datamunge_stats_ClusterAgreement out{};
  base::check(datamunge_stats_cluster_agreement(labels.data(), labels.size(), names.data(), names.size(), &out));
  return {out.observations, out.clusters, out.noise, out.coverage, out.purity, out.adjusted_rand};
}

dstruct::DataFrame cluster_composition(const std::vector<int>& labels, const std::vector<std::string>& truth) {
  const graphics::detail::TextArray names(truth);
  datamunge_stats_ClusterCompositionRow* raw = nullptr;
  std::size_t count = 0;
  base::check(datamunge_stats_cluster_composition(labels.data(), labels.size(), names.data(), names.size(), &raw, &count));
  const std::unique_ptr<datamunge_stats_ClusterCompositionRow, decltype(&datamunge_free)> rows{raw, datamunge_free};

  std::vector<double> ids(count), sizes(count), majorities(count), purities(count);
  std::vector<std::string> classes;
  classes.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& row = raw[i];
    ids[i] = row.cluster;
    sizes[i] = static_cast<double>(row.size);
    majorities[i] = static_cast<double>(row.majority_count);
    purities[i] = row.purity;
    classes.push_back(graphics::detail::str(row.majority_class));
  }
  dstruct::DataFrame frame;
  frame.add_column("cluster", std::move(ids));
  frame.add_column("size", std::move(sizes));
  frame.add_column("majority_class", std::move(classes));
  frame.add_column("majority_count", std::move(majorities));
  frame.add_column("purity", std::move(purities));
  return frame;
}

graphics::RPlot plot_clusters(const dstruct::DataFrame& data, const std::string& x_feature,
    const std::string& y_feature, const std::vector<int>& labels, std::string title) {
  if (labels.empty() || labels.size() != data.nrows())
    throw std::invalid_argument("plot_clusters: nonempty aligned rows/labels required");
  for (const auto* name : {&x_feature, &y_feature})
    if (!data.has_column(*name) || data.column_type(*name) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("plot_clusters: numeric coordinates required");

  const auto& x = data.numeric_column(x_feature);
  const auto& y = data.numeric_column(y_feature);
  const datamunge_stats_ClusterProjection projection{base::cview(x.values()), base::cview(y.values()),
      base::cview(x.validity()), base::cview(y.validity()), labels.data(), labels.size()};
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_cluster_projection(builder.c(), &projection, base::text(title),
      base::text(x_feature), base::text(y_feature)));
  return plot;
}

graphics::RPlot plot_dendrogram(const AgglomerativeClustering& model, std::string title) {
  std::vector<datamunge_stats_AgglomerativeClustering_Merge> history;
  history.reserve(model.merge_history().size());
  for (const auto& m : model.merge_history()) history.push_back({m.cluster_a, m.cluster_b, m.distance, m.size});
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_dendrogram(builder.c(), model.observations(), history.data(), history.size(), base::text(title)));
  return plot;
}

} // namespace datamunge::stats
