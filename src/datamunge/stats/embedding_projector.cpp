/// @file embedding_projector.cpp
/// @brief C++ wrapper over the C embedding projector (datamunge/stats/embedding_projector.h).

#include <datamunge/stats/embedding_projector.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/embedding_projector.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

static_assert(static_cast<int>(EmbeddingMetric::Cosine) == DATAMUNGE_STATS_EMBEDDING_COSINE);
static_assert(static_cast<int>(EmbeddingMetric::Euclidean) == DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN);

namespace {
/// @brief C metric of a C++ metric.
datamunge_stats_EmbeddingMetric c(EmbeddingMetric m) { return static_cast<datamunge_stats_EmbeddingMetric>(m); }
} // namespace

std::vector<std::size_t> embedding_neighbours(const std::vector<std::vector<double>>& X, std::size_t i, std::size_t k, EmbeddingMetric m) {
  const auto rows = graphics::detail::rows(X);
  std::vector<std::size_t> out(k < X.size() ? k : 0);
  base::check(datamunge_stats_embedding_neighbours(rows.data(), rows.size(), i, k, c(m), out.data()));
  return out;
}

double neighbour_agreement(const std::vector<std::vector<double>>& X, const std::vector<std::string>& g, std::size_t k, EmbeddingMetric m) {
  const auto rows = graphics::detail::rows(X);
  const graphics::detail::TextArray groups(g);
  double out = 0;
  base::check(datamunge_stats_neighbour_agreement(rows.data(), rows.size(), groups.data(), groups.size(), k, c(m), &out));
  return out;
}

EmbeddingProjection pca_projection(const std::vector<std::vector<double>>& X) {
  const auto rows = graphics::detail::rows(X);
  EmbeddingProjection out;
  out.x.resize(X.size());
  out.y.resize(X.size());
  base::check(datamunge_stats_pca_projection(rows.data(), rows.size(), out.x.data(), out.y.data(), &out.explained));
  return out;
}

graphics::RPlot plot_embedding_projector(const std::vector<std::vector<double>>& X, const EmbeddingProjectorOptions& o) {
  const auto rows = graphics::detail::rows(X);
  const graphics::detail::TextArray groups(o.groups), names(o.names);
  datamunge_stats_EmbeddingProjectorOptions co{};
  co.groups = groups.data();
  co.ngroups = groups.size();
  co.names = names.data();
  co.nnames = names.size();
  co.queries = o.queries.data();
  co.nqueries = o.queries.size();
  co.k = o.k;
  co.metric = c(o.metric);
  co.x = o.x.data();
  co.nx = o.x.size();
  co.y = o.y.data();
  co.ny = o.y.size();
  co.method = datamunge_text{o.method.data(), o.method.size()};
  co.title = datamunge_text{o.title.data(), o.title.size()};
  graphics::RPlot p;
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_embedding_projector(b.c(), rows.data(), rows.size(), &co));
  return p;
}

} // namespace datamunge::stats
