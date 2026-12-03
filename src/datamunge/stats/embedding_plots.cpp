/// @file embedding_plots.cpp
/// @brief Annotated embedding scatter plots: wrappers over embedding_plots.h (layouts are
///        assembled here from the C panels).

#include <datamunge/stats/embedding_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/embedding_plots.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

namespace {

datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) noexcept {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Builds into a fresh plot through @p draw.
template <class F>
RPlot build_plot(F&& draw) {
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(draw(b.c()));
  return p;
}

/// @brief @p count fresh plots with one builder each, for C functions that fill several panels.
class Panels {
 public:
  explicit Panels(std::size_t count) {
    plots_.reserve(count);
    for (std::size_t i = 0; i < count; ++i) plots_.push_back(RPlot::create());
    builders_.reserve(count);
    for (auto& p : plots_) builders_.push_back(std::make_unique<graphics::detail::Builder>(p));
    ptrs_.reserve(count);
    for (auto& b : builders_) ptrs_.push_back(b->c());
  }
  datamunge_plot_PlotBuilder* const* c() const noexcept { return ptrs_.data(); }
  std::vector<RPlot>& plots() noexcept { return plots_; }

 private:
  std::vector<RPlot> plots_;
  std::vector<std::unique_ptr<graphics::detail::Builder>> builders_;
  std::vector<datamunge_plot_PlotBuilder*> ptrs_;
};

std::vector<datamunge_stats_NamedEmbedding> named(const std::vector<NamedEmbedding>& e) {
  std::vector<datamunge_stats_NamedEmbedding> out;
  out.reserve(e.size());
  for (const auto& x : e) out.push_back({base::text(x.name), cview(x.embedding)});
  return out;
}

RLayout layout_of(std::vector<RPlot>& plots, std::size_t rows, std::size_t cols) {
  auto layout = RLayout::create(rows, cols);
  for (const auto& p : plots) layout.add(p);
  return layout;
}

/// @brief Copies the scores of the C++ projector into a datamunge_alloc buffer.
datamunge_status call_projector(void* user, datamunge_cmat_f64 points, double** scores, std::size_t* rows,
                                std::size_t* cols) {
  return base::guard([&] {
    const auto& f = *static_cast<const BatchProjector*>(user);
    linalg::DenseMatrix<double> grid(points.rows, points.cols);
    for (std::size_t i = 0; i < points.rows; ++i)
      for (std::size_t j = 0; j < points.cols; ++j) grid(i, j) = datamunge_cmat_f64_get(points, i, j);
    const auto s = f(grid);
    const std::size_t n = s.rows() * s.cols();
    auto* out = static_cast<double*>(datamunge_alloc(n ? n * sizeof(double) : 1));
    if (!out) throw std::bad_alloc();
    if (n) std::memcpy(out, s.data().data(), n * sizeof(double));
    *scores = out, *rows = s.rows(), *cols = s.cols();
  });
}

} // namespace

graphics::RPlot plot_embedding_annotated(const linalg::DenseMatrix<double>& E, const EmbeddingPlotOptions& o) {
  const graphics::detail::TextArray groups(o.groups), labels(o.point_labels);
  auto c = datamunge_stats_EmbeddingPlotOptions_default();
  c.groups = groups.data(), c.n_groups = groups.size();
  c.values = o.values.data(), c.n_values = o.values.size();
  c.value_label = base::text(o.value_label);
  c.point_labels = labels.data(), c.n_point_labels = labels.size();
  c.label_points = o.label_points.data(), c.n_label_points = o.label_points.size();
  c.hulls = o.hulls, c.density_contours = o.density_contours;
  c.column_x = o.column_x, c.column_y = o.column_y;
  c.title = base::text(o.title), c.x_label = base::text(o.x_label), c.y_label = base::text(o.y_label);
  c.window = o.window.data(), c.n_window = o.window.size();
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_embedding_annotated(b, cview(E), &c); });
}

graphics::RLayout plot_neighbourhood_quality(const linalg::DenseMatrix<double>& data, const std::vector<NamedEmbedding>& embs, std::size_t max_k,
                                             std::size_t report_k) {
  const auto e = named(embs);
  Panels panels(2);
  base::check(datamunge_stats_plot_neighbourhood_quality(panels.c()[0], panels.c()[1], cview(data), e.data(), e.size(), max_k, report_k));
  return layout_of(panels.plots(), 1, 2);
}

graphics::RPlot plot_co_ranking(const linalg::DenseMatrix<double>& Q, std::size_t R, const std::string& title) {
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_co_ranking(b, cview(Q), R, base::text(title)); });
}

ShepardDiagram shepard_diagram(const linalg::DenseMatrix<double>& X, const linalg::DenseMatrix<double>& Y) {
  datamunge_stats_ShepardDiagram c{};
  base::check(datamunge_stats_shepard_diagram(cview(X), cview(Y), &c));
  struct Release {
    datamunge_stats_ShepardDiagram* p;
    ~Release() { datamunge_stats_ShepardDiagram_free(p); }
  } release{&c};
  ShepardDiagram out;
  out.data_distance.assign(c.data_distance, c.data_distance + c.count);
  out.embedded_distance.assign(c.embedded_distance, c.embedded_distance + c.count);
  out.disparity.assign(c.disparity, c.disparity + c.count);
  out.stress1 = c.stress1;
  out.spearman = c.spearman;
  return out;
}

graphics::RPlot plot_shepard_diagram(const linalg::DenseMatrix<double>& X, const linalg::DenseMatrix<double>& Y, const std::string& title) {
  return build_plot(
      [&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_shepard_diagram(b, cview(X), cview(Y), base::text(title)); });
}

graphics::RLayout plot_shepard_comparison(const linalg::DenseMatrix<double>& X, const std::vector<NamedEmbedding>& embs) {
  const auto e = named(embs);
  Panels panels(e.size());
  base::check(datamunge_stats_plot_shepard_comparison(panels.c(), cview(X), e.data(), e.size()));
  return layout_of(panels.plots(), 1, embs.size());
}

linalg::DenseMatrix<double> euclidean_distances(const linalg::DenseMatrix<double>& P) {
  linalg::DenseMatrix<double> D(P.rows(), P.rows());
  base::check(datamunge_stats_euclidean_distances(cview(P), D.data().data()));
  return D;
}

DimensionFit dimension_fit(const linalg::DenseMatrix<double>& R, const std::vector<linalg::DenseMatrix<double>>& embs) {
  std::vector<datamunge_cmat_f64> e;
  e.reserve(embs.size());
  for (const auto& m : embs) e.push_back(cview(m));
  DimensionFit out;
  out.dimension.resize(embs.size());
  out.residual_variance.resize(embs.size());
  out.stress1.resize(embs.size());
  base::check(datamunge_stats_dimension_fit(cview(R), e.data(), e.size(), out.dimension.data(), out.residual_variance.data(),
                                            out.stress1.data()));
  return out;
}

graphics::RLayout plot_dimension_selection(const std::vector<NamedDimensionFit>& fits, double threshold) {
  std::vector<datamunge_stats_NamedDimensionFit> c;
  c.reserve(fits.size());
  for (const auto& f : fits)
    c.push_back({base::text(f.name), f.fit.dimension.data(), f.fit.dimension.size(), f.fit.residual_variance.data(),
                 f.fit.residual_variance.size(), f.fit.stress1.data(), f.fit.stress1.size()});
  Panels panels(2);
  base::check(datamunge_stats_plot_dimension_selection(panels.c()[0], panels.c()[1], c.data(), c.size(), threshold));
  return layout_of(panels.plots(), 1, 2);
}

NeighbourGraph neighbour_graph(const linalg::DenseMatrix<double>& P, std::size_t k) {
  datamunge_stats_NeighbourGraph c{};
  base::check(datamunge_stats_neighbour_graph(cview(P), k, &c));
  struct Release {
    datamunge_stats_NeighbourGraph* p;
    ~Release() { datamunge_stats_NeighbourGraph_free(p); }
  } release{&c};
  NeighbourGraph out;
  out.k = c.k;
  out.components = c.components;
  out.edges.reserve(c.edge_count);
  for (std::size_t q = 0; q < c.edge_count; ++q) out.edges.emplace_back(c.edges[2 * q], c.edges[2 * q + 1]);
  return out;
}

graphics::RPlot plot_neighbour_graph(const linalg::DenseMatrix<double>& V, const NeighbourGraph& g, const NeighbourGraphPlotOptions& o) {
  std::vector<std::size_t> edges;
  edges.reserve(2 * g.edges.size());
  for (const auto& [a, b] : g.edges) edges.push_back(a), edges.push_back(b);
  const datamunge_stats_NeighbourGraph cg{g.k, edges.data(), g.edges.size(), g.components};
  auto c = datamunge_stats_NeighbourGraphPlotOptions_default();
  c.values = o.values.data(), c.n_values = o.values.size();
  c.long_edge_factor = o.long_edge_factor;
  c.title = base::text(o.title), c.x_label = base::text(o.x_label), c.y_label = base::text(o.y_label);
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_neighbour_graph(b, cview(V), &cg, &c); });
}

Procrustes2D procrustes_2d(const linalg::DenseMatrix<double>& E, const linalg::DenseMatrix<double>& R) {
  if (R.rows() != E.rows() || E.rows() < 2 || E.cols() < 2 || R.cols() < 2)
    base::check(datamunge_stats_procrustes_2d(cview(E), cview(R), nullptr, nullptr));
  Procrustes2D out;
  out.aligned = linalg::DenseMatrix<double>(E.rows(), 2);
  datamunge_stats_Procrustes2D c{};
  base::check(datamunge_stats_procrustes_2d(cview(E), cview(R), out.aligned.data().data(), &c));
  out.rotation_degrees = c.rotation_degrees;
  out.reflected = c.reflected;
  out.scale = c.scale;
  out.residual = c.residual;
  out.size_ratio = c.size_ratio;
  return out;
}

graphics::RLayout plot_embedding_grid(const std::vector<NamedEmbedding>& embs, const EmbeddingGridOptions& o) {
  const auto e = named(embs);
  const graphics::detail::TextArray groups(o.groups);
  auto c = datamunge_stats_EmbeddingGridOptions_default();
  c.groups = groups.data(), c.n_groups = groups.size();
  c.values = o.values.data(), c.n_values = o.values.size();
  c.value_label = base::text(o.value_label);
  c.align = o.align;
  c.data = cview(o.data);
  c.k = o.k;
  Panels panels(e.size());
  base::check(datamunge_stats_plot_embedding_grid(panels.c(), e.data(), e.size(), &c));
  const std::size_t cols = std::max<std::size_t>(1, std::min(o.columns, embs.size()));
  return layout_of(panels.plots(), (embs.size() + cols - 1) / cols, cols);
}

graphics::RLayout plot_optimization_trace(const OptimizationTrace& t, const std::vector<std::string>& groups, std::size_t columns) {
  std::vector<datamunge_cmat_f64> snaps;
  snaps.reserve(t.snapshots.size());
  for (const auto& s : t.snapshots) snaps.push_back(cview(s));
  const datamunge_stats_OptimizationTraceView v{base::text(t.loss_name), t.iteration.data(), t.iteration.size(), t.loss.data(),
                                                t.loss.size(), t.snapshot_iteration.data(), t.snapshot_iteration.size(),
                                                snaps.data(), snaps.size(), t.phase_change, base::text(t.phase_label)};
  const graphics::detail::TextArray g(groups);
  Panels panels(1 + t.snapshots.size());
  base::check(datamunge_stats_plot_optimization_trace(panels.c(), &v, g.data(), g.size()));
  const std::size_t cols = std::max<std::size_t>(1, columns), total = 1 + t.snapshots.size();
  return layout_of(panels.plots(), (total + cols - 1) / cols, std::min(cols, total));
}

graphics::RPlot plot_eigen_spectrum(const std::vector<double>& ev, std::size_t shown, std::size_t explained, const std::string& title) {
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_eigen_spectrum(b, ev.data(), ev.size(), shown, explained, base::text(title));
  });
}

graphics::RLayout plot_projection_contours(const BatchProjector& project, const std::vector<double>& x, const std::vector<double>& y,
                                           const std::vector<std::size_t>& comps, const std::vector<std::string>& groups, std::size_t res) {
  const graphics::detail::TextArray g(groups);
  Panels panels(comps.size());
  base::check(datamunge_stats_plot_projection_contours(panels.c(), &call_projector, const_cast<BatchProjector*>(&project), x.data(),
                                                       x.size(), y.data(), y.size(), comps.data(), comps.size(), g.data(), g.size(),
                                                       res));
  return layout_of(panels.plots(), 1, comps.size());
}

graphics::RPlot plot_diffusion_decay(const std::vector<double>& ev, const std::vector<double>& times, double delta) {
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_diffusion_decay(b, ev.data(), ev.size(), times.data(), times.size(), delta);
  });
}

graphics::RLayout plot_diffusion_coordinates(const linalg::DenseMatrix<double>& psi, const std::vector<double>& ev, const std::vector<double>& times,
                                             const std::vector<std::string>& groups, const std::vector<double>& values, const std::string& value_label) {
  const graphics::detail::TextArray g(groups);
  Panels panels(times.size());
  base::check(datamunge_stats_plot_diffusion_coordinates(panels.c(), cview(psi), ev.data(), ev.size(), times.data(), times.size(),
                                                         g.data(), g.size(), values.data(), values.size(), base::text(value_label)));
  return layout_of(panels.plots(), 1, times.size());
}

} // namespace datamunge::stats
