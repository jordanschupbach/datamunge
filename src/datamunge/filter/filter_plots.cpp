/// @file filter_plots.cpp
/// @brief Estimator figures (wrapper over filter_plots.h).

#include <datamunge/filter/filter_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/filter/filter_plots.h>

#include "../plot/detail/builder.hpp"

#include <memory>

namespace datamunge::filter {

namespace g = graphics;
using Matrix = std::vector<std::vector<double>>;

namespace {

/// @brief Row views of a nested matrix (valid while the matrix lives).
struct RowViews {
  std::vector<datamunge_cvec_f64> rows;
  explicit RowViews(const Matrix& m) {
    rows.reserve(m.size());
    for (const auto& r : m) rows.push_back(base::cview(r));
  }
  datamunge_filter_Rows c() const noexcept { return {rows.data(), rows.size()}; }
};

/// @brief Views of a run of Kalman states (valid while the states live).
struct StateViews {
  std::vector<RowViews> P;
  std::vector<datamunge_filter_KalmanStateView> states;
  explicit StateViews(const std::vector<KalmanState>& s) {
    P.reserve(s.size());
    states.reserve(s.size());
    for (const auto& x : s) {
      P.emplace_back(x.P);
      states.push_back({base::cview(x.x), P.back().c()});
    }
  }
};

/// @brief Views of the innovations' covariances.
struct CovarianceViews {
  std::vector<RowViews> S;
  std::vector<datamunge_filter_Rows> c;
  explicit CovarianceViews(const std::vector<Matrix>& in) {
    S.reserve(in.size());
    c.reserve(in.size());
    for (const auto& m : in) {
      S.emplace_back(m);
      c.push_back(S.back().c());
    }
  }
};

/// @brief Several plots and their builders.
struct Panels {
  datamunge_filter_FigureLayout geometry{};
  std::vector<g::RPlot> plots;
  std::vector<std::unique_ptr<g::detail::Builder>> builders;
  Panels(datamunge_filter_FigureKind kind, const std::string& title) {
    base::check(datamunge_filter_figure_layout(kind, !title.empty(), &geometry));
    plots.reserve(geometry.panels);
    for (std::size_t i = 0; i < geometry.panels; ++i) plots.push_back(g::RPlot::create());
    for (auto& p : plots) builders.push_back(std::make_unique<g::detail::Builder>(p));
  }
  datamunge_plot_PlotBuilder* operator[](std::size_t i) { return builders[i]->c(); }
  /// @brief Ends the builders and lays the plots out in one row.
  g::RLayout layout(const std::string& title) {
    builders.clear();
    auto l = g::RLayout::create(1, plots.size());
    l.title(title).size(geometry.width, geometry.height);
    for (auto& p : plots) l.add(p.size(geometry.panel_width, geometry.panel_height));
    return l;
  }
};

datamunge_filter_KalmanStateView state_view(const KalmanState& s, const RowViews& P) { return {base::cview(s.x), P.c()}; }

}  // namespace

FilterTrack filter_track(const std::string& name, const std::vector<KalmanState>& states, std::size_t coordinate) {
  const StateViews v(states);
  FilterTrack t{name, std::vector<double>(states.size()), std::vector<double>(states.size())};
  base::check(datamunge_filter_filter_track(v.states.data(), v.states.size(), coordinate, t.mean.data(), t.sd.data()));
  return t;
}

g::RPlot plot_filter_track(const std::vector<FilterTrack>& tracks, const FilterTrackOptions& o) {
  std::vector<datamunge_filter_FilterTrack> c;
  c.reserve(tracks.size());
  for (const auto& t : tracks) c.push_back({base::text(t.name), t.mean.data(), t.mean.size(), t.sd.data(), t.sd.size()});
  datamunge_filter_FilterTrackOptions co{o.time.data(), o.time.size(), o.truth.data(), o.truth.size(), o.measurements.data(),
                                         o.measurements.size(), o.band_z, {o.y_range[0], o.y_range[1]}, base::text(o.y_label),
                                         base::text(o.title)};
  auto p = g::RPlot::create();
  {
    g::detail::Builder b(p);
    base::check(datamunge_filter_plot_filter_track(b.c(), c.data(), c.size(), &co));
  }
  return p;
}

Innovations kalman_innovations(const std::vector<KalmanState>& predicted, const Matrix& measurements, const Matrix& H, const Matrix& R) {
  const StateViews v(predicted);
  const RowViews z(measurements), h(H), r(R);
  double* nu = nullptr;
  double* S = nullptr;
  std::size_t m = 0;
  base::check(datamunge_filter_kalman_innovations(v.states.data(), v.states.size(), z.c(), h.c(), r.c(), &nu, &S, &m));
  const base::CBuffer<double> nu_owner(nu), S_owner(S);
  Innovations out;
  out.nu.reserve(predicted.size());
  out.S.reserve(predicted.size());
  for (std::size_t k = 0; k < predicted.size(); ++k) {
    out.nu.emplace_back(nu + k * m, nu + (k + 1) * m);
    Matrix s(m);
    for (std::size_t i = 0; i < m; ++i) s[i].assign(S + (k * m + i) * m, S + (k * m + i + 1) * m);
    out.S.push_back(std::move(s));
  }
  return out;
}

std::vector<double> normalized_innovation_squared(const Innovations& in) {
  const RowViews nu(in.nu);
  const CovarianceViews S(in.S);
  std::vector<double> out(in.nu.size());
  base::check(datamunge_filter_normalized_innovation_squared(nu.c(), S.c.data(), S.c.size(), out.data()));
  return out;
}

g::RLayout plot_innovations(const Innovations& in, std::size_t max_lag, const std::string& title) {
  const RowViews nu(in.nu);
  const CovarianceViews S(in.S);
  Panels p(DATAMUNGE_FILTER_FIGURE_INNOVATIONS, title);
  base::check(datamunge_filter_plot_innovations(p[0], p[1], p[2], nu.c(), S.c.data(), S.c.size(), max_lag));
  return p.layout(title);
}

CovarianceEllipse state_ellipse(const std::string& name, const KalmanState& s, std::size_t i, std::size_t j) {
  const RowViews P(s.P);
  const auto v = state_view(s, P);
  CovarianceEllipse e{name, {}, {}};
  double cov[4];
  base::check(datamunge_filter_state_ellipse(&v, i, j, e.mean.data(), cov));
  e.cov = {{{cov[0], cov[1]}, {cov[2], cov[3]}}};
  return e;
}

g::RPlot plot_covariance_ellipses(const std::vector<CovarianceEllipse>& es, const CovarianceEllipseOptions& o) {
  std::vector<datamunge_filter_CovarianceEllipse> c;
  c.reserve(es.size());
  for (const auto& e : es)
    c.push_back({base::text(e.name), {e.mean[0], e.mean[1]}, {{e.cov[0][0], e.cov[0][1]}, {e.cov[1][0], e.cov[1][1]}}});
  datamunge_filter_CovarianceEllipseOptions co{o.level,
                                               o.band_center,
                                               o.band_sd,
                                               base::text(o.band_name),
                                               o.connect_means,
                                               base::text(o.x_label),
                                               base::text(o.y_label),
                                               base::text(o.title)};
  auto p = g::RPlot::create();
  {
    g::detail::Builder b(p);
    base::check(datamunge_filter_plot_covariance_ellipses(b.c(), c.data(), c.size(), &co));
  }
  return p;
}

Matrix kalman_gain(const Matrix& P, const Matrix& H, const Matrix& R) {
  const RowViews p(P), h(H), r(R);
  double* K = nullptr;
  std::size_t rows = 0, cols = 0;
  base::check(datamunge_filter_kalman_gain(p.c(), h.c(), r.c(), &K, &rows, &cols));
  const base::CBuffer<double> owner(K);
  Matrix out(rows);
  for (std::size_t i = 0; i < rows; ++i) out[i].assign(K + i * cols, K + (i + 1) * cols);
  return out;
}

g::RLayout plot_gain_traces(const std::vector<Matrix>& gains, const std::vector<KalmanState>& filtered, const std::vector<KalmanState>& predicted,
                            const std::vector<std::string>& names, const std::string& title) {
  const CovarianceViews K(gains);
  const StateViews f(filtered), pr(predicted);
  std::vector<datamunge_text> cn;
  cn.reserve(names.size());
  for (const auto& s : names) cn.push_back(base::text(s));
  Panels p(DATAMUNGE_FILTER_FIGURE_GAINS, title);
  base::check(datamunge_filter_plot_gain_traces(p[0], p[1], K.c.data(), K.c.size(), f.states.data(), f.states.size(), pr.states.data(),
                                                pr.states.size(), cn.data(), cn.size()));
  return p.layout(title);
}

ParticleStep particle_step(const ParticleFilter& pf, std::size_t coordinate) {
  const auto& ps = pf.weighted_particles();
  std::vector<datamunge_cvec_f64> v;
  v.reserve(ps.size());
  for (const auto& x : ps) v.push_back(base::cview(x));
  ParticleStep s;
  s.values.resize(ps.size());
  base::check(datamunge_filter_particle_step(v.data(), v.size(), coordinate, s.values.data()));
  s.weights = pf.weighted_weights();
  return s;
}

g::RLayout plot_particle_filter(const std::vector<ParticleStep>& steps, const ParticlePlotOptions& o) {
  std::vector<datamunge_filter_ParticleStep> c;
  c.reserve(steps.size());
  for (const auto& s : steps) c.push_back({s.values.data(), s.values.size(), s.weights.data(), s.weights.size()});
  datamunge_filter_ParticlePlotOptions co{o.truth.data(),
                                          o.truth.size(),
                                          o.max_drawn,
                                          {o.y_range[0], o.y_range[1]},
                                          o.histogram_steps.data(),
                                          o.histogram_steps.size(),
                                          base::text(o.y_label)};
  Panels p(DATAMUNGE_FILTER_FIGURE_PARTICLES, o.title);
  base::check(datamunge_filter_plot_particle_filter(p[0], p[1], p[2], c.data(), c.size(), &co));
  return p.layout(o.title);
}

g::RLayout plot_filter_comparison(const std::vector<FilterRun>& runs, const std::vector<double>& truth, std::size_t c, const std::string& title) {
  std::vector<std::unique_ptr<StateViews>> views;
  std::vector<datamunge_filter_FilterRun> cr;
  views.reserve(runs.size());
  cr.reserve(runs.size());
  for (const auto& r : runs) {
    views.push_back(std::make_unique<StateViews>(r.states));
    cr.push_back({base::text(r.name), views.back()->states.data(), views.back()->states.size()});
  }
  Panels p(DATAMUNGE_FILTER_FIGURE_COMPARISON, title);
  base::check(datamunge_filter_plot_filter_comparison(p[0], p[1], cr.data(), cr.size(), truth.data(), truth.size(), c));
  return p.layout(title);
}

}  // namespace datamunge::filter
