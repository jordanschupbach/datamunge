/// @file linear_model_plots.cpp
/// @brief Figures for linear models, robust, quantile, nonlinear and isotonic fits, and designed experiments.

#include <datamunge/stats/linear_model_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/formula.hpp>
#include <datamunge/stats/lowess.hpp>
#include <datamunge/stats/marginal_means.hpp>
#include <datamunge/stats/minimum_covariance_determinant.hpp>
#include <datamunge/stats/time_series.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <variant>

namespace datamunge::stats {
namespace {

using namespace plot_detail;

/// @brief Averages a linear model over a reference grid, one pointwise interval per setting.
std::vector<MarginalEstimate> grid_means(const LM& fit, const dstruct::DataFrame& data, const DesignInfo& info,
                                         const std::vector<Setting>& settings, double level) {
  auto [grid, groups] = reference_grid(data, info, settings);
  MarginalMeansOptions opt;
  opt.groups = std::move(groups);
  opt.confidence_level = level;
  opt.simultaneous = false;
  return fit.estimated_marginal_means(grid, opt).means.estimates;
}

/// @brief Polynomial model expansion for design evaluation.
std::vector<double> expand(const std::vector<double>& x, DesignModel model) {
  std::vector<double> f{1.0};
  for (double v : x) f.push_back(v);
  if (model != DesignModel::first_order)
    for (std::size_t i = 0; i < x.size(); ++i)
      for (std::size_t j = i + 1; j < x.size(); ++j) f.push_back(x[i] * x[j]);
  if (model == DesignModel::second_order)
    for (double v : x) f.push_back(v * v);
  return f;
}

/// @brief Inverse information \f$(F^\top F)^{-1}\f$ of a design.
Rows design_information_inverse(const linalg::DenseMatrix<double>& runs, DesignModel model) {
  Rows f;
  for (std::size_t r = 0; r < runs.rows(); ++r) {
    std::vector<double> x(runs.cols());
    for (std::size_t c = 0; c < runs.cols(); ++c) x[c] = runs(r, c);
    f.push_back(expand(x, model));
  }
  if (f.empty() || f.size() < f[0].size())
    throw std::invalid_argument("scaled_prediction_variance: fewer runs than model terms");
  return inverse(crossprod(f), "scaled_prediction_variance");
}

/// @brief Radical-inverse (Halton) coordinate.
double halton(std::size_t index, std::size_t base) {
  double f = 1, r = 0;
  while (index > 0) f /= base, r += f * static_cast<double>(index % base), index /= base;
  return r;
}

} // namespace

// ---------------------------------------------------------------- coefficients

CoefficientSet coefficient_set(const LM& fit, std::string model, double level, bool intercept) {
  if (!(level > 0 && level < 1)) throw std::invalid_argument("coefficient_set: level must be in (0, 1)");
  CoefficientSet s{std::move(model), {}};
  const auto ci = fit.confidence_intervals(level);
  const auto& names = fit.coefficient_names();
  for (std::size_t j = 0; j < names.size(); ++j) {
    if (!intercept && names[j] == "(Intercept)") continue;
    s.terms.push_back({names[j], fit.coefficients()[j], ci[j].lower, ci[j].upper});
  }
  return s;
}

RPlot plot_coefficients(const std::vector<CoefficientSet>& models) {
  std::vector<std::string> terms;
  for (const auto& m : models)
    for (const auto& t : m.terms)
      if (std::ranges::find(terms, t.term) == terms.end()) terms.push_back(t.term);
  if (terms.empty()) throw std::invalid_argument("plot_coefficients: no coefficients");
  auto plot = RPlot::create();
  const double k = static_cast<double>(models.size());
  std::vector<std::string> labels;
  std::vector<RGBA> colors;
  for (std::size_t m = 0; m < models.size(); ++m) {
    const double offset = k > 1 ? 0.5 * ((static_cast<double>(m) / (k - 1)) - 0.5) : 0.0;
    const RGBA col = models.size() > 1 ? graphics::class_color(m) : kBlue;
    std::vector<double> x, y, x0, x1, yy;
    for (const auto& t : models[m].terms) {
      const auto row = static_cast<double>(terms.size() - 1 - (std::ranges::find(terms, t.term) - terms.begin()));
      x.push_back(t.estimate), y.push_back(row - offset), x0.push_back(t.lower), x1.push_back(t.upper);
    }
    plot.segments(x0, y, x1, y, col, 2.0);
    plot.points(x, y, col, 6.0);
    labels.push_back(models[m].model), colors.push_back(col);
  }
  plot.abline_v(0.0, kGrey, 1.0);
  std::vector<std::string> rev(terms.rbegin(), terms.rend());
  label_rows(plot, rev);
  if (models.size() > 1) plot.legend(labels, colors);
  plot.title("Coefficient estimates").x_label("Estimate with confidence interval").y_label("");
  fit_row_labels(plot, terms, false);
  return plot;
}

// ---------------------------------------------------------------- design-based diagnostics

ModelDesign model_design(const LM& fit, const dstruct::DataFrame& data) {
  if (!fit.weights().empty()) throw std::invalid_argument("model_design: weighted fits are not supported");
  const auto& info = fit.design();
  const auto d = info.build_matrix(data, true);
  if (d.X.cols() != fit.coefficients().size() || d.X.rows() != fit.residuals().size())
    throw std::invalid_argument("model_design: data do not reproduce the fitted design");
  ModelDesign out;
  out.names = info.coefficient_names;
  out.response = d.y;
  for (std::size_t i = 0; i < d.X.rows(); ++i) {
    std::vector<double> r(d.X.cols());
    for (std::size_t j = 0; j < d.X.cols(); ++j) r[j] = d.X(i, j);
    out.rows.push_back(std::move(r));
  }
  return out;
}

std::vector<AddedVariable> added_variables(const LM& fit, const dstruct::DataFrame& data) {
  const auto d = model_design(fit, data);
  std::vector<AddedVariable> out;
  for (std::size_t j = 0; j < d.names.size(); ++j) {
    if (d.names[j] == "(Intercept)") continue;
    Rows others(d.rows.size());
    std::vector<double> xj(d.rows.size());
    for (std::size_t i = 0; i < d.rows.size(); ++i) {
      xj[i] = d.rows[i][j];
      for (std::size_t k = 0; k < d.names.size(); ++k)
        if (k != j) others[i].push_back(d.rows[i][k]);
    }
    AddedVariable a{d.names[j], {}, {}, 0.0};
    if (others[0].empty()) {
      a.x_residual = xj, a.y_residual = d.response;
    } else {
      a.x_residual = least_squares(others, xj).second;
      a.y_residual = least_squares(others, d.response).second;
    }
    double sxy = 0, sxx = 0;
    for (std::size_t i = 0; i < xj.size(); ++i) sxy += a.x_residual[i] * a.y_residual[i], sxx += a.x_residual[i] * a.x_residual[i];
    a.slope = sxx > 0 ? sxy / sxx : 0.0;
    out.push_back(std::move(a));
  }
  if (out.empty()) throw std::invalid_argument("added_variables: the model has no non-intercept coefficient");
  return out;
}

RLayout plot_added_variables(const LM& fit, const dstruct::DataFrame& data) {
  const auto av = added_variables(fit, data);
  const std::size_t cols = grid_cols(av.size()), rows = (av.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  const auto& response = fit.design().response_name;
  for (const auto& a : av) {
    auto p = RPlot::create();
    p.points(a.x_residual, a.y_residual, kPoint, 4.0).abline(0.0, a.slope, kRed, 2.0);
    p.title(a.term).subtitle(std::format("slope {}", graphics::format_value(a.slope, 4)));
    p.x_label(a.term + " | others").y_label(response + " | others");
    layout.add(p);
  }
  layout.title("Added-variable plots").size(420 * cols, 380 * rows).fit_panels();
  return layout;
}

std::vector<PartialResiduals> partial_residuals(const LM& fit, const dstruct::DataFrame& data) {
  const auto& info = fit.design();
  const auto d = model_design(fit, data);
  const std::size_t offset = info.has_intercept ? 1 : 0;
  std::vector<PartialResiduals> out;
  for (std::size_t c = 0; c < info.columns.size(); ++c) {
    if (info.columns[c].kind != ResolvedColumnKind::Numeric) continue;
    const std::size_t j = c + offset;
    PartialResiduals r{d.names[j], {}, {}, fit.coefficients()[j]};
    for (std::size_t i = 0; i < d.rows.size(); ++i)
      r.x.push_back(d.rows[i][j]), r.partial.push_back(fit.residuals()[i] + r.slope * d.rows[i][j]);
    out.push_back(std::move(r));
  }
  if (out.empty()) throw std::invalid_argument("partial_residuals: no plain numeric coefficient");
  return out;
}

RLayout plot_component_residuals(const LM& fit, const dstruct::DataFrame& data) {
  const auto pr = partial_residuals(fit, data);
  const std::size_t cols = grid_cols(pr.size()), rows = (pr.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (const auto& r : pr) {
    auto p = RPlot::create();
    p.points(r.x, r.partial, kPoint, 4.0).abline(0.0, r.slope, kBlue, 2.0);
    if (r.x.size() >= 4) {
      const auto s = lowess(r.x, r.partial);
      p.lines(s.x, s.y, "lowess", kRed, 2.0);
    }
    p.legend({"component", "lowess"}, {kBlue, kRed});
    p.title(r.term).x_label(r.term).y_label("Partial residual");
    layout.add(p);
  }
  layout.title("Component-plus-residual plots").size(420 * cols, 380 * rows).fit_panels();
  return layout;
}

InfluenceMeasures influence_measures(const LM& fit, const dstruct::DataFrame& data, std::vector<std::string> labels) {
  const auto d = model_design(fit, data);
  const std::size_t n = d.rows.size(), p = d.names.size();
  if (n <= p + 1) throw std::invalid_argument("influence_measures: too few residual degrees of freedom");
  if (!labels.empty() && labels.size() != n) throw std::invalid_argument("influence_measures: one label per fitted row");
  if (labels.empty())
    for (std::size_t i = 0; i < n; ++i) labels.push_back(std::to_string(i + 1));
  const auto a = inverse(crossprod(d.rows), "influence_measures");
  const auto& e = fit.residuals();
  double rss = 0;
  for (double v : e) rss += v * v;
  const double s2 = rss / static_cast<double>(n - p);
  InfluenceMeasures m;
  m.names = d.names, m.labels = std::move(labels);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& x = d.rows[i];
    const double h = quad(a, x), ei = e[i];
    const double s2i = ((n - p) * s2 - ei * ei / (1 - h)) / static_cast<double>(n - p - 1);
    const double t = ei / std::sqrt(s2i * (1 - h));
    m.leverage.push_back(h), m.studentized.push_back(t);
    m.cooks.push_back(ei * ei * h / (static_cast<double>(p) * s2 * (1 - h) * (1 - h)));
    m.dffits.push_back(t * std::sqrt(h / (1 - h)));
    std::vector<double> db(p);
    for (std::size_t j = 0; j < p; ++j) {
      double ax = 0;
      for (std::size_t k = 0; k < p; ++k) ax += a[j][k] * x[k];
      db[j] = ax * ei / (1 - h) / (std::sqrt(s2i) * std::sqrt(a[j][j]));
    }
    m.dfbetas.push_back(std::move(db));
  }
  return m;
}

RLayout plot_influence_index(const InfluenceMeasures& m) {
  const std::size_t n = m.leverage.size(), p = m.names.size();
  if (n == 0) throw std::invalid_argument("plot_influence_index: no cases");
  std::vector<double> idx(n);
  std::iota(idx.begin(), idx.end(), 1.0);
  const double nn = static_cast<double>(n), pp = static_cast<double>(p);
  const auto spikes = [&](const std::vector<double>& v, const std::string& title, double cut, bool two) {
    auto plot = RPlot::create();
    plot.segments(idx, std::vector<double>(n, 0.0), idx, v, kBlue, 1.5);
    plot.abline_h(cut, kRed, 1.2);
    if (two) plot.abline_h(-cut, kRed, 1.2);
    plot.abline_h(0.0, kGrey, 0.8);
    label_beyond(plot, idx, v, cut, m.labels, two);
    plot.title(title).x_label("Observation").y_label("");
    return plot;
  };
  auto layout = RLayout::create(2, 3);
  layout.add(spikes(m.cooks, "Cook's distance (4/n)", 4 / nn, false));
  layout.add(spikes(m.dffits, "DFFITS (±2√(p/n))", 2 * std::sqrt(pp / nn), true));
  layout.add(spikes(m.leverage, "Leverage (2p/n)", 2 * pp / nn, false));
  layout.add(spikes(m.studentized, "Studentized residuals (±2)", 2.0, true));
  auto dfb = RPlot::create();
  std::vector<std::string> labels;
  std::vector<RGBA> colors;
  const double cut = 2 / std::sqrt(nn);
  for (std::size_t j = 0; j < p; ++j) {
    std::vector<double> v, x;
    for (std::size_t i = 0; i < n; ++i) v.push_back(m.dfbetas[i][j]), x.push_back(idx[i] + 0.6 * ((j + 0.5) / pp - 0.5));
    dfb.segments(x, std::vector<double>(n, 0.0), x, v, graphics::class_color(j), 1.5);
    labels.push_back(m.names[j]), colors.push_back(graphics::class_color(j));
  }
  dfb.abline_h(cut, kRed, 1.2).abline_h(-cut, kRed, 1.2).abline_h(0.0, kGrey, 0.8);
  dfb.legend(labels, colors).title("DFBETAS (±2/√n)").x_label("Observation").y_label("");
  layout.add(dfb);
  auto bub = plot_influence_bubble(m);
  layout.add(bub);
  layout.title("Influence index plots").size(1350, 760).fit_panels();
  return layout;
}

RPlot plot_influence_bubble(const InfluenceMeasures& m) {
  const std::size_t n = m.leverage.size(), p = m.names.size();
  if (n == 0) throw std::invalid_argument("plot_influence_bubble: no cases");
  const double cmax = std::max(*std::ranges::max_element(m.cooks), 1e-12);
  auto plot = RPlot::create();
  for (std::size_t i = 0; i < n; ++i)
    plot.points({m.leverage[i]}, {m.studentized[i]}, RGBA{37, 99, 235, 0.45}, 3.0 + 22.0 * std::sqrt(m.cooks[i] / cmax));
  const double nn = static_cast<double>(n), pp = static_cast<double>(p);
  plot.abline_h(2.0, kRed, 1.0).abline_h(-2.0, kRed, 1.0).abline_h(0.0, kGrey, 0.8);
  plot.abline_v(2 * pp / nn, kGrey, 1.0).abline_v(3 * pp / nn, kRed, 1.0);
  const double dx = label_offset(m.leverage);
  std::set<std::size_t> marked;
  for (const auto* v : {&m.cooks, &m.leverage, &m.studentized}) {
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::ranges::sort(idx, [&](auto a, auto b) { return std::abs((*v)[a]) > std::abs((*v)[b]); });
    for (std::size_t k = 0; k < std::min<std::size_t>(3, n); ++k) marked.insert(idx[k]);
  }
  for (auto i : marked) plot.text(m.leverage[i] + dx, m.studentized[i], m.labels[i], kInk, 10);
  plot.title("Influence plot").subtitle("area ∝ Cook's distance; top 3 per measure labelled")
      .x_label("Leverage (hat value)")
      .y_label("Studentized residual");
  return plot;
}

// ---------------------------------------------------------------- effects and means

EffectCurve effect(const LM& fit, const dstruct::DataFrame& data, const std::string& column, double level,
                   std::size_t points) {
  const auto& info = fit.design();
  const auto preds = predictor_columns(info);
  if (std::ranges::find(preds, column) == preds.end())
    throw std::invalid_argument("effect: '" + column + "' is not a predictor of the model");
  EffectCurve e;
  e.term = column, e.response = info.response_name;
  std::vector<Setting> settings;
  if (const auto it = info.categorical_levels.find(column); it != info.categorical_levels.end()) {
    e.categorical = true, e.levels = it->second;
    for (std::size_t k = 0; k < e.levels.size(); ++k) settings.push_back({{column, e.levels[k]}}), e.x.push_back(k);
  } else {
    const auto v = present_values(data, column);
    if (v.empty()) throw std::invalid_argument("effect: '" + column + "' has no values");
    const auto [lo, hi] = std::ranges::minmax(v);
    e.x = linspace(lo, hi, std::max<std::size_t>(points, 2));
    for (double v : e.x) settings.push_back({{column, v}});
  }
  for (const auto& m : grid_means(fit, data, info, settings, level))
    e.estimate.push_back(m.estimate), e.lower.push_back(m.lower), e.upper.push_back(m.upper);
  return e;
}

RPlot plot_effect(const EffectCurve& e) {
  if (e.x.empty()) throw std::invalid_argument("plot_effect: empty effect");
  auto plot = RPlot::create();
  if (e.categorical) {
    plot.error_bars(e.x, e.lower, e.upper, 0.15, kBlue, 2.0).points(e.x, e.estimate, kBlue, 7.0);
    plot.x_ticks(e.x, e.levels).x_limits(-0.5, static_cast<double>(e.x.size()) - 0.5);
  } else {
    plot.ribbon(e.x, e.lower, e.upper, RGBA{37, 99, 235, 0.2}).lines(e.x, e.estimate, kBlue, 2.5);
  }
  plot.title("Effect of " + e.term).x_label(e.term).y_label(e.response.empty() ? "Fitted mean" : e.response);
  return plot;
}

RLayout plot_effects(const LM& fit, const dstruct::DataFrame& data, double level) {
  const auto preds = predictor_columns(fit.design());
  if (preds.empty()) throw std::invalid_argument("plot_effects: the model has no predictor");
  const std::size_t cols = grid_cols(preds.size()), rows = (preds.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (const auto& c : preds) layout.add(plot_effect(effect(fit, data, c, level)));
  layout.title("Effect plots").size(420 * cols, 380 * rows).fit_panels();
  return layout;
}

RPlot plot_interaction(const LM& fit, const dstruct::DataFrame& data, const std::string& x, const std::string& trace,
                       double level) {
  const auto& info = fit.design();
  const auto preds = predictor_columns(info);
  const auto tl = info.categorical_levels.find(trace);
  if (tl == info.categorical_levels.end()) throw std::invalid_argument("plot_interaction: trace must be a factor of the model");
  if (std::ranges::find(preds, x) == preds.end()) throw std::invalid_argument("plot_interaction: x is not a predictor");
  const auto xl = info.categorical_levels.find(x);
  const bool cat = xl != info.categorical_levels.end();
  std::vector<double> xs;
  if (cat) {
    for (std::size_t k = 0; k < xl->second.size(); ++k) xs.push_back(static_cast<double>(k));
  } else {
    const auto v = present_values(data, x);
    if (v.empty()) throw std::invalid_argument("plot_interaction: '" + x + "' has no values");
    const auto [lo, hi] = std::ranges::minmax(v);
    xs = linspace(lo, hi, 40);
  }
  std::vector<Setting> settings;
  for (const auto& lv : tl->second)
    for (std::size_t k = 0; k < xs.size(); ++k) settings.push_back({{trace, lv}, {x, cat ? Cell(xl->second[k]) : Cell(xs[k])}});
  const auto means = grid_means(fit, data, info, settings, level);
  auto plot = RPlot::create();
  std::vector<RGBA> colors;
  const double nt = static_cast<double>(tl->second.size());
  for (std::size_t t = 0; t < tl->second.size(); ++t) {
    std::vector<double> est, lo, hi, xx;
    for (std::size_t k = 0; k < xs.size(); ++k) {
      const auto& m = means[t * xs.size() + k];
      est.push_back(m.estimate), lo.push_back(m.lower), hi.push_back(m.upper);
      xx.push_back(cat ? xs[k] + 0.2 * ((t + 0.5) / nt - 0.5) : xs[k]);
    }
    const RGBA c = graphics::class_color(t);
    colors.push_back(c);
    if (cat) {
      plot.error_bars(xx, lo, hi, 0.08, c, 1.5).lines(xx, est, c, 2.0).points(xx, est, c, 6.0);
    } else {
      plot.ribbon(xx, lo, hi, RGBA{c.r, c.g, c.b, 0.15}).lines(xx, est, c, 2.5);
    }
  }
  if (cat) plot.x_ticks(xs, xl->second).x_limits(-0.5, static_cast<double>(xs.size()) - 0.5);
  plot.legend(tl->second, colors);
  plot.title(std::format("Interaction of {} and {}", x, trace)).x_label(x).y_label(info.response_name);
  return plot;
}

MarginalMeansComparison marginal_means_comparison(const LM& fit, const dstruct::DataFrame& data,
                                                  const std::string& factor, double level) {
  const auto& info = fit.design();
  const auto it = info.categorical_levels.find(factor);
  if (it == info.categorical_levels.end() || it->second.size() < 2)
    throw std::invalid_argument("marginal_means_comparison: '" + factor + "' is not a factor with two or more levels");
  MarginalMeansComparison c;
  c.factor = factor, c.levels = it->second, c.level = level;
  const std::size_t k = c.levels.size();
  std::vector<Setting> settings;
  for (const auto& lv : c.levels) settings.push_back({{factor, lv}});
  std::vector<std::pair<std::size_t, std::size_t>> pairs;
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = i + 1; j < k; ++j) pairs.emplace_back(i, j);
  linalg::DenseMatrix<double> cm(pairs.size(), k, 0.0);
  for (std::size_t r = 0; r < pairs.size(); ++r) cm(r, pairs[r].first) = 1, cm(r, pairs[r].second) = -1;
  auto [grid, groups] = reference_grid(data, info, settings);
  MarginalMeansOptions opt;
  opt.groups = std::move(groups), opt.contrasts = cm, opt.confidence_level = level, opt.simultaneous = false;
  const auto res = fit.estimated_marginal_means(grid, opt);
  for (const auto& m : res.means.estimates)
    c.estimate.push_back(m.estimate), c.lower.push_back(m.lower), c.upper.push_back(m.upper);
  const double df = static_cast<double>(fit.degrees_of_freedom());
  const double mm = static_cast<double>(pairs.size());
  const double crit = random::student_t_quantile(1 - (1 - level) / (2 * mm), df);
  c.p_values.assign(k, std::vector<double>(k, 1.0));
  std::vector<std::vector<double>> w(k, std::vector<double>(k, 0.0));
  for (std::size_t r = 0; r < pairs.size(); ++r) {
    const auto& e = res.contrasts.estimates[r];
    const double t = std::abs(e.estimate / e.standard_error);
    const double pv = std::min(1.0, 2 * (1 - random::student_t_cdf(t, df)) * mm);
    const auto [i, j] = pairs[r];
    c.p_values[i][j] = c.p_values[j][i] = pv;
    w[i][j] = w[j][i] = crit * e.standard_error;
  }
  c.arrow.assign(k, 0.0);
  if (k == 2) {
    c.arrow[0] = c.arrow[1] = w[0][1] / 2;
  } else {
    Rows a(k, std::vector<double>(k, 1.0));
    std::vector<double> rhs(k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
      a[i][i] = static_cast<double>(k - 1);
      for (std::size_t j = 0; j < k; ++j)
        if (j != i) rhs[i] += w[i][j];
    }
    const auto inv = inverse(a, "marginal_means_comparison");
    for (std::size_t i = 0; i < k; ++i) {
      double s = 0;
      for (std::size_t j = 0; j < k; ++j) s += inv[i][j] * rhs[j];
      c.arrow[i] = std::max(0.0, s);
    }
  }
  return c;
}

RPlot plot_marginal_means(const MarginalMeansComparison& c) {
  if (c.levels.empty()) throw std::invalid_argument("plot_marginal_means: no levels");
  auto plot = RPlot::create();
  std::vector<double> y(c.levels.size());
  std::iota(y.begin(), y.end(), 0.0);
  for (std::size_t i = 0; i < y.size(); ++i)
    plot.polygon({c.lower[i], c.upper[i], c.upper[i], c.lower[i]}, {y[i] - 0.2, y[i] - 0.2, y[i] + 0.2, y[i] + 0.2},
                 RGBA{37, 99, 235, 0.35}, true);
  std::vector<double> a0, a1;
  for (std::size_t i = 0; i < y.size(); ++i) a0.push_back(c.estimate[i] - c.arrow[i]), a1.push_back(c.estimate[i] + c.arrow[i]);
  plot.segments(a0, y, a1, y, kRed, 2.5);
  plot.points(a0, y, kRed, 4.0).points(a1, y, kRed, 4.0);
  plot.points(c.estimate, y, kInk, 6.0);
  label_rows(plot, c.levels);
  plot.legend({std::format("{:.0f}% confidence interval", 100 * c.level), "comparison arrow"}, {RGBA{37, 99, 235, 0.6}, kRed});
  std::string sub = "Bonferroni p:";
  for (std::size_t i = 0; i < c.levels.size(); ++i)
    for (std::size_t j = i + 1; j < c.levels.size(); ++j)
      sub += std::format(" {}–{} {}", c.levels[i], c.levels[j],
                         c.p_values[i][j] < 1e-4 ? std::string("<0.0001") : std::format("{:.4f}", c.p_values[i][j]));
  plot.title("Estimated marginal means of " + c.factor).subtitle(sub).x_label("Marginal mean").y_label("");
  fit_row_labels(plot, c.levels, true);
  return plot;
}

// ---------------------------------------------------------------- transformations and residual structure

BoxCoxProfile box_cox_profile(const LM& fit, const dstruct::DataFrame& data, double low, double high,
                              std::size_t points, double level) {
  if (!(high > low) || points < 3) throw std::invalid_argument("box_cox_profile: invalid grid");
  const auto d = model_design(fit, data);
  double sum_log = 0;
  for (double v : d.response) {
    if (!(v > 0)) throw std::invalid_argument("box_cox_profile: the response must be positive");
    sum_log += std::log(v);
  }
  const double n = static_cast<double>(d.response.size());
  const auto ll = [&](double lam) {
    std::vector<double> z;
    for (double v : d.response) z.push_back(std::abs(lam) < 1e-10 ? std::log(v) : (std::pow(v, lam) - 1) / lam);
    double rss = 0;
    for (double r : least_squares(d.rows, z).second) rss += r * r;
    return -n / 2 * std::log(rss / n) + (lam - 1) * sum_log;
  };
  BoxCoxProfile b;
  b.lambda = linspace(low, high, points);
  for (double l : b.lambda) b.log_likelihood.push_back(ll(l));
  const auto best = static_cast<std::size_t>(std::ranges::max_element(b.log_likelihood) - b.log_likelihood.begin());
  b.estimate = b.lambda[best];
  double top = b.log_likelihood[best];
  if (best > 0 && best + 1 < points) {
    const double h = b.lambda[1] - b.lambda[0], f0 = b.log_likelihood[best - 1], f1 = top, f2 = b.log_likelihood[best + 1];
    const double den = f0 - 2 * f1 + f2;
    if (den < 0) b.estimate += h * 0.5 * (f0 - f2) / den, top = ll(b.estimate);
  }
  b.cutoff = random::chi_squared_quantile(level, 1) / 2;
  const double target = top - b.cutoff;
  b.lower = b.upper = kNaN;
  for (std::size_t i = best; i > 0; --i)
    if (b.log_likelihood[i - 1] < target) {
      const double t = (target - b.log_likelihood[i - 1]) / (b.log_likelihood[i] - b.log_likelihood[i - 1]);
      b.lower = b.lambda[i - 1] + t * (b.lambda[i] - b.lambda[i - 1]);
      break;
    }
  for (std::size_t i = best; i + 1 < points; ++i)
    if (b.log_likelihood[i + 1] < target) {
      const double t = (b.log_likelihood[i] - target) / (b.log_likelihood[i] - b.log_likelihood[i + 1]);
      b.upper = b.lambda[i] + t * (b.lambda[i + 1] - b.lambda[i]);
      break;
    }
  return b;
}

RPlot plot_box_cox(const BoxCoxProfile& b) {
  if (b.lambda.empty()) throw std::invalid_argument("plot_box_cox: empty profile");
  auto plot = RPlot::create();
  plot.lines(b.lambda, b.log_likelihood, kBlue, 2.5);
  const double top = *std::ranges::max_element(b.log_likelihood);
  plot.abline_h(top - b.cutoff, kGrey, 1.0).abline_v(b.estimate, kRed, 1.5);
  if (std::isfinite(b.lower)) plot.abline_v(b.lower, kGrey, 1.0);
  if (std::isfinite(b.upper)) plot.abline_v(b.upper, kGrey, 1.0);
  const auto fmt = [](double v) { return std::isfinite(v) ? std::format("{:.2f}", v) : std::string("outside grid"); };
  plot.title("Box–Cox profile").subtitle(std::format("maximum at λ = {:.2f}; interval [{}, {}]", b.estimate, fmt(b.lower), fmt(b.upper)))
      .x_label("λ").y_label("Profile log-likelihood");
  return plot;
}

SpreadLevel spread_level(const LM& fit) {
  SpreadLevel s{};
  const auto& f = fit.fitted_values();
  const auto& r = fit.studentized_residuals();
  for (std::size_t i = 0; i < f.size(); ++i)
    if (f[i] > 0 && std::abs(r[i]) > 0 && std::isfinite(r[i]))
      s.log_fitted.push_back(std::log(f[i])), s.log_abs_residual.push_back(std::log(std::abs(r[i])));
  if (s.log_fitted.size() < 3) throw std::invalid_argument("spread_level: fewer than three usable cases");
  const double mx = finite_mean(s.log_fitted), my = finite_mean(s.log_abs_residual);
  double sxy = 0, sxx = 0;
  for (std::size_t i = 0; i < s.log_fitted.size(); ++i)
    sxy += (s.log_fitted[i] - mx) * (s.log_abs_residual[i] - my), sxx += (s.log_fitted[i] - mx) * (s.log_fitted[i] - mx);
  s.slope = sxx > 0 ? sxy / sxx : 0.0;
  s.intercept = my - s.slope * mx;
  s.power = 1 - s.slope;
  return s;
}

RPlot plot_spread_level(const SpreadLevel& s) {
  auto plot = RPlot::create();
  plot.points(s.log_fitted, s.log_abs_residual, kPoint, 4.0).abline(s.intercept, s.slope, kRed, 2.0);
  plot.title("Spread–level plot").subtitle(std::format("slope {:.3f}, suggested power transformation {:.2f}", s.slope, s.power))
      .x_label("log fitted value").y_label("log |studentized residual|");
  return plot;
}

RPlot plot_residual_acf(const std::vector<double>& residuals, std::size_t max_lag, double durbin_watson_p) {
  const std::size_t n = residuals.size();
  if (n < 3) throw std::invalid_argument("plot_residual_acf: need at least three residuals");
  if (max_lag == 0) max_lag = std::min<std::size_t>(n - 1, static_cast<std::size_t>(10 * std::log10(static_cast<double>(n))));
  max_lag = std::clamp<std::size_t>(max_lag, 1, n - 1);
  const auto r = acf(residuals, max_lag);
  std::vector<double> lag, val;
  for (std::size_t k = 1; k <= max_lag; ++k) lag.push_back(static_cast<double>(k)), val.push_back(r[k]);
  double num = 0, den = 0;
  for (std::size_t t = 0; t < n; ++t) {
    den += residuals[t] * residuals[t];
    if (t) num += (residuals[t] - residuals[t - 1]) * (residuals[t] - residuals[t - 1]);
  }
  const double bound = 1.959963984540054 / std::sqrt(static_cast<double>(n));
  auto plot = RPlot::create();
  plot.segments(lag, std::vector<double>(lag.size(), 0.0), lag, val, kBlue, 3.0);
  plot.abline_h(0.0, kGrey, 1.0).abline_h(bound, kRed, 1.0).abline_h(-bound, kRed, 1.0);
  std::string sub = std::format("Durbin–Watson d = {:.3f}", den > 0 ? num / den : kNaN);
  if (std::isfinite(durbin_watson_p)) sub += std::format(", p = {:.4f}", durbin_watson_p);
  plot.title("Residual autocorrelation").subtitle(sub).x_label("Lag").y_label("ACF");
  return plot;
}

// ---------------------------------------------------------------- robust regression

RobustDiagnostics robust_diagnostics(const RobustRegressionResult& fit, const linalg::DenseMatrix<double>& predictors) {
  const std::size_t n = fit.residuals.size();
  if (predictors.rows() != n || predictors.cols() == 0) throw std::invalid_argument("robust_diagnostics: predictor shape");
  if (!(fit.scale > 0)) throw std::invalid_argument("robust_diagnostics: zero robust scale");
  RobustDiagnostics d;
  d.weights = fit.weights;
  for (double r : fit.residuals) d.standardized_residuals.push_back(r / fit.scale);
  const auto mcd = minimum_covariance_determinant(predictors);
  for (double s : mcd.squared_distances) d.robust_distances.push_back(std::sqrt(std::max(0.0, s)));
  d.distance_cutoff = std::sqrt(random::chi_squared_quantile(0.975, static_cast<double>(predictors.cols())));
  for (std::size_t i = 0; i < n; ++i) {
    if (std::abs(d.standardized_residuals[i]) > d.residual_cutoff) d.outliers.push_back(i);
    if (d.robust_distances[i] > d.distance_cutoff) d.leverage_points.push_back(i);
  }
  return d;
}

RLayout plot_robust_diagnostics(const RobustDiagnostics& d, const std::vector<std::string>& labels) {
  const std::size_t n = d.weights.size();
  if (n == 0) throw std::invalid_argument("plot_robust_diagnostics: no cases");
  std::vector<std::string> lab = labels;
  if (lab.size() != n) {
    lab.clear();
    for (std::size_t i = 0; i < n; ++i) lab.push_back(std::to_string(i + 1));
  }
  std::vector<double> idx(n);
  std::iota(idx.begin(), idx.end(), 1.0);
  auto w = RPlot::create();
  w.segments(idx, std::vector<double>(n, 0.0), idx, d.weights, kBlue, 1.5).points(idx, d.weights, kBlue, 4.0);
  for (std::size_t i = 0; i < n; ++i)
    if (d.weights[i] < 0.5) w.text(idx[i] + label_offset(idx), d.weights[i], lab[i], kInk, 10);
  w.y_limits(0, 1.08).title("Robustness weights").x_label("Observation").y_label("Weight");
  auto r = RPlot::create();
  std::vector<double> gx, gy, ox, oy;
  for (std::size_t i = 0; i < n; ++i) {
    const bool flag = std::abs(d.standardized_residuals[i]) > d.residual_cutoff || d.robust_distances[i] > d.distance_cutoff;
    (flag ? ox : gx).push_back(d.robust_distances[i]);
    (flag ? oy : gy).push_back(d.standardized_residuals[i]);
    if (flag) r.text(d.robust_distances[i] + label_offset(d.robust_distances), d.standardized_residuals[i], lab[i], kInk, 10);
  }
  {
    const auto [rlo, rhi] = std::ranges::minmax(d.standardized_residuals);
    const double lo = std::min(rlo, -d.residual_cutoff), hi = std::max(rhi, d.residual_cutoff), pad = 0.08 * (hi - lo);
    const double xmax = std::max(*std::ranges::max_element(d.robust_distances), d.distance_cutoff);
    r.y_limits(lo - pad, hi + pad).x_limits(0.0, 1.12 * xmax);
  }
  r.points(gx, gy, kPoint, 4.0);
  if (!ox.empty()) r.points(ox, oy, kRed, 5.0);
  r.abline_h(d.residual_cutoff, kGrey, 1.0).abline_h(-d.residual_cutoff, kGrey, 1.0).abline_v(d.distance_cutoff, kGrey, 1.0);
  r.title("Residuals against robust distances").subtitle("red: beyond a residual or distance cut-off")
      .x_label("Robust (MCD) distance of predictors").y_label("Standardized robust residual");
  auto layout = RLayout::create(1, 2);
  layout.add(w).add(r).title("Robust regression diagnostics").size(1200, 450).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- quantile regression

RLayout plot_quantile_process(const QuantileProcess& q, const LM* ols) {
  if (q.quantiles.empty() || q.names.empty()) throw std::invalid_argument("plot_quantile_process: empty process");
  const std::size_t p = q.names.size(), cols = grid_cols(p), rows = (p + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t j = 0; j < p; ++j) {
    std::vector<double> est, lo, hi;
    for (std::size_t k = 0; k < q.quantiles.size(); ++k)
      est.push_back(q.coefficients[k][j]), lo.push_back(q.lower[k][j]), hi.push_back(q.upper[k][j]);
    auto plot = RPlot::create();
    plot.ribbon(q.quantiles, lo, hi, RGBA{37, 99, 235, 0.2}).lines(q.quantiles, est, kBlue, 2.0).points(q.quantiles, est, kBlue, 3.5);
    if (ols) {
      const auto& names = ols->coefficient_names();
      if (const auto it = std::ranges::find(names, q.names[j]); it != names.end()) {
        const auto c = static_cast<std::size_t>(it - names.begin());
        const auto ci = ols->confidence_intervals(q.level);
        plot.abline_h(ols->coefficients()[c], kRed, 2.0).abline_h(ci[c].lower, RGBA{220, 38, 38, 0.5}, 1.0)
            .abline_h(ci[c].upper, RGBA{220, 38, 38, 0.5}, 1.0);
      }
    }
    plot.abline_h(0.0, kGrey, 0.8).title(q.names[j]).x_label("Quantile level τ").y_label("Coefficient");
    layout.add(plot);
  }
  layout.title(ols ? "Quantile regression process (red: least squares)" : "Quantile regression process")
      .size(420 * cols, 360 * rows).fit_panels();
  return layout;
}

RPlot plot_quantile_fan(const dstruct::DataFrame& data, const std::string& response, const std::string& predictor,
                        const std::vector<double>& quantiles) {
  if (quantiles.empty()) throw std::invalid_argument("plot_quantile_fan: no quantile levels");
  const auto f = response + " ~ " + predictor;
  const auto xa = data.get_column(predictor).values(), ya = data.get_column(response).values();
  std::vector<double> x, y;
  for (std::size_t i = 0; i < xa.size(); ++i)
    if (!data.is_null(predictor, i) && !data.is_null(response, i) && std::isfinite(xa[i]) && std::isfinite(ya[i]))
      x.push_back(xa[i]), y.push_back(ya[i]);
  if (x.size() < 2) throw std::invalid_argument("plot_quantile_fan: fewer than two complete rows");
  const auto [lo, hi] = std::ranges::minmax(x);
  auto plot = RPlot::create();
  plot.points(x, y, RGBA{107, 114, 128, 0.6}, 4.0);
  std::vector<std::string> labels;
  std::vector<RGBA> colors;
  for (std::size_t k = 0; k < quantiles.size(); ++k) {
    QuantileRegressionOptions o;
    o.quantile = quantiles[k];
    const QuantileRegression qr(data, f, o);
    const auto& b = qr.coefficients();
    const double pos = quantiles.size() > 1 ? static_cast<double>(k) / (quantiles.size() - 1) : 0.5;
    const RGBA c{static_cast<unsigned char>(37 + pos * (220 - 37)), static_cast<unsigned char>(99 - pos * (99 - 38)),
                 static_cast<unsigned char>(235 - pos * (235 - 38))};
    plot.lines({lo, hi}, {b[0] + b[1] * lo, b[0] + b[1] * hi}, c, 2.0);
    labels.push_back(std::format("τ = {}", graphics::format_value(quantiles[k], 2))), colors.push_back(c);
  }
  const LM ls(data, f);
  plot.lines({lo, hi}, {ls.coefficients()[0] + ls.coefficients()[1] * lo, ls.coefficients()[0] + ls.coefficients()[1] * hi},
             kInk, 1.2);
  labels.push_back("least squares"), colors.push_back(kInk);
  plot.legend(labels, colors).title(std::format("Regression quantiles of {} on {}", response, predictor)).x_label(predictor)
      .y_label(response);
  return plot;
}

// ---------------------------------------------------------------- segmented, nonlinear, isotonic

RPlot plot_segmented(const std::vector<double>& x, const std::vector<double>& y, const SegmentedRegressionResult& fit) {
  if (x.size() != y.size() || x.empty()) throw std::invalid_argument("plot_segmented: one response per predictor value");
  const auto mean = [&](double v) {
    double m = fit.value_at_origin, at = fit.origin;
    for (std::size_t s = 0; s < fit.slopes.size(); ++s) {
      const double end = s < fit.breakpoints.size() ? fit.breakpoints[s] : INFINITY;
      const double to = std::min(v, end);
      if (to > at) m += fit.slopes[s] * (to - at), at = to;
      if (v <= end) break;
    }
    return m;
  };
  const double hi = *std::ranges::max_element(x);
  std::vector<double> bx{fit.origin};
  for (double b : fit.breakpoints) bx.push_back(b);
  bx.push_back(hi);
  std::vector<double> by;
  for (double v : bx) by.push_back(mean(v));
  auto plot = RPlot::create();
  const auto [ylo, yhi] = std::ranges::minmax(y);
  for (const auto& iv : fit.intervals)
    plot.polygon({iv.lower.value, iv.upper.value, iv.upper.value, iv.lower.value}, {ylo, ylo, yhi, yhi},
                 RGBA{220, 38, 38, 0.12}, true);
  plot.points(x, y, kPoint, 4.0).lines(bx, by, kBlue, 2.5);
  std::string sub;
  for (std::size_t k = 0; k < fit.breakpoints.size(); ++k) {
    plot.abline_v(fit.breakpoints[k], kRed, 1.2);
    sub += std::format("{}breakpoint {:.3g}", k ? "; " : "", fit.breakpoints[k]);
    if (k < fit.intervals.size())
      sub += std::format(" [{:.3g}, {:.3g}]", fit.intervals[k].lower.value, fit.intervals[k].upper.value);
  }
  plot.title("Segmented regression").subtitle(sub).x_label("x").y_label("y");
  return plot;
}

RPlot plot_nls_fit(const std::vector<double>& x, const std::vector<double>& y, const CurveModel& model,
                   const NonlinearLeastSquaresResult& fit, double level) {
  const std::size_t n = x.size(), p = fit.parameters.size();
  if (n != y.size() || n <= p) throw std::invalid_argument("plot_nls_fit: sizes or residual df");
  const auto [lo, hi] = std::ranges::minmax(x);
  const auto grid = linspace(lo, hi, 200);
  const double t = random::student_t_quantile(0.5 + level / 2, static_cast<double>(n - p));
  std::vector<double> f, l, u;
  for (double g : grid) {
    const double m = model(g, fit.parameters);
    std::vector<double> grad(p);
    for (std::size_t j = 0; j < p; ++j) {
      auto th = fit.parameters;
      const double h = 1e-6 * std::max(1.0, std::abs(th[j]));
      th[j] += h;
      const double up = model(g, th);
      th[j] -= 2 * h;
      grad[j] = (up - model(g, th)) / (2 * h);
    }
    double v = 0;
    for (std::size_t a = 0; a < p; ++a)
      for (std::size_t b = 0; b < p; ++b) v += grad[a] * fit.covariance(a, b) * grad[b];
    const double se = std::sqrt(std::max(0.0, v));
    f.push_back(m), l.push_back(m - t * se), u.push_back(m + t * se);
  }
  auto plot = RPlot::create();
  plot.ribbon(grid, l, u, RGBA{37, 99, 235, 0.2}).lines(grid, f, kBlue, 2.5).points(x, y, kInk, 4.5);
  std::string sub;
  for (std::size_t j = 0; j < p; ++j)
    sub += std::format("{}θ{} = {} (SE {})", j ? ", " : "", j + 1, graphics::format_value(fit.parameters[j], 4),
                       graphics::format_value(std::sqrt(fit.covariance(j, j)), 3));
  plot.title("Nonlinear least-squares fit").subtitle(sub).x_label("x").y_label("y");
  return plot;
}

NlsProfile nls_profile(const std::vector<double>& x, const std::vector<double>& y, const CurveModel& model,
                       const NonlinearLeastSquaresResult& fit, std::vector<std::string> names, double width,
                       std::size_t points, const std::vector<double>& weights) {
  const std::size_t p = fit.parameters.size(), n = x.size();
  if (n != y.size() || n <= p || p == 0) throw std::invalid_argument("nls_profile: sizes or residual df");
  if (!weights.empty() && weights.size() != n) throw std::invalid_argument("nls_profile: one weight per observation");
  const auto weight = [&](std::size_t i) { return weights.empty() ? 1.0 : weights[i]; };
  points = std::max<std::size_t>(points, 5);
  if (points % 2 == 0) ++points;
  if (names.size() != p) {
    names.clear();
    for (std::size_t j = 0; j < p; ++j) names.push_back(std::format("θ{}", j + 1));
  }
  const double s = std::sqrt(fit.residual_variance), s_hat = fit.residual_sum_squares;
  const auto rss_at = [&](const std::vector<double>& th) {
    double r = 0;
    for (std::size_t i = 0; i < n; ++i) r += weight(i) * (y[i] - model(x[i], th)) * (y[i] - model(x[i], th));
    return r;
  };
  // Minimize RSS over the free parameters with the fixed ones set; returns {rss, full parameter vector}.
  const auto refit = [&](const std::vector<std::pair<std::size_t, double>>& fixed, std::vector<double> start) {
    std::vector<std::size_t> free;
    for (std::size_t j = 0; j < p; ++j)
      if (std::ranges::none_of(fixed, [&](const auto& f) { return f.first == j; })) free.push_back(j);
    auto full = start;
    for (const auto& [j, v] : fixed) full[j] = v;
    if (free.empty()) return std::pair{rss_at(full), full};
    std::vector<double> init;
    for (auto j : free) init.push_back(full[j]);
    try {
      const auto r = nonlinear_least_squares(y, init, [&](const std::vector<double>& b) {
        auto th = full;
        for (std::size_t k = 0; k < free.size(); ++k) th[free[k]] = b[k];
        std::vector<double> m;
        for (double v : x) m.push_back(model(v, th));
        return m;
      }, NonlinearLeastSquaresOptions{.weights = weights});
      for (std::size_t k = 0; k < free.size(); ++k) full[free[k]] = r.parameters[k];
      return std::pair{rss_at(full), full};
    } catch (const std::exception&) {
      return std::pair{kNaN, full};
    }
  };
  NlsProfile out;
  out.names = names, out.estimate = fit.parameters;
  out.grid.resize(p), out.tau.resize(p), out.trace.resize(p);
  const std::size_t mid = points / 2;
  for (std::size_t j = 0; j < p; ++j) {
    const double se = std::sqrt(fit.covariance(j, j));
    out.grid[j] = linspace(fit.parameters[j] - width * se, fit.parameters[j] + width * se, points);
    out.tau[j].assign(points, kNaN);
    out.trace[j].assign(points, fit.parameters);
    out.tau[j][mid] = 0.0;
    for (int dir : {-1, 1}) {
      auto start = fit.parameters;
      for (std::size_t step = 1; step <= mid; ++step) {
        const std::size_t k = dir < 0 ? mid - step : mid + step;
        const auto [rss, th] = refit({{j, out.grid[j][k]}}, start);
        out.trace[j][k] = th;
        if (std::isfinite(rss)) start = th;
        out.tau[j][k] = (dir < 0 ? -1.0 : 1.0) * std::sqrt(std::max(0.0, rss - s_hat)) / s;
      }
    }
  }
  out.surface.assign(p * p, {});
  for (std::size_t j = 0; j < p; ++j)
    for (std::size_t l = j + 1; l < p; ++l) {
      auto& z = out.surface[j * p + l];
      z.assign(points, std::vector<double>(points, kNaN));
      for (std::size_t a = 0; a < points; ++a)
        for (std::size_t b = 0; b < points; ++b) {
          const auto [rss, th] = refit({{j, out.grid[j][a]}, {l, out.grid[l][b]}}, fit.parameters);
          z[a][b] = std::isfinite(rss) ? std::sqrt(std::max(0.0, rss - s_hat)) / s : kNaN;
        }
    }
  return out;
}

RLayout plot_nls_profile(const NlsProfile& pr) {
  const std::size_t p = pr.names.size();
  if (p == 0 || pr.grid.size() != p) throw std::invalid_argument("plot_nls_profile: empty profile");
  const std::size_t pairs = p * (p - 1) / 2, cols = std::clamp<std::size_t>(std::max(p, pairs), 1, 3);
  const std::size_t total = p + pairs, rows = (total + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t j = 0; j < p; ++j) {
    auto plot = RPlot::create();
    std::vector<double> g, t;
    for (std::size_t k = 0; k < pr.grid[j].size(); ++k)
      if (std::isfinite(pr.tau[j][k])) g.push_back(pr.grid[j][k]), t.push_back(pr.tau[j][k]);
    plot.lines(g, t, kBlue, 2.5).points(g, t, kBlue, 3.5);
    plot.abline_h(0.0, kGrey, 0.8).abline_v(pr.estimate[j], kGrey, 0.8);
    for (double c : {-2.0, 2.0}) plot.abline_h(c, RGBA{220, 38, 38, 0.5}, 1.0);
    plot.title("Profile τ: " + pr.names[j]).x_label(pr.names[j]).y_label("τ");
    layout.add(plot);
  }
  for (std::size_t j = 0; j < p; ++j)
    for (std::size_t l = j + 1; l < p; ++l) {
      auto plot = RPlot::create();
      const auto& z = pr.surface[j * p + l];
      const std::array<RGBA, 3> cols3{RGBA{37, 99, 235}, RGBA{124, 58, 237}, RGBA{220, 38, 38}};
      for (std::size_t c = 0; c < 3; ++c) plot.contour(pr.grid[j], pr.grid[l], z, c + 1.0, cols3[c], 1.8);
      std::vector<double> tj, tl, uj, ul;
      for (std::size_t k = 0; k < pr.grid[j].size(); ++k) tj.push_back(pr.grid[j][k]), tl.push_back(pr.trace[j][k][l]);
      for (std::size_t k = 0; k < pr.grid[l].size(); ++k) uj.push_back(pr.trace[l][k][j]), ul.push_back(pr.grid[l][k]);
      plot.lines(tj, tl, kGrey, 1.2).lines(uj, ul, kGrey, 1.2).points({pr.estimate[j]}, {pr.estimate[l]}, kInk, 6.0);
      plot.x_limits(pr.grid[j].front(), pr.grid[j].back()).y_limits(pr.grid[l].front(), pr.grid[l].back());
      plot.legend({"|τ| = 1", "|τ| = 2", "|τ| = 3", "profile traces"}, {cols3[0], cols3[1], cols3[2], kGrey});
      plot.title(pr.names[j] + " and " + pr.names[l]).x_label(pr.names[j]).y_label(pr.names[l]);
      layout.add(plot);
    }
  layout.title("Profile traces and pairwise profile contours").size(430 * cols, 380 * rows).fit_panels();
  return layout;
}

RPlot plot_isotonic(const std::vector<double>& x, const std::vector<double>& y, const IsotonicModel& fit) {
  if (x.size() != y.size() || x.empty()) throw std::invalid_argument("plot_isotonic: one response per predictor value");
  auto plot = RPlot::create();
  const auto [ylo, yhi] = std::ranges::minmax(y);
  const auto& blocks = fit.blocks();
  for (std::size_t b = 0; b < blocks.size(); ++b)
    if (blocks[b].observations > 1)
      plot.polygon({blocks[b].first_x, blocks[b].last_x, blocks[b].last_x, blocks[b].first_x}, {ylo, ylo, yhi, yhi},
                   b % 2 ? RGBA{37, 99, 235, 0.08} : RGBA{37, 99, 235, 0.16}, true);
  plot.points(x, y, kInk, 4.0);
  std::vector<double> sx, sy;
  for (const auto& b : blocks) sx.push_back(b.first_x), sy.push_back(b.level);
  if (blocks.back().last_x > sx.back()) sx.push_back(blocks.back().last_x), sy.push_back(blocks.back().level);
  if (sx.size() >= 2) plot.steps(sx, sy, "isotonic fit", kRed, 2.5);
  std::vector<double> x0, x1, yy;
  for (const auto& b : blocks) x0.push_back(b.first_x), x1.push_back(b.last_x), yy.push_back(b.level);
  plot.segments(x0, yy, x1, yy, kRed, 4.0);
  std::size_t pooled = 0;
  for (const auto& b : blocks) pooled += b.observations > 1;
  plot.title("Isotonic regression").subtitle(std::format("{} blocks from {} points ({} pooled)", blocks.size(), x.size(), pooled))
      .x_label("x").y_label("y");
  return plot;
}

// ---------------------------------------------------------------- method comparison

LineCoefficients passing_bablok_regression(const std::vector<double>& x, const std::vector<double>& y) {
  if (x.size() != y.size()) throw std::invalid_argument("passing_bablok_regression: sizes differ");
  std::vector<double> s;
  std::size_t below = 0;
  for (std::size_t i = 0; i < x.size(); ++i)
    for (std::size_t j = i + 1; j < x.size(); ++j) {
      const double dx = x[j] - x[i], dy = y[j] - y[i];
      if (dx == 0) {
        if (dy != 0) s.push_back(dy > 0 ? INFINITY : -INFINITY), below += dy < 0;
        continue;
      }
      const double v = dy / dx;
      if (v == -1) continue;
      s.push_back(v);
      below += v < -1;
    }
  if (std::ranges::none_of(s, [](double v) { return std::isfinite(v); }))
    throw std::invalid_argument("passing_bablok_regression: no pair with distinct x");
  std::ranges::sort(s);
  const std::size_t n = s.size();
  double slope;
  if (n % 2) {
    slope = s[std::min(n - 1, (n - 1) / 2 + below)];
  } else {
    const std::size_t a = std::min(n - 1, n / 2 - 1 + below), b = std::min(n - 1, n / 2 + below);
    slope = (s[a] + s[b]) / 2;
  }
  std::vector<double> r;
  for (std::size_t i = 0; i < x.size(); ++i) r.push_back(y[i] - slope * x[i]);
  std::ranges::sort(r);
  const std::size_t m = r.size();
  return {m % 2 ? r[m / 2] : (r[m / 2 - 1] + r[m / 2]) / 2, slope};
}

RPlot plot_line_fits(const std::vector<double>& x, const std::vector<double>& y, const std::string& x_label,
                     const std::string& y_label, double variance_ratio) {
  if (x.size() != y.size() || x.size() < 3) throw std::invalid_argument("plot_line_fits: need three or more pairs");
  const double mx = finite_mean(x), my = finite_mean(y);
  double sxy = 0, sxx = 0;
  for (std::size_t i = 0; i < x.size(); ++i) sxy += (x[i] - mx) * (y[i] - my), sxx += (x[i] - mx) * (x[i] - mx);
  const LineCoefficients ols{my - sxy / sxx * mx, sxy / sxx};
  const auto dem = deming_regression(x, y, variance_ratio);
  const auto pb = passing_bablok_regression(x, y);
  const auto ts = theil_sen_regression(x, y);
  const auto [xl, xh] = std::ranges::minmax(x);
  const auto [yl, yh] = std::ranges::minmax(y);
  const double lo = std::min(xl, yl), hi = std::max(xh, yh);
  auto plot = RPlot::create();
  plot.points(x, y, RGBA{107, 114, 128, 0.7}, 4.0);
  plot.lines({lo, hi}, {lo, hi}, RGBA{17, 24, 39, 0.5}, 1.0);
  std::vector<std::string> labels{"identity"};
  std::vector<RGBA> colors{RGBA{17, 24, 39, 0.5}};
  const auto add = [&](const std::string& name, const LineCoefficients& l, std::size_t k) {
    const RGBA c = graphics::class_color(k);
    plot.lines({lo, hi}, {l.intercept + l.slope * lo, l.intercept + l.slope * hi}, c, 2.0);
    labels.push_back(std::format("{}: {} + {}x", name, graphics::format_value(l.intercept, 3), graphics::format_value(l.slope, 3)));
    colors.push_back(c);
  };
  add("OLS", ols, 0);
  if (dem.coefficients) add("Deming", *dem.coefficients, 1);
  add("Passing–Bablok", pb, 2);
  add("Theil–Sen", ts, 3);
  plot.legend(labels, colors).title("Method comparison").x_label(x_label).y_label(y_label);
  return plot;
}

RLayout plot_anova_decomposition(const LM& fit, const dstruct::DataFrame& data, const std::string& factor, double level) {
  const auto c = marginal_means_comparison(fit, data, factor, level);
  auto means = RPlot::create();
  std::vector<double> x(c.levels.size());
  std::iota(x.begin(), x.end(), 0.0);
  means.error_bars(x, c.lower, c.upper, 0.15, kBlue, 2.0).points(x, c.estimate, kBlue, 7.0);
  const double grand = finite_mean(fit.fitted_values());
  means.abline_h(grand, kGrey, 1.0);
  means.x_ticks(x, c.levels).x_limits(-0.5, static_cast<double>(x.size()) - 0.5);
  means.title("Means of " + factor).subtitle(std::format("{:.0f}% intervals; grey line: mean fitted value", 100 * level))
      .x_label(factor).y_label(fit.design().response_name);
  const auto rows = fit.anova();
  double total = 0;
  for (const auto& r : rows) total += r.sum_sq;
  auto ss = RPlot::create();
  std::vector<double> v;
  std::vector<std::string> labels;
  std::vector<RGBA> colors;
  for (std::size_t i = rows.size(); i-- > 0;) {
    v.push_back(rows[i].sum_sq);
    labels.push_back(rows[i].term == "Residuals"
                         ? std::format("Residuals ({:.0f}%)", 100 * rows[i].sum_sq / total)
                         : std::format("{} ({:.0f}%, p {})", rows[i].term, 100 * rows[i].sum_sq / total,
                                       rows[i].p_value < 1e-4 ? std::string("< 0.0001") : std::format("= {:.4f}", rows[i].p_value)));
    colors.push_back(rows[i].term == "Residuals" ? kLight : kBlue);
  }
  hbars(ss, v, colors);
  label_rows(ss, labels);
  ss.abline_v(0.0, kInk, 1.0).title("Sums of squares (sequential)").x_label("Sum of squares").y_label("");
  fit_row_labels(ss, labels, false);
  auto layout = RLayout::create(1, 2);
  layout.add(means).add(ss).title("Analysis of variance").size(1250, 430).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- designed experiments

RPlot plot_response_surface(const QuadraticSurface& s, const linalg::DenseMatrix<double>& runs, std::size_t a,
                            std::size_t b, double radius, const std::vector<std::string>& names) {
  const std::size_t k = s.linear.size();
  if (a >= k || b >= k || a == b) throw std::invalid_argument("plot_response_surface: factor index out of range");
  const auto name = [&](std::size_t j) { return j < names.size() ? names[j] : std::format("x{}", j + 1); };
  const auto g = linspace(-radius, radius, 61);
  std::vector<std::vector<double>> z(g.size(), std::vector<double>(g.size()));
  std::vector<double> pt(k, 0.0);
  for (std::size_t i = 0; i < g.size(); ++i)
    for (std::size_t j = 0; j < g.size(); ++j) pt[a] = g[i], pt[b] = g[j], z[i][j] = predict_quadratic_surface(s, pt);
  auto plot = RPlot::create();
  double zlo = INFINITY, zhi = -INFINITY;
  for (const auto& row : z)
    for (double v : row) zlo = std::min(zlo, v), zhi = std::max(zhi, v);
  graphics::FilledContourOptions opt;
  opt.levels = graphics::pretty_ticks(zlo, zhi, 12);
  if (opt.levels.front() > zlo) opt.levels.insert(opt.levels.begin(), zlo);
  if (opt.levels.back() < zhi) opt.levels.push_back(zhi);
  opt.color_bar = true, opt.color_bar_label = "fitted";
  graphics::add_filled_contours(plot, g, g, z, opt);
  if (runs.rows() > 0 && runs.cols() == k) {
    std::vector<double> rx, ry;
    for (std::size_t r = 0; r < runs.rows(); ++r) rx.push_back(runs(r, a)), ry.push_back(runs(r, b));
    plot.points(rx, ry, kInk, 5.0);
  }
  // Steepest ascent from the centre along the gradient b + 2Bx in the (a, b) plane.
  std::vector<double> px{0.0}, py{0.0};
  std::vector<double> cur(k, 0.0);
  for (int it = 0; it < 4000; ++it) {
    double ga = s.linear[a], gb = s.linear[b];
    for (std::size_t j = 0; j < k; ++j) ga += 2 * s.quadratic(a, j) * cur[j], gb += 2 * s.quadratic(b, j) * cur[j];
    const double norm = std::hypot(ga, gb);
    if (norm < 1e-6) break;
    cur[a] += 0.005 * radius * ga / norm, cur[b] += 0.005 * radius * gb / norm;
    if (std::abs(cur[a]) > radius || std::abs(cur[b]) > radius) break;
    px.push_back(cur[a]), py.push_back(cur[b]);
  }
  plot.lines(px, py, RGBA{255, 255, 255}, 2.5);
  if (s.stationary_point.size() == k) {
    const double sx = s.stationary_point[a], sy = s.stationary_point[b];
    if (std::abs(sx) <= radius && std::abs(sy) <= radius) plot.points({sx}, {sy}, kRed, 8.0);
  }
  static constexpr std::array kinds{"maximum", "minimum", "saddle point", "ridge"};
  plot.title("Fitted response surface")
      .subtitle(std::format("stationary {} at ({}), predicted {}", kinds[static_cast<std::size_t>(s.kind) % 4],
                            [&] {
                              std::string t;
                              for (std::size_t j = 0; j < s.stationary_point.size(); ++j)
                                t += (j ? ", " : "") + graphics::format_value(s.stationary_point[j], 2);
                              return t;
                            }(),
                            graphics::format_value(s.stationary_response, 4)))
      .x_label(name(a)).y_label(name(b));
  return plot;
}

FactorialEffects factorial_effects(const linalg::DenseMatrix<double>& runs, const std::vector<double>& y,
                                   std::vector<std::string> names, std::size_t max_order) {
  const std::size_t n = runs.rows(), k = runs.cols();
  if (n != y.size() || n < 2 || k == 0 || k > 20) throw std::invalid_argument("factorial_effects: design shape");
  for (std::size_t r = 0; r < n; ++r)
    for (std::size_t c = 0; c < k; ++c)
      if (runs(r, c) != 1 && runs(r, c) != -1) throw std::invalid_argument("factorial_effects: entries must be ±1");
  if (names.size() != k) {
    names.clear();
    for (std::size_t c = 0; c < k; ++c) names.push_back(std::string(1, static_cast<char>('A' + c)));
  }
  const bool single = std::ranges::all_of(names, [](const auto& s) { return s.size() == 1; });
  if (max_order == 0) max_order = k;
  FactorialEffects e{};
  // Visit masks by order, then Yates order, so each alias set keeps its lowest-order member.
  std::vector<std::size_t> masks;
  for (std::size_t mask = 1; mask < (std::size_t{1} << k); ++mask)
    if (static_cast<std::size_t>(std::popcount(mask)) <= max_order) masks.push_back(mask);
  std::ranges::stable_sort(masks, [](std::size_t a, std::size_t b) { return std::popcount(a) < std::popcount(b); });
  std::vector<std::vector<double>> seen;
  std::vector<std::pair<std::size_t, std::pair<std::string, double>>> kept;
  for (const std::size_t mask : masks) {
    std::vector<double> col(n, 1.0);
    for (std::size_t r = 0; r < n; ++r)
      for (std::size_t c = 0; c < k; ++c)
        if (mask >> c & 1) col[r] *= runs(r, c);
    const auto neg = [&] {
      auto v = col;
      for (double& x : v) x = -x;
      return v;
    }();
    if (std::ranges::any_of(seen, [&](const auto& v) { return v == col || v == neg; })) continue;
    seen.push_back(col);
    double plus = 0, minus = 0;
    std::size_t np = 0, nm = 0;
    for (std::size_t r = 0; r < n; ++r) {
      (col[r] > 0 ? plus : minus) += y[r];
      (col[r] > 0 ? np : nm) += 1;
    }
    if (!np || !nm) continue;
    std::string label;
    for (std::size_t c = 0; c < k; ++c)
      if (mask >> c & 1) label += (label.empty() || single ? "" : ":") + names[c];
    kept.push_back({mask, {label, plus / np - minus / nm}});
  }
  std::ranges::sort(kept, {}, &decltype(kept)::value_type::first);
  for (const auto& [mask, le] : kept) e.labels.push_back(le.first), e.effects.push_back(le.second);
  const auto median = [](std::vector<double> v) {
    std::ranges::sort(v);
    const std::size_t m = v.size();
    return m == 0 ? 0.0 : m % 2 ? v[m / 2] : (v[m / 2 - 1] + v[m / 2]) / 2;
  };
  std::vector<double> abs;
  for (double v : e.effects) abs.push_back(std::abs(v));
  const double s0 = 1.5 * median(abs);
  std::vector<double> trimmed;
  for (double v : abs)
    if (v < 2.5 * s0) trimmed.push_back(v);
  e.pse = 1.5 * median(trimmed);
  const double m = static_cast<double>(e.effects.size()), d = m / 3;
  e.margin = random::student_t_quantile(0.975, d) * e.pse;
  e.simultaneous_margin = random::student_t_quantile((1 + std::pow(0.95, 1 / m)) / 2, d) * e.pse;
  return e;
}

RLayout plot_factorial(const linalg::DenseMatrix<double>& runs, const std::vector<double>& y, std::vector<std::string> names) {
  const std::size_t k = runs.cols(), n = runs.rows();
  if (names.size() != k) {
    names.clear();
    for (std::size_t c = 0; c < k; ++c) names.push_back(std::string(1, static_cast<char>('A' + c)));
  }
  const auto e = factorial_effects(runs, y, names);
  const double grand = finite_mean(y);
  const auto level_mean = [&](std::size_t c, double s, std::size_t c2 = SIZE_MAX, double s2 = 0) {
    double t = 0;
    std::size_t m = 0;
    for (std::size_t r = 0; r < n; ++r)
      if (runs(r, c) == s && (c2 == SIZE_MAX || runs(r, c2) == s2)) t += y[r], ++m;
    return m ? t / m : kNaN;
  };
  auto main = RPlot::create();
  std::vector<double> ticks;
  std::vector<std::string> tick_labels;
  for (std::size_t c = 0; c < k; ++c) {
    const double x0 = 3.0 * c;
    main.lines({x0, x0 + 1}, {level_mean(c, -1), level_mean(c, 1)}, kBlue, 2.5).points({x0, x0 + 1}, {level_mean(c, -1), level_mean(c, 1)}, kBlue, 6.0);
    ticks.push_back(x0 + 0.5), tick_labels.push_back(names[c]);
  }
  main.abline_h(grand, kGrey, 1.0).x_ticks(ticks, tick_labels).x_limits(-0.6, 3.0 * k - 1.4);
  main.title("Main effects").subtitle("each segment runs from the low to the high level").x_label("Factor")
      .y_label("Mean response");
  auto inter = RPlot::create();
  std::size_t best_a = 0, best_b = 1;
  double best = -1;
  for (std::size_t i = 0; i < e.labels.size(); ++i) {
    for (std::size_t c = 0; c < k; ++c)
      for (std::size_t c2 = c + 1; c2 < k; ++c2) {
        const bool single = std::ranges::all_of(names, [](const auto& s) { return s.size() == 1; });
        if (e.labels[i] == names[c] + (single ? "" : ":") + names[c2] && std::abs(e.effects[i]) > best)
          best = std::abs(e.effects[i]), best_a = c, best_b = c2;
      }
  }
  if (k >= 2) {
    for (double s2 : {-1.0, 1.0}) {
      const RGBA c = s2 < 0 ? kBlue : kRed;
      inter.lines({-1, 1}, {level_mean(best_a, -1, best_b, s2), level_mean(best_a, 1, best_b, s2)}, c, 2.5)
          .points({-1, 1}, {level_mean(best_a, -1, best_b, s2), level_mean(best_a, 1, best_b, s2)}, c, 6.0);
    }
    inter.legend({names[best_b] + " −", names[best_b] + " +"}, {kBlue, kRed}).x_ticks({-1, 1}, {"−", "+"}).x_limits(-1.4, 1.4);
    inter.title(std::format("Interaction {} × {}", names[best_a], names[best_b])).x_label(names[best_a]).y_label("Mean response");
  } else {
    inter.title("Interaction (needs two factors)");
  }
  const std::size_t m = e.effects.size();
  std::vector<std::size_t> order(m);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](auto i, auto j) { return std::abs(e.effects[i]) < std::abs(e.effects[j]); });
  auto half = RPlot::create();
  std::vector<double> q, a;
  for (std::size_t r = 0; r < m; ++r)
    q.push_back(random::normal_quantile(0.5 + 0.5 * (r + 0.5) / m)), a.push_back(std::abs(e.effects[order[r]]));
  half.points(q, a, kBlue, 5.0);
  for (std::size_t r = 0; r < m; ++r)
    if (a[r] > e.margin) half.text(q[r] + label_offset(q), a[r], e.labels[order[r]], kInk, 11);
  if (e.pse > 0) half.abline(0.0, e.pse, kGrey, 1.0);
  half.title("Half-normal plot of effects").subtitle("grey line: slope = Lenth PSE").x_label("Half-normal quantile")
      .y_label("|effect|");
  auto pareto = RPlot::create();
  std::vector<double> v;
  std::vector<std::string> labels;
  std::vector<RGBA> colors;
  for (auto i : order) {
    v.push_back(std::abs(e.effects[i])), labels.push_back(e.labels[i]);
    colors.push_back(e.effects[i] >= 0 ? kBlue : kRed);
  }
  hbars(pareto, v, colors);
  label_rows(pareto, labels);
  pareto.abline_v(e.margin, kInk, 1.2).abline_v(e.simultaneous_margin, kGrey, 1.2);
  pareto.title("Pareto chart of effects").subtitle(std::format("ME {} (black), SME {} (grey); blue positive, red negative",
                                                                graphics::format_value(e.margin, 3),
                                                                graphics::format_value(e.simultaneous_margin, 3)))
      .x_label("|effect|").y_label("");
  auto layout = RLayout::create(2, 2);
  layout.add(main).add(inter).add(half).add(pareto).title("Two-level factorial analysis").size(1200, 900).fit_panels();
  return layout;
}

double scaled_prediction_variance(const linalg::DenseMatrix<double>& runs, DesignModel model, const std::vector<double>& point) {
  if (point.size() != runs.cols()) throw std::invalid_argument("scaled_prediction_variance: one coordinate per factor");
  const auto inv = design_information_inverse(runs, model);
  return static_cast<double>(runs.rows()) * quad(inv, expand(point, model));
}

RLayout plot_design_variance(const std::vector<NamedDesign>& designs, DesignModel model, double radius) {
  if (designs.empty()) throw std::invalid_argument("plot_design_variance: no designs");
  const std::size_t k = designs[0].runs.cols();
  for (const auto& d : designs)
    if (d.runs.cols() != k) throw std::invalid_argument("plot_design_variance: factor counts differ");
  const auto& first = designs[0];
  const auto inv0 = design_information_inverse(first.runs, model);
  const double n0 = static_cast<double>(first.runs.rows());
  auto surf = RPlot::create();
  if (k >= 2) {
    const auto g = linspace(-radius, radius, 41);
    std::vector<std::vector<double>> z(g.size(), std::vector<double>(g.size()));
    std::vector<double> pt(k, 0.0);
    for (std::size_t i = 0; i < g.size(); ++i)
      for (std::size_t j = 0; j < g.size(); ++j) pt[0] = g[i], pt[1] = g[j], z[i][j] = n0 * quad(inv0, expand(pt, model));
    graphics::FilledContourOptions opt;
    opt.color_bar = true, opt.color_bar_label = "SPV";
    graphics::add_filled_contours(surf, g, g, z, opt);
    std::vector<double> rx, ry;
    for (std::size_t r = 0; r < first.runs.rows(); ++r) rx.push_back(first.runs(r, 0)), ry.push_back(first.runs(r, 1));
    surf.points(rx, ry, RGBA{255, 255, 255}, 7.0).points(rx, ry, kInk, 4.0);
    surf.title("Scaled prediction variance: " + first.name).x_label("x1").y_label("x2");
  } else {
    const auto g = linspace(-radius, radius, 101);
    std::vector<double> v;
    for (double x : g) v.push_back(n0 * quad(inv0, expand({x}, model)));
    surf.lines(g, v, kBlue, 2.5).title("Scaled prediction variance: " + first.name).x_label("x1").y_label("SPV");
  }
  static constexpr std::array primes{2u, 3u, 5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u, 31u, 37u, 41u, 43u, 47u, 53u, 59u, 61u, 67u, 71u};
  constexpr std::size_t samples = 2000;
  auto fds = RPlot::create();
  std::vector<std::string> labels;
  std::vector<RGBA> colors;
  for (std::size_t d = 0; d < designs.size(); ++d) {
    const auto inv = design_information_inverse(designs[d].runs, model);
    const double nd = static_cast<double>(designs[d].runs.rows());
    std::vector<double> spv;
    std::vector<double> pt(k);
    for (std::size_t i = 1; i <= samples; ++i) {
      for (std::size_t c = 0; c < k; ++c) pt[c] = radius * (2 * halton(i, primes[c % primes.size()]) - 1);
      spv.push_back(nd * quad(inv, expand(pt, model)));
    }
    std::ranges::sort(spv);
    std::vector<double> frac;
    for (std::size_t i = 0; i < samples; ++i) frac.push_back((i + 0.5) / samples);
    const RGBA c = graphics::class_color(d);
    fds.lines(frac, spv, c, 2.5);
    labels.push_back(std::format("{} (N = {})", designs[d].name, designs[d].runs.rows())), colors.push_back(c);
  }
  fds.legend(labels, colors).title("Fraction of design space").x_label("Fraction of region").y_label("Scaled prediction variance");
  auto layout = RLayout::create(1, 2);
  layout.add(surf).add(fds).title("Prediction variance of the design").size(1250, 470).fit_panels();
  return layout;
}

}  // namespace datamunge::stats
