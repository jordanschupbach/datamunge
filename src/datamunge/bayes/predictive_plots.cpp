/// @file predictive_plots.cpp
/// @brief Posterior predictive checks, LOO-PIT, Pareto-k, model comparison and SBC figures.

#include <datamunge/bayes/predictive_plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <datamunge/plot/density_layers.hpp>
#include <datamunge/random/distributions.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numeric>
#include <stdexcept>

namespace datamunge::bayes {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace stats::plot_detail;

namespace {

constexpr RGBA kPale{147, 197, 253, 0.35};

RGBA with_alpha(RGBA c, double a) {
  c.alpha = a;
  return c;
}

void check_replicates(const std::vector<double>& y, const Replicates& yrep, const char* who) {
  if (y.size() < 2) throw std::invalid_argument(std::string(who) + ": need at least 2 observations");
  if (yrep.empty()) throw std::invalid_argument(std::string(who) + ": need replicated datasets");
  for (const auto& r : yrep)
    if (r.size() != y.size()) throw std::invalid_argument(std::string(who) + ": replicates must match the data length");
}

double quantile_of(std::vector<double> v, double p) {
  std::ranges::sort(v);
  const double pos = p * static_cast<double>(v.size() - 1);
  const auto i = static_cast<std::size_t>(pos);
  return i + 1 < v.size() ? v[i] + (pos - static_cast<double>(i)) * (v[i + 1] - v[i]) : v[i];
}

/// Histogram bars of values in [0, 1] as density, with a 99% band for a uniform bin count.
RPlot uniform_histogram(const std::vector<double>& u, std::size_t bins, const std::string& title, const std::string& xlab) {
  std::vector<double> counts(bins, 0.0);
  for (double v : u) counts[std::min(bins - 1, static_cast<std::size_t>(v * static_cast<double>(bins)))] += 1;
  const std::size_t n = u.size();
  const double scale = static_cast<double>(bins) / static_cast<double>(n);
  const double lo = random::binomial_quantile(0.005, n, 1.0 / static_cast<double>(bins)) * scale;
  const double hi = random::binomial_quantile(0.995, n, 1.0 / static_cast<double>(bins)) * scale;
  auto p = RPlot::create();
  p.polygon({0, 1, 1, 0}, {lo, lo, hi, hi}, with_alpha(kGrey, 0.18), true);
  double top = hi;
  for (std::size_t b = 0; b < bins; ++b) {
    const double a = static_cast<double>(b) / static_cast<double>(bins), c = static_cast<double>(b + 1) / static_cast<double>(bins);
    const double h = counts[b] * scale;
    top = std::max(top, h);
    p.polygon({a, c, c, a}, {0, 0, h, h}, with_alpha(kBlue, 0.55), true);
  }
  p.abline_h(1.0, kInk, 1.0);
  p.title(title).subtitle("black: uniform density; grey: 99% range per bin").x_label(xlab).y_label("Density")
      .x_limits(0, 1).y_limits(0, top * 1.12);
  return p;
}

/// ECDF of u minus the uniform CDF, with a simultaneous band.
RPlot ecdf_difference(const std::vector<double>& u, double alpha, const std::string& title, const std::string& xlab,
                      std::size_t* outside = nullptr) {
  const auto band = uniform_ecdf_band(u.size(), 0, alpha);
  std::vector<double> sorted = u;
  std::ranges::sort(sorted);
  std::vector<double> diff;
  std::size_t c = 0, out = 0;
  for (std::size_t k = 0; k < band.z.size(); ++k) {
    while (c < sorted.size() && sorted[c] <= band.z[k]) ++c;
    diff.push_back(static_cast<double>(c) / static_cast<double>(sorted.size()) - band.z[k]);
    out += diff.back() < band.lower[k] - 1e-12 || diff.back() > band.upper[k] + 1e-12;
  }
  if (outside) *outside = out;
  std::vector<double> px = band.z, py = band.lower;
  for (std::size_t k = band.z.size(); k-- > 0;) px.push_back(band.z[k]), py.push_back(band.upper[k]);
  auto p = RPlot::create();
  p.polygon(px, py, with_alpha(kGrey, 0.22), true);
  p.abline_h(0, kInk, 1.0);
  p.lines(band.z, diff, kBlue, 1.6);
  double lim = 0;
  for (double v : py) lim = std::max(lim, std::abs(v));
  for (double v : diff) lim = std::max(lim, std::abs(v));
  p.title(title)
      .subtitle(std::format("grey: simultaneous {:g}% band; outside at {} of {} points", 100 * (1 - alpha), out, band.z.size()))
      .x_label(xlab)
      .y_label("ECDF − uniform CDF")
      .x_limits(0, 1)
      .y_limits(-lim * 1.15, lim * 1.15);
  return p;
}

} // namespace

RPlot plot_ppc_density(const std::vector<double>& y, const Replicates& yrep, std::size_t max_draws, bool discrete) {
  check_replicates(y, yrep, "plot_ppc_density");
  auto p = RPlot::create();
  if (discrete) {
    std::map<long, double> observed;
    std::map<long, std::vector<double>> replicated;
    for (double v : y) observed[std::lround(v)] += 1.0 / static_cast<double>(y.size());
    long lo = observed.begin()->first, hi = observed.rbegin()->first;
    for (const auto& r : yrep)
      for (double v : r) lo = std::min(lo, std::lround(v)), hi = std::max(hi, std::lround(v));
    // Show the range covering the data and 99.5% of the replicated values.
    std::vector<double> all;
    for (const auto& r : yrep) all.insert(all.end(), r.begin(), r.end());
    hi = std::max(observed.rbegin()->first, std::lround(quantile_of(all, 0.995)));
    double top = 0;
    std::vector<double> mx, md, l0, l1;
    for (long v = lo; v <= hi; ++v) {
      std::vector<double> share;
      for (const auto& r : yrep) {
        double c = 0;
        for (double x : r) c += std::lround(x) == v;
        share.push_back(c / static_cast<double>(y.size()));
      }
      const double ob = observed.contains(v) ? observed[v] : 0.0;
      const double a = static_cast<double>(v) - 0.4, b = static_cast<double>(v) + 0.4;
      if (ob > 0) p.polygon({a, b, b, a}, {0, 0, ob, ob}, RGBA{191, 219, 254}, true);
      mx.push_back(static_cast<double>(v)), md.push_back(quantile_of(share, 0.5));
      l0.push_back(quantile_of(share, 0.05)), l1.push_back(quantile_of(share, 0.95));
      top = std::max({top, ob, l1.back()});
    }
    p.segments(mx, l0, mx, l1, kInk, 1.6).points(mx, md, kInk, 4.5);
    p.title("Posterior predictive check")
        .subtitle(std::format("bars: observed; points: replicated median, 90% interval ({})", yrep.size()))
        .x_label("Value")
        .y_label("Share of observations")
        .y_limits(0, top * 1.1);
    return p;
  }
  std::vector<double> all = y;
  for (const auto& r : yrep) all.insert(all.end(), r.begin(), r.end());
  const double lo = quantile_of(all, 0.002), hi = quantile_of(all, 0.998), pad = 0.05 * (hi - lo);
  const auto grid = [&] {
    std::vector<double> g(200);
    for (std::size_t i = 0; i < 200; ++i) g[i] = lo - pad + (hi - lo + 2 * pad) * static_cast<double>(i) / 199.0;
    return g;
  }();
  const std::size_t shown = std::min(max_draws, yrep.size());
  double top = 0;
  for (std::size_t k = 0; k < shown; ++k) {
    const auto& r = yrep[k * yrep.size() / std::max<std::size_t>(shown, 1)];
    const auto d = graphics::kernel_density(r, grid);
    for (double v : d) top = std::max(top, v);
    p.lines(grid, d, k == 0 ? "replicated" : "", kPale, 1.0);
  }
  const auto dy = graphics::kernel_density(y, grid);
  for (double v : dy) top = std::max(top, v);
  p.lines(grid, dy, "observed", kInk, 2.0);
  p.title("Posterior predictive check")
      .subtitle(std::format("{} of {} replicated densities", shown, yrep.size()))
      .x_label("Value")
      .y_label("Density")
      .y_limits(0, top * 1.25);
  return p;
}

RPlot plot_ppc_statistic(const std::vector<double>& y, const Replicates& yrep, const PredictiveStatistic& statistic,
                         const std::string& name) {
  check_replicates(y, yrep, "plot_ppc_statistic");
  if (!statistic) throw std::invalid_argument("plot_ppc_statistic: empty statistic");
  const double observed = statistic(y);
  std::vector<double> t;
  for (const auto& r : yrep) t.push_back(statistic(r));
  const double p_value = static_cast<double>(std::ranges::count_if(t, [&](double v) { return v >= observed; })) /
                         static_cast<double>(t.size());
  const auto [mn, mx] = std::ranges::minmax(t);
  const double lo = std::min(mn, observed), hi = std::max(mx, observed);
  auto p = RPlot::create();
  // Integer-valued statistics get one bar per value; others 30 bins.
  const bool integer = std::ranges::all_of(t, [](double v) { return v == std::round(v); }) && hi - lo <= 60;
  const std::size_t bins = integer ? static_cast<std::size_t>(hi - lo) + 1 : 30;
  const double width = integer ? 1.0 : (hi - lo > 0 ? (hi - lo) / 30 : 1.0);
  const double start = integer ? lo - 0.5 : lo;
  std::vector<double> counts(bins, 0.0);
  for (double v : t) counts[std::min(bins - 1, static_cast<std::size_t>((v - start) / width))] += 1.0 / static_cast<double>(t.size());
  double top = 0;
  for (std::size_t b = 0; b < bins; ++b) {
    const double a = start + width * static_cast<double>(b), c = a + width * (integer ? 0.8 : 1.0) + (integer ? 0.1 * width : 0.0);
    const double a2 = integer ? a + 0.1 * width : a;
    if (counts[b] > 0) p.polygon({a2, c, c, a2}, {0, 0, counts[b], counts[b]}, RGBA{147, 197, 253}, true);
    top = std::max(top, counts[b]);
  }
  p.abline_v(observed, kRed, 2.0);
  p.title(std::format("Test statistic: {}", name))
      .subtitle(std::format("observed {:g}; Pr(T(y_rep) ≥ T(y)) = {:.3f} over {} replicates", observed, p_value, t.size()))
      .x_label(name)
      .y_label("Share of replicates")
      .x_limits(start - width, start + width * static_cast<double>(bins + 1))
      .y_limits(0, top * 1.1);
  return p;
}

RPlot plot_predictive_intervals(const std::vector<double>& y, const Replicates& yrep, const std::vector<double>& x,
                                const std::string& x_label) {
  check_replicates(y, yrep, "plot_predictive_intervals");
  const std::size_t n = y.size();
  if (!x.empty() && x.size() != n) throw std::invalid_argument("plot_predictive_intervals: one x per observation");
  std::vector<double> xs(n);
  for (std::size_t i = 0; i < n; ++i) xs[i] = x.empty() ? static_cast<double>(i + 1) : x[i];
  std::vector<double> o5, o25, o75, o95, med, ox, oy, rx, ry;
  std::size_t outside = 0;
  for (std::size_t i = 0; i < n; ++i) {
    std::vector<double> v;
    for (const auto& r : yrep) v.push_back(r[i]);
    o5.push_back(quantile_of(v, 0.05)), o95.push_back(quantile_of(v, 0.95));
    o25.push_back(quantile_of(v, 0.25)), o75.push_back(quantile_of(v, 0.75)), med.push_back(quantile_of(v, 0.5));
    const bool out = y[i] < o5.back() || y[i] > o95.back();
    outside += out;
    (out ? rx : ox).push_back(xs[i]), (out ? ry : oy).push_back(y[i]);
  }
  auto p = RPlot::create();
  p.segments(xs, o5, xs, o95, RGBA{147, 197, 253}, 2.0).segments(xs, o25, xs, o75, kBlue, 4.0);
  p.points(xs, med, RGBA{255, 255, 255}, 3.0);
  p.points(ox, oy, "observed", kInk, 4.5);
  if (!rx.empty()) p.points(rx, ry, "outside 90%", kRed, 5.5);
  double lo = *std::ranges::min_element(o5), hi = *std::ranges::max_element(o95);
  for (double v : y) lo = std::min(lo, v), hi = std::max(hi, v);
  p.title("Posterior predictive intervals")
      .subtitle(std::format("{} of {} observations outside their 90% interval (red)", outside, n))
      .x_label(x_label)
      .y_label("Value")
      .y_limits(lo - 0.05 * (hi - lo), hi + 0.25 * (hi - lo));
  return p;
}

RLayout plot_loo_pit(const std::vector<double>& pit, double alpha, std::size_t bins) {
  if (pit.size() < 2) throw std::invalid_argument("plot_loo_pit: need at least 2 values");
  if (bins == 0) throw std::invalid_argument("plot_loo_pit: need at least one bin");
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("plot_loo_pit: alpha must be in (0, 1)");
  for (double v : pit)
    if (!(v >= 0 && v <= 1)) throw std::invalid_argument("plot_loo_pit: values must lie in [0, 1]");
  auto layout = RLayout::create(1, 2);
  layout.add(uniform_histogram(pit, bins, "LOO-PIT histogram", "LOO-PIT"))
      .add(ecdf_difference(pit, alpha, "LOO-PIT ECDF difference", "LOO-PIT"))
      .size(1200, 440)
      .fit_panels();
  return layout;
}

RPlot plot_pareto_k(const PsisLooResult& loo, const std::vector<double>& x, const std::string& x_label) {
  const std::size_t n = loo.pointwise.size();
  if (n == 0) throw std::invalid_argument("plot_pareto_k: no pointwise results");
  if (!x.empty() && x.size() != n) throw std::invalid_argument("plot_pareto_k: one x per observation");
  std::vector<double> gx, gy, bx, by;
  std::size_t above = 0, over_one = 0;
  double top = 1.1;
  for (std::size_t i = 0; i < n; ++i) {
    const double xi = x.empty() ? static_cast<double>(i + 1) : x[i], k = loo.pointwise[i].pareto_k;
    const bool bad = k > loo.k_threshold;
    above += bad, over_one += k > 1;
    (bad ? bx : gx).push_back(xi), (bad ? by : gy).push_back(k);
    if (std::isfinite(k)) top = std::max(top, k + 0.1);
  }
  auto p = RPlot::create();
  p.abline_h(loo.k_threshold, kRed, 1.0).abline_h(1.0, kInk, 1.0).abline_h(0, kLight, 1.0);
  p.points(gx, gy, kPoint, 4);
  if (!bx.empty()) p.points(bx, by, kRed, 5.5);
  p.title("Pareto k diagnostic")
      .subtitle(std::format("{} of {} above {:g} (red); {} above 1", above, n, loo.k_threshold, over_one))
      .x_label(x_label)
      .y_label("Pareto shape k")
      .y_limits(std::min(-0.3, [&] {
        double lo = 0;
        for (const auto& pt : loo.pointwise)
          if (std::isfinite(pt.pareto_k)) lo = std::min(lo, pt.pareto_k - 0.05);
        return lo;
      }()), top);
  return p;
}

RPlot plot_model_comparison(const std::vector<PsisLooResult>& models, const std::vector<std::string>& names) {
  if (models.size() < 2 || names.size() != models.size())
    throw std::invalid_argument("plot_model_comparison: need at least 2 models, each named");
  std::size_t best = 0;
  for (std::size_t m = 1; m < models.size(); ++m)
    if (models[m].elpd_loo > models[best].elpd_loo) best = m;
  // Rows: models in decreasing elpd, the best at the top.
  std::vector<std::size_t> order(models.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return models[a].elpd_loo < models[b].elpd_loo; });
  std::vector<double> y, elpd, lo, hi, dy, diff, dlo, dhi;
  std::vector<std::string> labels;
  for (std::size_t r = 0; r < order.size(); ++r) {
    const auto& m = models[order[r]];
    y.push_back(static_cast<double>(r));
    elpd.push_back(m.elpd_loo), lo.push_back(m.elpd_loo - m.se_elpd_loo), hi.push_back(m.elpd_loo + m.se_elpd_loo);
    labels.push_back(names[order[r]]);
    if (order[r] != best) {
      const auto c = loo_compare(models[best], m);  // elpd(m) - elpd(best)
      dy.push_back(static_cast<double>(r) - 0.22);
      diff.push_back(models[best].elpd_loo + c.elpd_diff);
      dlo.push_back(diff.back() - c.se_diff), dhi.push_back(diff.back() + c.se_diff);
    }
  }
  auto p = RPlot::create();
  p.abline_v(models[best].elpd_loo, kLight, 1.0);
  p.segments(lo, y, hi, y, kInk, 2.0).points(elpd, y, "elpd_loo ± SE", kInk, 6);
  if (!diff.empty()) p.segments(dlo, dy, dhi, dy, kRed, 2.0).points(diff, dy, "best + difference ± SE of difference", kRed, 5);
  p.y_tick_labels(labels);
  double xl = *std::ranges::min_element(lo), xh = *std::ranges::max_element(hi);
  for (double v : dlo) xl = std::min(xl, v);
  p.title("Model comparison")
      .subtitle(std::format("best: {}", names[best]))
      .x_label("Expected log predictive density (LOO)")
      .y_label("")
      .x_limits(xl - 0.05 * (xh - xl), xh + 0.05 * (xh - xl))
      .y_limits(-0.6, static_cast<double>(models.size()) + 0.4);
  return p;
}

RLayout plot_sbc(const SbcResult& result, const std::vector<std::string>& names, double alpha) {
  if (result.parameters.empty() || names.size() != result.parameters.size())
    throw std::invalid_argument("plot_sbc: need one name per parameter");
  auto layout = RLayout::create(result.parameters.size(), 2);
  const double l = static_cast<double>(result.posterior_draws);
  for (std::size_t k = 0; k < result.parameters.size(); ++k) {
    const auto& par = result.parameters[k];
    if (par.ranks.empty()) throw std::invalid_argument("plot_sbc: no ranks");
    std::vector<double> u;
    // Scaled ranks (r + 0.5) / (L + 1) lie in (0, 1) and are uniform when calibrated.
    for (std::size_t r : par.ranks) u.push_back((static_cast<double>(r) + 0.5) / (l + 1));
    const std::size_t bins = std::max<std::size_t>(1, par.histogram.size());
    auto hist = uniform_histogram(u, bins, std::format("Rank histogram: {}", names[k]), "Scaled rank");
    const double pv = par.chi_squared_p_value;
    hist.subtitle(std::format("{} fits; χ² p {}; mean scaled rank {:.3f}", par.ranks.size(),
                              pv < 0.001 ? std::string("< 0.001") : std::format("= {:.3f}", pv), par.mean_rank_fraction));
    auto ecdf = ecdf_difference(u, alpha, std::format("ECDF difference: {}", names[k]), "Scaled rank");
    layout.add(hist).add(ecdf);
  }
  layout.size(1200, 380 * static_cast<int>(result.parameters.size()) + 60).fit_panels();
  return layout;
}

} // namespace datamunge::bayes
