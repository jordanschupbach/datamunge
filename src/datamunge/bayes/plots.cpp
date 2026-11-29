/// @file plots.cpp
/// @brief MCMC diagnostic and posterior figures.

#include <datamunge/bayes/plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <datamunge/plot/density_layers.hpp>
#include <datamunge/plot/interval_layers.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::bayes {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace stats::plot_detail;

namespace {

RGBA with_alpha(RGBA c, double a) {
  c.alpha = a;
  return c;
}

RGBA chain_color(std::size_t c) { return graphics::class_color(c); }

void check_parameters(const std::vector<ChainDraws>& p, const std::vector<std::string>& names, const char* who) {
  if (p.empty() || names.size() != p.size())
    throw std::invalid_argument(std::string(who) + ": need one name per parameter");
  for (const auto& chains : p) {
    if (chains.empty() || chains[0].empty()) throw std::invalid_argument(std::string(who) + ": empty chains");
    for (const auto& c : chains)
      if (c.size() != chains[0].size()) throw std::invalid_argument(std::string(who) + ": chains differ in length");
  }
}

std::vector<double> pooled(const ChainDraws& chains) {
  std::vector<double> out;
  for (const auto& c : chains) out.insert(out.end(), c.begin(), c.end());
  return out;
}

double quantile_of(std::vector<double> v, double p) {
  std::ranges::sort(v);
  const double pos = p * static_cast<double>(v.size() - 1);
  const auto i = static_cast<std::size_t>(pos);
  return i + 1 < v.size() ? v[i] + (pos - static_cast<double>(i)) * (v[i + 1] - v[i]) : v[i];
}

std::vector<double> autocorrelation(const std::vector<double>& x, std::size_t max_lag) {
  const std::size_t n = x.size();
  const double m = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(n);
  double c0 = 0;
  for (double v : x) c0 += (v - m) * (v - m);
  std::vector<double> r(max_lag + 1, 0.0);
  if (!(c0 > 0)) return r;
  for (std::size_t k = 0; k <= max_lag; ++k) {
    double s = 0;
    for (std::size_t t = 0; t + k < n; ++t) s += (x[t] - m) * (x[t + k] - m);
    r[k] = s / c0;
  }
  return r;
}

std::vector<double> grid_between(double lo, double hi, std::size_t n) {
  std::vector<double> g(n);
  for (std::size_t i = 0; i < n; ++i) g[i] = lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1);
  return g;
}

/// Filled kernel density on [lo, hi].
void density_area(RPlot& p, const std::vector<double>& draws, double lo, double hi, RGBA color, const std::string& label,
                  double alpha) {
  const auto g = grid_between(lo, hi, 200);
  const auto d = graphics::kernel_density(draws, g);
  std::vector<double> px = g, py = d;
  px.insert(px.begin(), lo), py.insert(py.begin(), 0.0);
  px.push_back(hi), py.push_back(0.0);
  p.polygon(px, py, with_alpha(color, alpha), true);
  p.lines(g, d, label, color, 1.6);
}

std::string convergence_note(const ChainDraws& chains) {
  try {
    const auto r = rank_normalized_rhat(chains);
    const auto e = bulk_tail_effective_sample_size(chains);
    return std::format("R-hat {:.3f}, bulk ESS {:.0f}, tail ESS {:.0f}", r.maximum, e.bulk, e.tail);
  } catch (const std::invalid_argument&) {
    return "";
  }
}

} // namespace

std::vector<std::vector<double>> pool_chains(const std::vector<ChainDraws>& parameters) {
  std::vector<std::vector<double>> out;
  for (const auto& p : parameters) out.push_back(pooled(p));
  return out;
}

std::vector<int> divergent_flags(const std::vector<NUTSResult>& run) {
  std::vector<int> out;
  for (const auto& c : run) out.insert(out.end(), c.divergent.begin(), c.divergent.end());
  return out;
}

RLayout plot_trace(const std::vector<ChainDraws>& parameters, const std::vector<std::string>& names, std::size_t warmup) {
  check_parameters(parameters, names, "plot_trace");
  const std::size_t n = parameters[0][0].size();
  if (warmup + 4 > n) throw std::invalid_argument("plot_trace: warmup must leave at least 4 kept draws");
  auto layout = RLayout::create(parameters.size(), 1);
  for (std::size_t k = 0; k < parameters.size(); ++k) {
    const auto& chains = parameters[k];
    if (chains[0].size() != n) throw std::invalid_argument("plot_trace: parameters differ in chain length");
    double lo = chains[0][0], hi = lo;
    for (const auto& c : chains)
      for (double v : c) lo = std::min(lo, v), hi = std::max(hi, v);
    const double pad = 0.05 * std::max(hi - lo, 1e-12);
    const double top = hi + pad + (k == 0 ? 0.35 * (hi - lo) : 0.0);  // legend room on the first panel
    auto p = RPlot::create();
    if (warmup > 0)
      p.polygon({0.5, static_cast<double>(warmup) + 0.5, static_cast<double>(warmup) + 0.5, 0.5},
                {lo - pad, lo - pad, top, top}, with_alpha(kGrey, 0.15), true);
    for (std::size_t c = 0; c < chains.size(); ++c) {
      std::vector<double> x(n);
      for (std::size_t i = 0; i < n; ++i) x[i] = static_cast<double>(i + 1);
      const std::string label = k == 0 ? std::format("chain {}", c + 1) : "";
      p.lines(x, chains[c], label, with_alpha(chain_color(c), 0.75), 0.7);
    }
    ChainDraws kept;
    for (const auto& c : chains) kept.emplace_back(c.begin() + static_cast<std::ptrdiff_t>(warmup), c.end());
    std::string sub = convergence_note(kept);
    if (warmup > 0) sub += (sub.empty() ? "" : "; ") + std::format("shaded: {} warmup iterations", warmup);
    p.title(std::format("Trace of {}", names[k])).subtitle(sub).x_label("Iteration").y_label(names[k]);
    p.x_limits(0, static_cast<double>(n) + 1).y_limits(lo - pad, top);
    layout.add(p);
  }
  layout.size(1100, 300 * static_cast<int>(parameters.size()) + 80).fit_panels();
  return layout;
}

RLayout plot_trace(const std::vector<NUTSResult>& run, const std::vector<std::size_t>& indices,
                   const std::vector<std::string>& names, bool include_warmup) {
  if (run.empty()) throw std::invalid_argument("plot_trace: no chains");
  const std::size_t warmup = include_warmup ? run[0].warmup_samples.size() : 0;
  if (include_warmup && warmup == 0) throw std::invalid_argument("plot_trace: the chains have no warmup draws");
  std::vector<ChainDraws> parameters;
  for (std::size_t index : indices) {
    ChainDraws chains;
    for (const auto& c : run) {
      if (c.warmup_samples.size() != warmup && include_warmup)
        throw std::invalid_argument("plot_trace: chains differ in warmup length");
      std::vector<double> v;
      const auto take = [&](const std::vector<std::vector<double>>& draws) {
        for (const auto& q : draws) {
          if (index >= q.size()) throw std::invalid_argument("plot_trace: parameter index out of range");
          v.push_back(q[index]);
        }
      };
      if (include_warmup) take(c.warmup_samples);
      take(c.samples);
      chains.push_back(std::move(v));
    }
    parameters.push_back(std::move(chains));
  }
  return plot_trace(parameters, names, warmup);
}

RLayout plot_rank(const std::vector<ChainDraws>& parameters, const std::vector<std::string>& names, std::size_t bins) {
  check_parameters(parameters, names, "plot_rank");
  if (bins < 2) throw std::invalid_argument("plot_rank: need at least 2 bins");
  auto layout = RLayout::create(parameters.size(), 1);
  for (std::size_t k = 0; k < parameters.size(); ++k) {
    const auto& chains = parameters[k];
    const std::size_t m = chains.size(), n = chains[0].size(), total = m * n;
    // Average ranks of the pooled draws (1-based).
    const auto all = pooled(chains);
    std::vector<std::size_t> order(total);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, {}, [&](std::size_t i) { return all[i]; });
    std::vector<double> rank(total);
    for (std::size_t i = 0; i < total;) {
      std::size_t j = i;
      while (j + 1 < total && all[order[j + 1]] == all[order[i]]) ++j;
      for (std::size_t t = i; t <= j; ++t) rank[order[t]] = 0.5 * static_cast<double>(i + j) + 1;
      i = j + 1;
    }
    const double expected = static_cast<double>(n) / static_cast<double>(bins);
    const double lo = random::binomial_quantile(0.005, n, 1.0 / static_cast<double>(bins));
    const double hi = random::binomial_quantile(0.995, n, 1.0 / static_cast<double>(bins));
    auto p = RPlot::create();
    p.polygon({0, static_cast<double>(bins), static_cast<double>(bins), 0}, {lo, lo, hi, hi}, with_alpha(kGrey, 0.18), true);
    p.abline_h(expected, kGrey, 1.0);
    double top = hi;
    for (std::size_t c = 0; c < m; ++c) {
      std::vector<double> counts(bins, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        const auto b = std::min(bins - 1, static_cast<std::size_t>((rank[c * n + i] - 1) * static_cast<double>(bins) /
                                                                   static_cast<double>(total)));
        counts[b] += 1;
      }
      std::vector<double> x, y;
      for (std::size_t b = 0; b < bins; ++b) {
        x.push_back(static_cast<double>(b)), y.push_back(counts[b]);
        x.push_back(static_cast<double>(b + 1)), y.push_back(counts[b]);
        top = std::max(top, counts[b]);
      }
      p.lines(x, y, k == 0 ? std::format("chain {}", c + 1) : "", chain_color(c), 1.4);
    }
    p.title(std::format("Rank plot of {}", names[k]))
        .subtitle(std::format("{}grey: 99% range per bin under uniform ranks", [&] {
          const auto note = convergence_note(chains);
          return note.empty() ? std::string{} : note + "; ";
        }()))
        .x_label(std::format("Rank bin ({} draws each)", total / bins))
        .y_label("Draws per bin")
        .x_limits(0, static_cast<double>(bins))
        .y_limits(0, top * (k == 0 ? 1.45 : 1.1));
    layout.add(p);
  }
  layout.size(1000, 300 * static_cast<int>(parameters.size()) + 80).fit_panels();
  return layout;
}

RPlot plot_posterior(const std::vector<double>& draws, const std::string& name, const PosteriorPlotOptions& options) {
  if (draws.size() < 2) throw std::invalid_argument("plot_posterior: need at least 2 draws");
  if (options.bins == 0) throw std::invalid_argument("plot_posterior: need at least one bin");
  if (options.rope && !((*options.rope)[1] > (*options.rope)[0])) throw std::invalid_argument("plot_posterior: empty ROPE");
  if (!(options.mass > 0 && options.mass < 1)) throw std::invalid_argument("plot_posterior: mass must be in (0, 1)");
  for (double v : draws)
    if (!std::isfinite(v)) throw std::invalid_argument("plot_posterior: draws must be finite");
  const auto [mn, mx] = std::ranges::minmax(draws);
  const double span = std::max(mx - mn, 1e-12);
  const auto h = posterior_histogram(draws, mn, mx + 1e-9 * span, options.bins);
  auto p = RPlot::create();
  double top = 0;
  for (double d : h.density) top = std::max(top, d);
  const auto grid = grid_between(mn - 0.05 * span, mx + 0.05 * span, 200);
  const auto kde = graphics::kernel_density(draws, grid);
  for (double d : kde) top = std::max(top, d);
  for (std::size_t i = 0; i < h.centers.size(); ++i) {
    const double a = h.centers[i] - h.width / 2, b = h.centers[i] + h.width / 2;
    p.polygon({a, b, b, a}, {0, 0, h.density[i], h.density[i]}, RGBA{191, 219, 254}, true);
  }
  if (options.rope) {
    const auto [a, b] = *options.rope;
    p.polygon({a, b, b, a}, {0, 0, top * 1.05, top * 1.05}, with_alpha(kRed, 0.18), true);
  }
  p.lines(grid, kde, kBlue, 1.6);
  std::array<double, 2> iv;
  if (options.hdi) {
    iv = highest_density_interval(draws, options.mass);
  } else {
    iv = {quantile_of(draws, (1 - options.mass) / 2), quantile_of(draws, (1 + options.mass) / 2)};
  }
  const double point = options.median ? quantile_of(draws, 0.5)
                                      : std::accumulate(draws.begin(), draws.end(), 0.0) / static_cast<double>(draws.size());
  const double ybar = -0.06 * top;
  p.segments({iv[0]}, {ybar}, {iv[1]}, {ybar}, kInk, 4);
  p.points({point}, {ybar}, kInk, 7).points({point}, {ybar}, RGBA{255, 255, 255}, 3.5);
  if (!std::isnan(options.reference)) p.abline_v(options.reference, kRed, 1.4);
  std::string sub = std::format("{} {:.3g}; {:g}% {} [{:.3g}, {:.3g}]", options.median ? "median" : "mean", point,
                                100 * options.mass, options.hdi ? "HDI" : "interval", iv[0], iv[1]);
  if (options.rope) {
    const auto [a, b] = *options.rope;
    const auto inside = std::ranges::count_if(draws, [&](double v) { return v >= a && v <= b; });
    sub += std::format("; P(in ROPE [{:g}, {:g}]) = {:.3f}", a, b,
                       static_cast<double>(inside) / static_cast<double>(draws.size()));
  }
  if (!std::isnan(options.reference)) sub += std::format("; red: {:g}", options.reference);
  p.title(std::format("Posterior of {}", name)).subtitle(sub).x_label(name).y_label("Density").y_limits(-0.12 * top, top * 1.08);
  return p;
}

RPlot plot_posterior_intervals(const std::vector<std::vector<double>>& draws, const std::vector<std::string>& names,
                               bool ridgeline, double reference) {
  if (draws.empty() || names.size() != draws.size())
    throw std::invalid_argument("plot_posterior_intervals: need one name per parameter");
  for (const auto& d : draws)
    if (d.size() < 2) throw std::invalid_argument("plot_posterior_intervals: need at least 2 draws per parameter");
  const std::size_t k = draws.size();
  if (ridgeline) {
    auto p = RPlot::create();
    std::vector<std::vector<double>> rev(draws.rbegin(), draws.rend());
    std::vector<std::string> labels(names.rbegin(), names.rend());
    graphics::add_ridgeline(p, rev, labels);
    if (!std::isnan(reference)) p.abline_v(reference, kGrey, 1.0);
    p.title("Posterior densities").subtitle(std::format("{} parameters", k)).x_label("Value").y_label("");
    return p;
  }
  std::vector<double> mid, lo, hi, ilo, ihi;
  std::vector<std::string> labels;
  for (std::size_t i = k; i-- > 0;) {
    mid.push_back(quantile_of(draws[i], 0.5));
    lo.push_back(quantile_of(draws[i], 0.025)), hi.push_back(quantile_of(draws[i], 0.975));
    ilo.push_back(quantile_of(draws[i], 0.25)), ihi.push_back(quantile_of(draws[i], 0.75));
    labels.push_back(names[i]);
  }
  auto p = graphics::interval_plot(mid, lo, hi,
                                   {.labels = labels, .inner_lower = ilo, .inner_upper = ihi, .reference = reference});
  p.title("Posterior intervals").subtitle("points: medians; thick: 50%; thin: 95% equal-tailed").x_label("Value");
  return p;
}

namespace {
void check_draws(const std::vector<std::vector<double>>& draws, const std::vector<std::string>& names,
                 const std::vector<int>& divergent, const char* who) {
  if (draws.size() < 2 || names.size() != draws.size())
    throw std::invalid_argument(std::string(who) + ": need at least 2 parameters, each named");
  for (const auto& d : draws)
    if (d.size() != draws[0].size() || d.empty()) throw std::invalid_argument(std::string(who) + ": draws differ in length");
  if (!divergent.empty() && divergent.size() != draws[0].size())
    throw std::invalid_argument(std::string(who) + ": one divergence flag per draw");
}
} // namespace

RLayout plot_pairs(const std::vector<std::vector<double>>& draws, const std::vector<std::string>& names,
                   const std::vector<int>& divergent) {
  check_draws(draws, names, divergent, "plot_pairs");
  const std::size_t k = draws.size(), n = draws[0].size();
  std::vector<std::size_t> keep, bad;
  for (std::size_t i = 0; i < n; ++i) (!divergent.empty() && divergent[i] ? bad : keep).push_back(i);
  if (keep.size() > 1000) {
    std::vector<std::size_t> thin;
    for (std::size_t t = 0; t < 1000; ++t) thin.push_back(keep[t * keep.size() / 1000]);
    keep = std::move(thin);
  }
  auto layout = RLayout::create(k, k);
  for (std::size_t r = 0; r < k; ++r)
    for (std::size_t c = 0; c < k; ++c) {
      auto p = RPlot::create();
      if (r == c) {
        const auto [mn, mx] = std::ranges::minmax(draws[r]);
        const auto h = posterior_histogram(draws[r], mn, mx + 1e-9 * std::max(mx - mn, 1e-12), 30);
        for (std::size_t i = 0; i < h.centers.size(); ++i) {
          const double a = h.centers[i] - h.width / 2, b = h.centers[i] + h.width / 2;
          p.polygon({a, b, b, a}, {0, 0, h.density[i], h.density[i]}, RGBA{147, 197, 253}, true);
        }
        p.title(names[r]).y_label("");
      } else {
        p.title("").y_label("");
        std::vector<double> x, y, dx, dy;
        for (std::size_t i : keep) x.push_back(draws[c][i]), y.push_back(draws[r][i]);
        for (std::size_t i : bad) dx.push_back(draws[c][i]), dy.push_back(draws[r][i]);
        p.points(x, y, with_alpha(kGrey, 0.45), 2.2);
        if (!dx.empty()) p.points(dx, dy, kRed, 3.5);
      }
      p.x_label(r == k - 1 ? names[c] : "");
      if (c == 0 && r != 0) p.y_label(names[r]);
      layout.add(p);
    }
  const int side = static_cast<int>(std::max<std::size_t>(260, 1300 / k)) * static_cast<int>(k);
  layout.size(side, side).fit_panels();
  return layout;
}

RPlot plot_parallel(const std::vector<std::vector<double>>& draws, const std::vector<std::string>& names,
                    const std::vector<int>& divergent, bool standardize, std::size_t max_lines) {
  check_draws(draws, names, divergent, "plot_parallel");
  const std::size_t k = draws.size(), n = draws[0].size();
  std::vector<double> mean(k, 0.0), sd(k, 1.0);
  if (standardize)
    for (std::size_t j = 0; j < k; ++j) {
      mean[j] = std::accumulate(draws[j].begin(), draws[j].end(), 0.0) / static_cast<double>(n);
      double ss = 0;
      for (double v : draws[j]) ss += (v - mean[j]) * (v - mean[j]);
      sd[j] = n > 1 && ss > 0 ? std::sqrt(ss / static_cast<double>(n - 1)) : 1.0;
    }
  std::vector<std::size_t> keep, bad;
  for (std::size_t i = 0; i < n; ++i) (!divergent.empty() && divergent[i] ? bad : keep).push_back(i);
  if (max_lines > 0 && keep.size() > max_lines) {
    std::vector<std::size_t> thin;
    for (std::size_t t = 0; t < max_lines; ++t) thin.push_back(keep[t * keep.size() / max_lines]);
    keep = std::move(thin);
  }
  std::vector<double> x(k);
  for (std::size_t j = 0; j < k; ++j) x[j] = static_cast<double>(j);
  auto p = RPlot::create();
  const auto line = [&](std::size_t i, RGBA col, double w) {
    std::vector<double> y(k);
    for (std::size_t j = 0; j < k; ++j) y[j] = (draws[j][i] - mean[j]) / sd[j];
    p.lines(x, y, col, w);
  };
  for (std::size_t i : keep) line(i, with_alpha(kGrey, 0.15), 0.7);
  for (std::size_t i : bad) line(i, with_alpha(kRed, 0.7), 1.0);
  p.x_tick_labels(names);
  p.x_label("");
  p.title("Parallel coordinates")
      .subtitle(std::format("{} of {} draws divergent (red)", bad.size(), n))
      .y_label(standardize ? "Standardized value" : "Value");
  return p;
}

RLayout plot_chain_autocorrelation(const std::vector<ChainDraws>& parameters, const std::vector<std::string>& names,
                                   std::size_t max_lag) {
  check_parameters(parameters, names, "plot_chain_autocorrelation");
  auto layout = RLayout::create(parameters.size(), 1);
  for (std::size_t k = 0; k < parameters.size(); ++k) {
    const auto& chains = parameters[k];
    if (max_lag >= chains[0].size()) throw std::invalid_argument("plot_chain_autocorrelation: lag too large");
    auto p = RPlot::create();
    p.abline_h(0, kLight, 1.0);
    std::vector<double> lags(max_lag + 1);
    for (std::size_t l = 0; l <= max_lag; ++l) lags[l] = static_cast<double>(l);
    double lowest = 0;
    for (std::size_t c = 0; c < chains.size(); ++c) {
      const auto r = autocorrelation(chains[c], max_lag);
      for (double v : r) lowest = std::min(lowest, v);
      p.lines(lags, r, k == 0 ? std::format("chain {}", c + 1) : "", chain_color(c), 1.4);
    }
    double ess = std::numeric_limits<double>::quiet_NaN();
    try {
      ess = effective_sample_size(chains);
    } catch (const std::invalid_argument&) {
    }
    p.title(std::format("Autocorrelation of {}", names[k]))
        .subtitle(std::isnan(ess) ? std::string{} : std::format("ESS {:.0f} of {} draws", ess, chains.size() * chains[0].size()))
        .x_label("Lag")
        .y_label("ACF")
        .y_limits(std::min(-0.2, lowest - 0.05), k == 0 ? 1.45 : 1.05);
    layout.add(p);
  }
  layout.size(1000, 280 * static_cast<int>(parameters.size()) + 80).fit_panels();
  return layout;
}

RLayout plot_ess(const ChainDraws& chains, const std::string& name, std::size_t intervals) {
  if (intervals < 2) throw std::invalid_argument("plot_ess: need at least 2 intervals");
  check_parameters({chains}, {name}, "plot_ess");
  const std::size_t m = chains.size(), n = chains[0].size();
  if (n < 8) throw std::invalid_argument("plot_ess: need at least 8 draws per chain");
  auto local = RPlot::create(), quant = RPlot::create(), growth = RPlot::create();
  std::vector<double> lx, ly;
  for (std::size_t i = 0; i < intervals; ++i) {
    const double a = static_cast<double>(i) / static_cast<double>(intervals), b = static_cast<double>(i + 1) / static_cast<double>(intervals);
    lx.push_back(0.5 * (a + b)), ly.push_back(local_effective_sample_size(chains, a, b));
  }
  std::vector<double> qx, qy;
  for (int j = 1; j <= 19; ++j) qx.push_back(0.05 * j), qy.push_back(quantile_effective_sample_size(chains, 0.05 * j));
  std::vector<double> gx, bulk, tail;
  for (int s = 1; s <= 10; ++s) {
    const std::size_t len = n * static_cast<std::size_t>(s) / 10;
    if (len < 8) continue;
    ChainDraws head;
    for (const auto& c : chains) head.emplace_back(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(len));
    const auto e = bulk_tail_effective_sample_size(head);
    gx.push_back(static_cast<double>(len * m)), bulk.push_back(e.bulk), tail.push_back(e.tail);
  }
  double top = 400;
  for (double v : ly) top = std::max(top, v);
  for (double v : qy) top = std::max(top, v);
  local.abline_h(400, kRed, 1.0).lines(lx, ly, kBlue, 1.4).points(lx, ly, kBlue, 4);
  local.title("Local efficiency").subtitle(std::format("{} quantile intervals; red: 400", intervals))
      .x_label("Quantile").y_label("ESS").x_limits(0, 1).y_limits(0, top * 1.08);
  quant.abline_h(400, kRed, 1.0).lines(qx, qy, kBlue, 1.4).points(qx, qy, kBlue, 4);
  quant.title("Quantile efficiency").subtitle(std::format("ESS for quantiles of {}", name))
      .x_label("Quantile").y_label("ESS").x_limits(0, 1).y_limits(0, top * 1.08);
  double gtop = 400;
  for (double v : bulk) gtop = std::max(gtop, v);
  for (double v : tail) gtop = std::max(gtop, v);
  growth.abline_h(400, kRed, 1.0).lines(gx, bulk, "bulk", kBlue, 1.4).points(gx, bulk, kBlue, 4)
      .lines(gx, tail, "tail", graphics::class_color(2), 1.4).points(gx, tail, graphics::class_color(2), 4);
  growth.title("Efficiency against draws").subtitle("first k draws of every chain")
      .x_label("Total draws").y_label("ESS").y_limits(0, gtop * 1.3);
  auto layout = RLayout::create(1, 3);
  layout.add(local).add(quant).add(growth).size(1400, 430).fit_panels();
  return layout;
}

RLayout plot_convergence(const std::vector<ChainDraws>& parameters, const std::vector<std::string>& names) {
  check_parameters(parameters, names, "plot_convergence");
  const std::size_t k = parameters.size();
  std::vector<double> rhat(k), bulk(k), tail(k), y(k);
  for (std::size_t i = 0; i < k; ++i) {
    rhat[i] = rank_normalized_rhat(parameters[i]).maximum;
    const auto e = bulk_tail_effective_sample_size(parameters[i]);
    bulk[i] = e.bulk, tail[i] = e.tail;
    y[i] = static_cast<double>(k - 1 - i);
  }
  std::vector<std::string> labels(names.rbegin(), names.rend());
  const auto worst_rhat = *std::ranges::max_element(rhat);
  const auto worst_ess = std::min(*std::ranges::min_element(bulk), *std::ranges::min_element(tail));
  auto r = RPlot::create();
  r.abline_v(1.01, kRed, 1.0);
  std::vector<RGBA> rc;
  for (double v : rhat) rc.push_back(v > 1.01 ? kRed : kBlue);
  r.points_colored(rhat, y, rc, 6);
  r.y_tick_labels(labels);
  r.y_label("");
  r.title("Rank-normalized R-hat")
      .subtitle(std::format("largest {:.3f}; {} above 1.01 (red line)", worst_rhat,
                            std::ranges::count_if(rhat, [](double v) { return v > 1.01; })))
      .x_label("R-hat")
      .x_limits(std::min(0.995, *std::ranges::min_element(rhat) - 0.002), std::max(1.02, worst_rhat * 1.005))
      .y_limits(-0.6, static_cast<double>(k) - 0.4);
  auto e = RPlot::create();
  e.abline_v(400, kRed, 1.0);
  e.points(bulk, y, "bulk", kBlue, 6).points(tail, y, "tail", graphics::class_color(2), 6);
  e.y_tick_labels(labels);
  e.y_label("");
  double hi = 400;
  for (double v : bulk) hi = std::max(hi, v);
  for (double v : tail) hi = std::max(hi, v);
  e.title("Effective sample size")
      .subtitle(std::format("smallest {:.0f}; red line: 400", worst_ess))
      .x_label("ESS")
      .x_limits(0, hi * 1.08)
      .y_limits(-0.6, static_cast<double>(k) - 0.4 + 0.12 * static_cast<double>(k) + 0.6);
  auto layout = RLayout::create(1, 2);
  layout.add(r).add(e).size(1200, std::max(360, 34 * static_cast<int>(k) + 200)).fit_panels();
  return layout;
}

RPlot plot_energy(const std::vector<NUTSResult>& run) {
  if (run.empty()) throw std::invalid_argument("plot_energy: no chains");
  std::vector<double> marginal, transition;
  std::string bfmi;
  for (std::size_t c = 0; c < run.size(); ++c) {
    const auto& e = run[c].energy;
    if (e.size() < 4) throw std::invalid_argument("plot_energy: need at least 4 energies per chain");
    const double m = std::accumulate(e.begin(), e.end(), 0.0) / static_cast<double>(e.size());
    for (double v : e) marginal.push_back(v - m);
    std::vector<double> d;
    for (std::size_t i = 1; i < e.size(); ++i) d.push_back(e[i] - e[i - 1]);
    const double dm = std::accumulate(d.begin(), d.end(), 0.0) / static_cast<double>(d.size());
    for (double v : d) transition.push_back(v - dm);
    bfmi += std::format("{}{:.2f}", c ? ", " : "", energy_bfmi(e));
  }
  const double lo = std::min(quantile_of(marginal, 0.001), quantile_of(transition, 0.001));
  const double hi = std::max(quantile_of(marginal, 0.999), quantile_of(transition, 0.999));
  auto p = RPlot::create();
  density_area(p, marginal, lo, hi, kBlue, "marginal energy E − mean", 0.25);
  density_area(p, transition, lo, hi, kRed, "energy transition ΔE", 0.25);
  double top = 0;
  for (const auto& s : p.series())
    for (double v : s.y) top = std::max(top, v);
  p.title("Energy")
      .subtitle(std::format("E-BFMI by chain: {} (below 0.3 is a warning)", bfmi))
      .x_label("Energy (centred)")
      .y_label("Density")
      .x_limits(lo, hi)
      .y_limits(0, top * 1.3);
  return p;
}

RLayout plot_sampler_parameters(const std::vector<NUTSResult>& run, double target_accept) {
  if (run.empty()) throw std::invalid_argument("plot_sampler_parameters: no chains");
  auto step = RPlot::create(), depth = RPlot::create(), accept = RPlot::create();
  const std::size_t warm = run[0].warmup_step_size.size();
  double total = 0, step_lo = std::numeric_limits<double>::infinity(), step_hi = -step_lo;
  std::size_t divergences = 0;
  for (const auto& c : run) {
    if (c.tree_depth.size() != c.samples.size() || c.accept_stat.size() != c.samples.size() ||
        c.divergent.size() != c.samples.size())
      throw std::invalid_argument("plot_sampler_parameters: chains lack per-draw diagnostics");
    total = std::max(total, static_cast<double>(c.warmup_step_size.size() + c.samples.size()));
    for (double v : c.warmup_step_size) step_lo = std::min(step_lo, v), step_hi = std::max(step_hi, v);
    step_lo = std::min(step_lo, c.final_step_size), step_hi = std::max(step_hi, c.final_step_size);
  }
  const double llo = std::log10(step_lo), lhi = std::log10(step_hi);
  if (warm > 0) {
    const double w = static_cast<double>(warm) + 0.5;
    step.polygon({0.5, w, w, 0.5}, {llo - 0.1, llo - 0.1, lhi + 0.1, lhi + 0.1}, with_alpha(kGrey, 0.15), true);
  }
  for (std::size_t c = 0; c < run.size(); ++c) {
    const auto& r = run[c];
    const RGBA col = with_alpha(chain_color(c), 0.7);
    const std::string label = std::format("chain {}", c + 1);
    std::vector<double> x, ls, td, ac, dx, dd, da;
    std::size_t it = 0;
    for (std::size_t i = 0; i < r.warmup_step_size.size(); ++i, ++it) {
      x.push_back(static_cast<double>(it + 1)), ls.push_back(std::log10(r.warmup_step_size[i]));
      td.push_back(i < r.warmup_tree_depth.size() ? r.warmup_tree_depth[i] : kNaN);
      ac.push_back(i < r.warmup_accept_stat.size() ? r.warmup_accept_stat[i] : kNaN);
    }
    for (std::size_t i = 0; i < r.samples.size(); ++i, ++it) {
      x.push_back(static_cast<double>(it + 1)), ls.push_back(std::log10(r.final_step_size));
      td.push_back(r.tree_depth[i]), ac.push_back(r.accept_stat[i]);
      if (r.divergent[i]) dx.push_back(static_cast<double>(it + 1)), dd.push_back(r.tree_depth[i]), da.push_back(r.accept_stat[i]);
    }
    divergences += dx.size();
    step.lines(x, ls, label, col, 1.0);
    depth.lines(x, td, with_alpha(chain_color(c), 0.35), 0.6);
    accept.lines(x, ac, with_alpha(chain_color(c), 0.35), 0.5);
    if (!dx.empty()) depth.points(dx, dd, kRed, 3.5), accept.points(dx, da, kRed, 3.5);
  }
  if (warm > 0)
    for (auto* p : {&depth, &accept}) {
      const double w = static_cast<double>(warm) + 0.5;
      const double top = p == &depth ? 12.0 : 1.05;
      p->polygon({0.5, w, w, 0.5}, {-0.05, -0.05, top, top}, with_alpha(kGrey, 0.15), true);
    }
  if (!std::isnan(target_accept)) accept.abline_h(target_accept, kInk, 1.0);
  step.title("Step size").subtitle(std::format("log10 scale; final {}", [&] {
    std::string s;
    for (std::size_t c = 0; c < run.size(); ++c) s += std::format("{}{:.3g}", c ? ", " : "", run[c].final_step_size);
    return s;
  }()))
      .x_label("Iteration").y_label("log10 step size").x_limits(0, total + 1)
      .y_limits(llo - 0.1, lhi + 0.1 + 0.45 * (lhi - llo + 0.2));
  double dmax = 1;
  for (const auto& c : run) {
    for (int v : c.tree_depth) dmax = std::max(dmax, static_cast<double>(v));
    for (int v : c.warmup_tree_depth) dmax = std::max(dmax, static_cast<double>(v));
  }
  depth.title("Tree depth").subtitle(std::format("red: {} divergent iterations{}", divergences,
                                                warm > 0 ? "; shaded: warmup" : ""))
      .x_label("Iteration").y_label("Depth").x_limits(0, total + 1).y_limits(-0.05, dmax + 0.5);
  accept.title("Acceptance statistic")
      .subtitle(std::isnan(target_accept) ? std::string{} : std::format("black: adaptation target {:g}", target_accept))
      .x_label("Iteration").y_label("Acceptance").x_limits(0, total + 1).y_limits(-0.05, 1.05);
  auto layout = RLayout::create(3, 1);
  layout.add(step).add(depth).add(accept).size(1100, 900).fit_panels();
  return layout;
}

RLayout plot_prior_posterior(const std::vector<std::vector<double>>& prior,
                             const std::vector<std::vector<double>>& posterior, const std::vector<std::string>& names) {
  if (prior.empty() || prior.size() != posterior.size() || names.size() != prior.size())
    throw std::invalid_argument("plot_prior_posterior: need prior and posterior draws and a name per parameter");
  auto layout = RLayout::create(1, prior.size());
  for (std::size_t k = 0; k < prior.size(); ++k) {
    if (prior[k].size() < 2 || posterior[k].size() < 2)
      throw std::invalid_argument("plot_prior_posterior: need at least 2 draws of each");
    const double lo = std::min(quantile_of(prior[k], 0.1), quantile_of(posterior[k], 0.005));
    const double hi = std::max(quantile_of(prior[k], 0.9), quantile_of(posterior[k], 0.995));
    std::vector<double> pr;
    for (double v : prior[k])
      if (v >= lo && v <= hi) pr.push_back(v);
    auto p = RPlot::create();
    // Prior density rescaled for the truncation, so it integrates to the prior mass in view.
    const auto g = grid_between(lo, hi, 200);
    auto dp = graphics::kernel_density(pr, g);
    const double kept = static_cast<double>(pr.size()) / static_cast<double>(prior[k].size());
    for (double& v : dp) v *= kept;
    std::vector<double> px = g, py = dp;
    px.insert(px.begin(), lo), py.insert(py.begin(), 0.0), px.push_back(hi), py.push_back(0.0);
    p.polygon(px, py, with_alpha(kGrey, 0.3), true);
    p.lines(g, dp, k == 0 ? "prior" : "", kGrey, 1.4);
    const auto dq = graphics::kernel_density(posterior[k], g);
    std::vector<double> qx = g, qy = dq;
    qx.insert(qx.begin(), lo), qy.insert(qy.begin(), 0.0), qx.push_back(hi), qy.push_back(0.0);
    p.polygon(qx, qy, with_alpha(kBlue, 0.25), true);
    p.lines(g, dq, k == 0 ? "posterior" : "", kBlue, 1.6);
    double top = 0;
    for (double v : dp) top = std::max(top, v);
    for (double v : dq) top = std::max(top, v);
    const auto iqr = [](const std::vector<double>& v) { return quantile_of(v, 0.75) - quantile_of(v, 0.25); };
    p.title(names[k])
        .subtitle(std::format("posterior IQR / prior IQR = {:.2f}", iqr(posterior[k]) / iqr(prior[k])))
        .x_label(names[k])
        .y_label(k == 0 ? "Density" : "")
        .x_limits(lo, hi)
        .y_limits(0, top * (k == 0 ? 1.35 : 1.08));
    layout.add(p);
  }
  layout.size(std::max(500, 360 * static_cast<int>(prior.size())), 420).fit_panels();
  return layout;
}

} // namespace datamunge::bayes
