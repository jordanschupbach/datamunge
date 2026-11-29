/// @file inference_plots.cpp
/// @brief Variational, SMC, importance-weight and grid-posterior diagnostic figures.

#include <datamunge/bayes/inference_plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <datamunge/bayes/psis_loo.hpp>
#include <datamunge/plot/density_layers.hpp>
#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <numeric>
#include <set>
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

double sd_of(const std::vector<double>& v) {
  const double m = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  double q = 0;
  for (double x : v) q += (x - m) * (x - m);
  return std::sqrt(q / static_cast<double>(v.size() - 1));
}

double quantile_of(std::vector<double> v, double p) {
  std::ranges::sort(v);
  const double pos = p * static_cast<double>(v.size() - 1);
  const auto i = static_cast<std::size_t>(pos);
  return i + 1 < v.size() ? v[i] + (pos - static_cast<double>(i)) * (v[i + 1] - v[i]) : v[i];
}

/// Density threshold whose superlevel set has the given mass, for cell densities with equal cell
/// size `cell` (mass of a cell = density × cell).
double hdr_threshold(std::vector<double> density, double cell, double mass) {
  std::ranges::sort(density, std::greater<>());
  double total = 0;
  for (double d : density) total += d * cell;
  double acc = 0;
  for (double d : density) {
    acc += d * cell;
    if (acc >= mass * total) return d;
  }
  return density.back();
}

/// Index range [first, last] of the cells that hold the central `mass` of a marginal, widened by
/// a quarter of its width on each side and clamped to the grid.
std::pair<std::size_t, std::size_t> central_cells(const std::vector<double>& f, double mass) {
  const double total = std::accumulate(f.begin(), f.end(), 0.0);
  double acc = 0;
  std::size_t first = 0, last = f.size() - 1;
  bool found = false;
  for (std::size_t i = 0; i < f.size(); ++i) {
    acc += f[i];
    if (!found && acc > (1 - mass) / 2 * total) first = i, found = true;
    if (acc >= (1 + mass) / 2 * total) {
      last = i;
      break;
    }
  }
  const std::size_t pad = std::max<std::size_t>(2, (last - first) / 4);
  return {first > pad ? first - pad : 0, std::min(f.size() - 1, last + pad)};
}

} // namespace

RLayout plot_variational(const AdviResult& fit, const std::vector<std::string>& names,
                         const std::vector<std::vector<double>>& reference, std::size_t eval_every) {
  if (fit.draws.size() < 2) throw std::invalid_argument("plot_variational: need at least 2 draws");
  const std::size_t d = fit.draws[0].size();
  if (names.size() != d) throw std::invalid_argument("plot_variational: one name per parameter");
  for (const auto& r : reference)
    if (r.size() != d) throw std::invalid_argument("plot_variational: reference rows must have one value per parameter");
  const std::size_t panels = d + 1, cols = grid_cols(panels), rows = (panels + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  // ELBO trace.
  auto trace = RPlot::create();
  if (!fit.elbo_history.empty()) {
    std::vector<double> it, e = fit.elbo_history;
    for (std::size_t k = 0; k < e.size(); ++k) it.push_back(static_cast<double>((k + 1) * eval_every));
    trace.lines(it, e, kBlue, 1.6).points(it, e, kBlue, 3.5);
    const auto [lo, hi] = std::ranges::minmax(e);
    const double pad = std::max(1e-9, 0.15 * (hi - lo));
    trace.y_limits(lo - pad, hi + pad);
  }
  trace.title("ELBO trace")
      .subtitle(std::format("{} iterations; {}; final ELBO {:.4g}", fit.iterations,
                            fit.converged ? "converged" : "tolerance not met", fit.elbo))
      .x_label("Iteration")
      .y_label("ELBO estimate");
  layout.add(trace);
  for (std::size_t j = 0; j < d; ++j) {
    std::vector<double> v, r;
    for (const auto& row : fit.draws) v.push_back(row[j]);
    for (const auto& row : reference) r.push_back(row[j]);
    std::vector<double> all = v;
    all.insert(all.end(), r.begin(), r.end());
    const double lo = quantile_of(all, 0.001), hi = quantile_of(all, 0.999), pad = 0.05 * (hi - lo);
    const auto grid = linspace(lo - pad, hi + pad, 200);
    auto p = RPlot::create();
    double top = 0;
    if (!r.empty()) {
      const auto dr = graphics::kernel_density(r, grid);
      top = std::max(top, *std::ranges::max_element(dr));
      p.lines(grid, dr, "reference", kInk, 2.0);
    }
    const auto dv = graphics::kernel_density(v, grid);
    top = std::max(top, *std::ranges::max_element(dv));
    p.lines(grid, dv, "variational", kRed, 2.0);
    const std::string sub = r.empty() ? std::format("variational mean {:.3g}, SD {:.3g}",
                                                    std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size()), sd_of(v))
                                      : std::format("SD ratio (variational / reference) {:.2f}", sd_of(v) / sd_of(r));
    p.title(names[j]).subtitle(sub).x_label(names[j]).y_label("Density").y_limits(0, top * 1.3);
    layout.add(p);
  }
  layout.size(static_cast<int>(420 * cols), static_cast<int>(380 * rows + 40)).fit_panels();
  return layout;
}

RLayout plot_smc(const SmcResult& result, double resample_threshold) {
  if (result.stages.empty()) throw std::invalid_argument("plot_smc: no stages");
  const std::size_t n = result.particles.size();
  if (n == 0) throw std::invalid_argument("plot_smc: no particles");
  const std::size_t s = result.stages.size();
  std::vector<double> stage(s), phi(s), ess(s), acc(s), scale(s), rx, ry;
  for (std::size_t k = 0; k < s; ++k) {
    const auto& st = result.stages[k];
    stage[k] = static_cast<double>(k + 1);
    phi[k] = std::log10(std::max(st.temperature, 1e-300));
    ess[k] = st.ess / static_cast<double>(n);
    acc[k] = st.acceptance_rate, scale[k] = st.scale;
    if (st.resampled) rx.push_back(stage[k]), ry.push_back(ess[k]);
  }
  const double xmax = static_cast<double>(s) + 0.5;
  auto temp = RPlot::create();
  temp.lines(stage, phi, kBlue, 1.6).points(stage, phi, kBlue, 4);
  temp.title("Tempering schedule")
      .subtitle(std::format("{} stages; log evidence {:.3f}", s, result.log_evidence))
      .x_label("Stage")
      .y_label("log10 inverse temperature")
      .x_limits(0.5, xmax);
  auto essp = RPlot::create();
  essp.abline_h(resample_threshold, kRed, 1.0);
  essp.lines(stage, ess, kBlue, 1.6).points(stage, ess, kBlue, 3.5);
  if (!rx.empty()) essp.points(rx, ry, "resampled", kRed, 5.5);
  essp.title("Effective sample size")
      .subtitle(std::format("ESS / N after reweighting; resampled at {} of {} stages", rx.size(), s))
      .x_label("Stage")
      .y_label("ESS / N")
      .x_limits(0.5, xmax)
      .y_limits(0, 1.2);
  auto move = RPlot::create();
  const double smax = std::max(1.0, *std::ranges::max_element(scale));
  std::vector<double> scaled;
  for (double v : scale) scaled.push_back(v / smax);
  move.lines(stage, acc, "acceptance rate", kBlue, 1.6).points(stage, acc, kBlue, 3.5);
  move.lines(stage, scaled, std::format("proposal scale / {:.2g}", smax), kGrey, 1.4);
  move.title("Move step")
      .subtitle(std::format("mean acceptance {:.2f}", std::accumulate(acc.begin(), acc.end(), 0.0) / static_cast<double>(s)))
      .x_label("Stage")
      .y_label("Rate")
      .x_limits(0.5, xmax)
      .y_limits(0, 1.3);
  // Genealogy: ancestry of the final particles, traced back stage by stage.
  std::vector<std::vector<std::size_t>> parent(s);
  for (std::size_t k = 0; k < s; ++k) {
    parent[k] = result.stages[k].ancestors;
    if (parent[k].size() != n) {
      parent[k].resize(n);
      std::iota(parent[k].begin(), parent[k].end(), std::size_t{0});
    }
  }
  std::vector<std::vector<char>> alive(s + 1, std::vector<char>(n, 0));
  std::ranges::fill(alive[s], 1);
  for (std::size_t k = s; k-- > 0;)
    for (std::size_t i = 0; i < n; ++i)
      if (alive[k + 1][i]) alive[k][parent[k][i]] = 1;
  const std::size_t step = std::max<std::size_t>(1, n / 120);
  std::vector<double> gx0, gy0, gx1, gy1, bx0, by0, bx1, by1;
  for (std::size_t k = 0; k < s; ++k) {
    const auto live_count = static_cast<std::size_t>(std::ranges::count(alive[k + 1], 1));
    for (std::size_t i = 0; i < n; ++i) {
      const bool live = alive[k + 1][i] != 0;
      const bool thin_ok = i % step == 0;
      if (live && (live_count <= 150 || thin_ok)) {
        bx0.push_back(static_cast<double>(k)), by0.push_back(static_cast<double>(parent[k][i]));
        bx1.push_back(static_cast<double>(k + 1)), by1.push_back(static_cast<double>(i));
      } else if (thin_ok) {
        gx0.push_back(static_cast<double>(k)), gy0.push_back(static_cast<double>(parent[k][i]));
        gx1.push_back(static_cast<double>(k + 1)), gy1.push_back(static_cast<double>(i));
      }
    }
  }
  const auto roots = std::ranges::count(alive[0], 1);
  auto gen = RPlot::create();
  if (!gx0.empty()) gen.segments(gx0, gy0, gx1, gy1, with_alpha(kGrey, 0.35), 0.6);
  if (!bx0.empty()) gen.segments(bx0, by0, bx1, by1, with_alpha(kBlue, 0.8), 0.9);
  gen.title("Particle genealogy")
      .subtitle(std::format("final particles descend from {} of {} initial particles", roots, n))
      .x_label("Stage (0: prior draws)")
      .y_label("Particle index")
      .x_limits(-0.3, static_cast<double>(s) + 0.3)
      .y_limits(-0.02 * static_cast<double>(n), 1.02 * static_cast<double>(n));
  auto layout = RLayout::create(2, 2);
  layout.add(temp).add(essp).add(move).add(gen).size(1200, 860).fit_panels();
  return layout;
}

RLayout plot_importance_weights(const std::vector<double>& log_ratios, double relative_efficiency) {
  if (log_ratios.size() < 25) throw std::invalid_argument("plot_importance_weights: need at least 25 ratios");
  const auto smoothed = pareto_smoothed_importance_sampling(log_ratios, relative_efficiency);
  const std::size_t s = log_ratios.size();
  const double top = *std::ranges::max_element(log_ratios);
  std::vector<double> rel(s), idx(s), w(s);
  double sum = 0;
  for (std::size_t i = 0; i < s; ++i) rel[i] = std::exp(log_ratios[i] - top), sum += rel[i];
  double ss = 0;
  for (std::size_t i = 0; i < s; ++i) w[i] = rel[i] / sum, ss += w[i] * w[i], idx[i] = static_cast<double>(i + 1);
  const double raw_ess = relative_efficiency / ss;
  auto left = RPlot::create();
  left.abline_h(1.0 / static_cast<double>(s), kInk, 1.0);
  left.points(idx, w, kPoint, 3.0);
  left.title("Normalised importance weights")
      .subtitle(std::format("ESS {:.0f} raw, {:.0f} after Pareto smoothing, of {} draws; black: 1 / S", raw_ess,
                            smoothed.effective_sample_size, s))
      .x_label("Draw")
      .y_label("Weight")
      .y_limits(0, *std::ranges::max_element(w) * 1.15);
  auto right = RPlot::create();
  const std::size_t m = smoothed.tail_length;
  if (m > 0 && std::isfinite(smoothed.pareto_sigma)) {
    std::vector<double> sorted = rel;
    std::ranges::sort(sorted);
    std::vector<double> rank, emp, fitted;
    const double k = smoothed.pareto_k;
    for (std::size_t j = 0; j < m; ++j) {
      const double p = (static_cast<double>(j) + 0.5) / static_cast<double>(m);
      const double q = smoothed.pareto_sigma * std::expm1(-k * std::log1p(-p)) / k;
      rank.push_back(static_cast<double>(j + 1));
      emp.push_back(std::log10(sorted[s - m + j]));
      fitted.push_back(std::log10(smoothed.tail_cutoff + q));
    }
    right.points(rank, emp, "largest raw weights", kPoint, 4.0).lines(rank, fitted, "fitted Pareto quantiles", kRed, 2.0);
    const double lo = std::min(*std::ranges::min_element(emp), *std::ranges::min_element(fitted));
    const double hi = std::max(*std::ranges::max_element(emp), *std::ranges::max_element(fitted));
    right.y_limits(lo - 0.05 * (hi - lo + 0.1), hi + 0.3 * (hi - lo + 0.1));
  }
  right.title("Pareto tail fit")
      .subtitle(std::format("largest {} weights; k = {:.2f} (reliable below {:.2f})", m, smoothed.pareto_k,
                            pareto_k_threshold(s)))
      .x_label("Rank within the tail")
      .y_label("log10 weight / largest weight");
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right).size(1200, 440).fit_panels();
  return layout;
}

RLayout plot_grid_posterior(const GridPosterior& posterior, const std::vector<std::string>& names, double mass) {
  const std::size_t d = posterior.marginal_grid.size();
  if (d == 0 || names.size() != d || posterior.marginal_density.size() != d)
    throw std::invalid_argument("plot_grid_posterior: one name per coordinate");
  if (!(mass > 0 && mass < 1)) throw std::invalid_argument("plot_grid_posterior: mass must be in (0, 1)");
  const bool joint = d >= 2 && !posterior.joint_density.empty();
  const std::size_t panels = d + (joint ? 1 : 0), cols = grid_cols(panels), rows = (panels + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t j = 0; j < d; ++j) {
    const auto& g = posterior.marginal_grid[j];
    const auto& f = posterior.marginal_density[j];
    if (g.size() < 2 || f.size() != g.size()) throw std::invalid_argument("plot_grid_posterior: malformed marginal");
    const double h = g[1] - g[0];
    const double cut = hdr_threshold(f, h, mass);
    auto p = RPlot::create();
    std::size_t pieces = 0;
    bool open = false;
    for (std::size_t i = 0; i < g.size(); ++i) {
      if (f[i] >= cut) {
        const double a = g[i] - h / 2, b = g[i] + h / 2;
        p.polygon({a, b, b, a}, {0, 0, f[i], f[i]}, RGBA{191, 219, 254}, true);
        if (!open) ++pieces;
        open = true;
      } else {
        open = false;
      }
    }
    const auto [c0, c1] = central_cells(f, 0.999);
    p.lines(std::vector<double>(g.begin() + static_cast<std::ptrdiff_t>(c0), g.begin() + static_cast<std::ptrdiff_t>(c1) + 1),
            std::vector<double>(f.begin() + static_cast<std::ptrdiff_t>(c0), f.begin() + static_cast<std::ptrdiff_t>(c1) + 1), kBlue, 2.0);
    p.x_limits(g[c0] - h / 2, g[c1] + h / 2);
    p.title(names[j])
        .subtitle(std::format("mean {:.3g}, SD {:.3g}; {:g}% HDR (shaded) in {} piece{}", posterior.mean.size() > j ? posterior.mean[j] : kNaN,
                              posterior.sd.size() > j ? posterior.sd[j] : kNaN, 100 * mass, pieces, pieces == 1 ? "" : "s"))
        .x_label(names[j])
        .y_label("Marginal density")
        .y_limits(0, *std::ranges::max_element(f) * 1.15);
    layout.add(p);
  }
  if (joint) {
    const auto& x = posterior.marginal_grid[0];
    const auto& y = posterior.marginal_grid[1];
    const double cell = (x[1] - x[0]) * (y[1] - y[0]);
    std::vector<double> flat;
    for (const auto& row : posterior.joint_density) flat.insert(flat.end(), row.begin(), row.end());
    const double peak = *std::ranges::max_element(flat);
    std::vector<double> levels;
    for (double m : {0.95, 0.8, 0.5}) levels.push_back(hdr_threshold(flat, cell, m));
    levels.insert(levels.begin(), 0.0);
    levels.push_back(peak * 1.0001);
    std::vector<double> uniq;
    for (double v : levels)
      if (uniq.empty() || v > uniq.back()) uniq.push_back(v);
    const auto [i0, i1] = central_cells(posterior.marginal_density[0], 0.999);
    const auto [j0, j1] = central_cells(posterior.marginal_density[1], 0.999);
    const std::vector<double> cx(x.begin() + static_cast<std::ptrdiff_t>(i0), x.begin() + static_cast<std::ptrdiff_t>(i1) + 1);
    const std::vector<double> cy(y.begin() + static_cast<std::ptrdiff_t>(j0), y.begin() + static_cast<std::ptrdiff_t>(j1) + 1);
    std::vector<std::vector<double>> cz;
    for (std::size_t i = i0; i <= i1; ++i)
      cz.emplace_back(posterior.joint_density[i].begin() + static_cast<std::ptrdiff_t>(j0),
                      posterior.joint_density[i].begin() + static_cast<std::ptrdiff_t>(j1) + 1);
    auto p = RPlot::create();
    graphics::add_filled_contours(
        p, cx, cy, cz,
        {.levels = uniq,
         .scale = graphics::ColorScale::sequential(0, peak, {{255, 255, 255}, {191, 219, 254}, {96, 165, 250}, {29, 78, 216}}),
         .draw_lines = true});
    if (posterior.mean.size() >= 2) p.points({posterior.mean[0]}, {posterior.mean[1]}, "posterior mean", kRed, 6);
    p.title(std::format("{} and {}", names[0], names[1]))
        .subtitle(std::format("50%, 80% and 95% HDRs; mass in outer cells {:.2g}", posterior.edge_mass))
        .x_label(names[0])
        .y_label(names[1]);
    layout.add(p);
  }
  layout.size(static_cast<int>(420 * cols), static_cast<int>(380 * rows + 40)).fit_panels();
  return layout;
}

RLayout plot_inla(const INLAResult& result, const std::vector<std::string>& theta_names,
                  const std::vector<std::size_t>& latent, const std::vector<std::string>& latent_names, double level) {
  const std::size_t d = result.theta_dim, k = result.theta_grid_weights.size();
  if (d == 0 || k == 0 || result.theta_grid.size() != k * d) throw std::invalid_argument("plot_inla: no integration points");
  if (theta_names.size() != d) throw std::invalid_argument("plot_inla: one name per hyperparameter");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("plot_inla: level must be in (0, 1)");
  if (result.conditional_means.size() != k || result.conditional_covariances.size() != k)
    throw std::invalid_argument("plot_inla: conditional fits missing");
  const std::size_t p = result.conditional_means[0].size();
  std::vector<std::size_t> idx = latent;
  if (idx.empty()) {
    idx.resize(p);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
  }
  for (auto j : idx)
    if (j >= p) throw std::invalid_argument("plot_inla: latent index out of range");
  if (!latent_names.empty() && latent_names.size() != idx.size())
    throw std::invalid_argument("plot_inla: one name per shown latent coordinate");
  const auto& w = result.theta_grid_weights;
  const auto theta = [&](std::size_t point, std::size_t dim) { return result.theta_grid[point * d + dim]; };
  const std::size_t panels = d + 2, cols = grid_cols(panels), rows = (panels + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  // Hyperparameter marginals.
  for (std::size_t m = 0; m < d; ++m) {
    auto pl = RPlot::create();
    std::vector<double> x, y;
    if (d == 1) {
      std::vector<std::size_t> order(k);
      std::iota(order.begin(), order.end(), std::size_t{0});
      std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return theta(a, 0) < theta(b, 0); });
      for (auto i : order) {
        const double vol = result.theta_grid_cell_volumes.size() == k ? result.theta_grid_cell_volumes[i] : result.grid_cell_volume;
        x.push_back(theta(i, 0)), y.push_back(w[i] / vol);
      }
      pl.lines(x, y, kBlue, 2.0).points(x, y, kBlue, 4);
    } else {
      double lo = theta(0, m), hi = lo;
      for (std::size_t i = 0; i < k; ++i) lo = std::min(lo, theta(i, m)), hi = std::max(hi, theta(i, m));
      const std::size_t bins = 20;
      const double width = hi > lo ? (hi - lo) / bins : 1.0;
      std::vector<double> mass(bins, 0.0);
      for (std::size_t i = 0; i < k; ++i)
        mass[std::min(bins - 1, static_cast<std::size_t>((theta(i, m) - lo) / width))] += w[i];
      for (std::size_t b = 0; b < bins; ++b) {
        const double a = lo + width * static_cast<double>(b), c = a + width, h = mass[b] / width;
        if (h > 0) pl.polygon({a, c, c, a}, {0, 0, h, h}, with_alpha(kBlue, 0.55), true);
        y.push_back(h);
      }
    }
    const double mean = result.theta_mean.size() > m ? result.theta_mean[m] : kNaN;
    const double sd = result.theta_sd.size() > m ? result.theta_sd[m] : kNaN;
    pl.title(std::format("Hyperparameter {}", theta_names[m]))
        .subtitle(std::format("mean {:.3g}, SD {:.3g}; {} integration points", mean, sd, k))
        .x_label(theta_names[m])
        .y_label("Posterior density")
        .y_limits(0, *std::ranges::max_element(y) * 1.15);
    layout.add(pl);
  }
  // Integration points.
  auto pts = RPlot::create();
  const double wmax = *std::ranges::max_element(w);
  if (d == 1) {
    std::vector<double> x, y;
    const double top = result.theta_log_posterior.size() == k ? *std::ranges::max_element(result.theta_log_posterior) : 0.0;
    for (std::size_t i = 0; i < k; ++i)
      x.push_back(theta(i, 0)), y.push_back(result.theta_log_posterior.size() == k ? result.theta_log_posterior[i] - top : kNaN);
    pts.points(x, y, kInk, 4.5);
    pts.title("Integration points")
        .subtitle(std::format("{} retained, {} skipped; largest weight {:.3f}; edge mass {:.2g}", k, result.grid_skipped_points,
                              wmax, result.grid_edge_mass))
        .x_label(theta_names[0])
        .y_label("log posterior − maximum");
  } else {
    std::vector<double> x, y;
    std::vector<RGBA> colors;
    for (std::size_t i = 0; i < k; ++i) {
      x.push_back(theta(i, 0)), y.push_back(theta(i, 1));
      colors.push_back(with_alpha(kBlue, 0.15 + 0.85 * w[i] / wmax));
    }
    pts.points_colored(x, y, colors, 5);
    pts.title("Integration points")
        .subtitle(std::format("{} retained, {} skipped; darker = larger weight", k, result.grid_skipped_points))
        .x_label(theta_names[0])
        .y_label(theta_names[1]);
  }
  layout.add(pts);
  // Latent intervals from the Gaussian mixture.
  const auto mixture_quantile = [&](std::size_t j, double prob) {
    double lo = 1e300, hi = -1e300;
    for (std::size_t i = 0; i < k; ++i) {
      const double s = std::sqrt(std::max(0.0, result.conditional_covariances[i](j, j)));
      lo = std::min(lo, result.conditional_means[i][j] - 10 * s);
      hi = std::max(hi, result.conditional_means[i][j] + 10 * s);
    }
    const auto cdf = [&](double q) {
      double c = 0;
      for (std::size_t i = 0; i < k; ++i) {
        const double s = std::sqrt(std::max(0.0, result.conditional_covariances[i](j, j)));
        const double m = result.conditional_means[i][j];
        c += w[i] * (s > 0 ? 0.5 * std::erfc(-(q - m) / (s * std::numbers::sqrt2)) : (q >= m ? 1.0 : 0.0));
      }
      return c;
    };
    for (int it = 0; it < 200; ++it) {
      const double mid = 0.5 * (lo + hi);
      (cdf(mid) < prob ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
  };
  std::vector<double> ry, rm, rl, rh;
  std::vector<std::string> labels;
  const std::size_t q = idx.size();
  for (std::size_t r = 0; r < q; ++r) {
    const std::size_t j = idx[r];
    const double y = static_cast<double>(q - 1 - r);
    double mean = 0;
    for (std::size_t i = 0; i < k; ++i) mean += w[i] * result.conditional_means[i][j];
    ry.push_back(y), rm.push_back(mean);
    rl.push_back(mixture_quantile(j, (1 - level) / 2)), rh.push_back(mixture_quantile(j, (1 + level) / 2));
  }
  std::vector<std::string> tick(q);
  for (std::size_t r = 0; r < q; ++r) tick[q - 1 - r] = latent_names.empty() ? std::format("x[{}]", idx[r]) : latent_names[r];
  auto lat = RPlot::create();
  lat.abline_v(0, kLight, 1.0);
  lat.segments(rl, ry, rh, ry, kBlue, 2.0).points(rm, ry, kInk, 5);
  lat.y_tick_labels(tick);
  const double xl = *std::ranges::min_element(rl), xh = *std::ranges::max_element(rh);
  lat.title("Latent field")
      .subtitle(std::format("mixture mean and {:g}% interval", 100 * level))
      .x_label("Value")
      .y_label("")
      .x_limits(xl - 0.08 * (xh - xl), xh + 0.08 * (xh - xl))
      .y_limits(-0.6, static_cast<double>(q) - 0.4);
  layout.add(lat);
  layout.size(static_cast<int>(420 * cols), static_cast<int>(380 * rows + 40)).fit_panels();
  return layout;
}

} // namespace datamunge::bayes
