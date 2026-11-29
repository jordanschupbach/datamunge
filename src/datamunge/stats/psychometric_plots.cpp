/// @file psychometric_plots.cpp
/// @brief Latent class, item response, reliability, agreement and polychoric figures.

#include <datamunge/stats/psychometric_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/agreement.hpp>
#include <datamunge/stats/polychoric.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using linalg::DenseMatrix;
using namespace plot_detail;

namespace {

RGBA faded(RGBA c, double a) {
  c.alpha = a;
  return c;
}

/// Test-information panel: I(θ) and the standard error 1/√I(θ).
RPlot information_panel(const std::vector<double>& theta, const std::vector<double>& info) {
  std::vector<double> se(info.size());
  for (std::size_t k = 0; k < info.size(); ++k) se[k] = 1.0 / std::sqrt(info[k]);
  const auto peak = std::ranges::max_element(info) - info.begin();
  // One axis for both curves: room for the information peak and the SE near its minimum.
  const double ymax = std::max(1.2 * info[peak], 2.0 * se[peak]);
  // Lines are not clipped, so draw only the run of SE values inside the axis.
  std::vector<double> st, sv;
  for (std::size_t k = 0; k < se.size(); ++k)
    if (se[k] <= ymax) st.push_back(theta[k]), sv.push_back(se[k]);
  auto p = RPlot::create();
  p.line(theta, info, "test information I(θ)", kBlue, 2.2);
  if (st.size() >= 2) p.line(st, sv, "standard error 1/√I(θ)", kRed, 2.0);
  p.title("Test information")
      .subtitle(std::format("peak {:.2f} at θ = {:.2f} (SE {:.2f})", info[peak], theta[peak], se[peak]))
      .x_label("Ability θ").y_label("Information / SE").y_limits(0, ymax);
  return p;
}

} // namespace

RLayout plot_latent_class_profiles(const LatentClassFit& fit, const std::vector<std::string>& items,
                                   const std::vector<std::vector<std::string>>& categories) {
  const std::size_t classes = fit.class_probabilities.size();
  if (items.size() != fit.item_probabilities.size())
    throw std::invalid_argument("plot_latent_class_profiles: one name per item");
  if (!categories.empty() && categories.size() != items.size())
    throw std::invalid_argument("plot_latent_class_profiles: one list of category names per item");
  auto sizes = RPlot::create();
  std::vector<double> at(classes), share(classes);
  std::vector<std::string> names(classes);
  for (std::size_t k = 0; k < classes; ++k) {
    at[k] = static_cast<double>(k + 1), share[k] = fit.class_probabilities[k];
    names[k] = std::format("Class {}", k + 1);
    sizes.bars({at[k]}, {share[k]}, "", graphics::class_color(k), 0.6);
    sizes.text(at[k], share[k] + 0.03, std::format("{:.0f}%", 100 * share[k]), kInk, 12);
  }
  sizes.x_ticks(at, names).x_limits(0.4, classes + 0.6).y_limits(0, std::min(1.0, *std::ranges::max_element(share) + 0.12));
  sizes.title("Class sizes").subtitle("estimated proportions").x_label("").y_label("Proportion");
  std::vector<std::vector<double>> cells;
  std::vector<std::string> rows, cols;
  for (std::size_t k = 0; k < classes; ++k) cols.push_back(std::format("Class {} ({:.0f}%)", k + 1, 100 * share[k]));
  for (std::size_t j = 0; j < items.size(); ++j) {
    const auto& prob = fit.item_probabilities[j];
    if (prob.rows() != classes) throw std::invalid_argument("plot_latent_class_profiles: item probabilities need one row per class");
    if (!categories.empty() && categories[j].size() != prob.cols())
      throw std::invalid_argument("plot_latent_class_profiles: one name per category");
    for (std::size_t c = 0; c < prob.cols(); ++c) {
      rows.push_back(items[j] + ": " + (categories.empty() ? std::to_string(c) : categories[j][c]));
      cells.emplace_back(classes);
      for (std::size_t k = 0; k < classes; ++k) cells.back()[k] = prob(k, c);
    }
  }
  auto heat = RPlot::create();
  graphics::add_heatmap(heat, cells, {.row_labels = rows, .col_labels = cols,
                                      .scale = graphics::ColorScale::sequential(0, 1), .show_values = true,
                                      .color_bar_label = "probability"});
  heat.title("Item-response probabilities").subtitle("P(response | class); each item's rows sum to 1 per class")
      .x_label("").y_label("");
  auto layout = RLayout::create(1, 2);
  layout.add(sizes).add(heat).size(1150, std::max<std::size_t>(440, 120 + 30 * rows.size())).fit_panels();
  return layout;
}

RLayout plot_item_curves(const IrtFit& fit, const std::vector<std::string>& items, double theta_range) {
  if (items.size() != fit.items.size()) throw std::invalid_argument("plot_item_curves: one name per item");
  if (!(theta_range > 0)) throw std::invalid_argument("plot_item_curves: the range must be positive");
  const auto theta = linspace(-theta_range, theta_range, 161);
  const bool legend = items.size() <= 10;
  auto icc = RPlot::create(), info = RPlot::create();
  std::vector<double> total(theta.size(), 0.0), label_y;
  for (std::size_t j = 0; j < items.size(); ++j) {
    std::vector<double> p(theta.size()), inf(theta.size());
    const double a = fit.items[j].discrimination;
    for (std::size_t k = 0; k < theta.size(); ++k) {
      p[k] = irt_probability(fit.items[j], theta[k]);
      inf[k] = a * a * p[k] * (1 - p[k]);
      total[k] += inf[k];
    }
    const auto color = graphics::class_color(j);
    icc.line(theta, p, "", color, 1.8);
    info.line(theta, inf, "", color, 1.8);
    if (legend) label_y.push_back(p.front());
  }
  icc.abline_h(0.5, kLight, 1.0);
  if (legend) {
    // Item names at the left ends of the curves, where they are most spread out.
    std::vector<double> label_x(label_y.size(), -theta_range - 0.32 * theta_range);
    spread_labels(label_x, label_y, 1.0, 0.055);
    for (std::size_t j = 0; j < items.size(); ++j) icc.text(label_x[j], label_y[j], items[j], graphics::class_color(j), 11);
  }
  icc.title("Item characteristic curves").subtitle("P(correct | θ); each crosses 0.5 at its difficulty b")
      .x_label("Ability θ").y_label("P(correct)").y_limits(0, 1.05)
      .x_limits(legend ? -1.6 * theta_range : -theta_range, theta_range);
  info.title("Item information").subtitle("a²P(1 − P), peaking at b with height a²/4")
      .x_label("Ability θ").y_label("Information");
  auto layout = RLayout::create(1, 3);
  layout.add(icc).add(info).add(information_panel(theta, total)).size(1400, 460).fit_panels();
  return layout;
}

RLayout plot_item_curves(const GradedFit& fit, const std::vector<std::string>& items, std::size_t item,
                         const std::vector<std::string>& categories, double theta_range) {
  if (items.size() != fit.items.size()) throw std::invalid_argument("plot_item_curves: one name per item");
  if (item >= items.size()) throw std::invalid_argument("plot_item_curves: item index out of range");
  if (!(theta_range > 0)) throw std::invalid_argument("plot_item_curves: the range must be positive");
  const std::size_t levels = fit.items[item].thresholds.size() + 1;
  if (!categories.empty() && categories.size() != levels)
    throw std::invalid_argument("plot_item_curves: one name per category of the chosen item");
  const auto theta = linspace(-theta_range, theta_range, 161);
  auto crc = RPlot::create(), info = RPlot::create();
  std::vector<std::vector<double>> curves(levels, std::vector<double>(theta.size()));
  for (std::size_t k = 0; k < theta.size(); ++k) {
    const auto p = graded_category_probabilities(fit.items[item], theta[k]);
    for (std::size_t c = 0; c < levels; ++c) curves[c][k] = p[c];
  }
  for (std::size_t c = 0; c < levels; ++c)
    crc.line(theta, curves[c], categories.empty() ? std::to_string(c) : categories[c], graphics::class_color(c), 2.0);
  crc.title("Category response curves: " + items[item])
      .subtitle(std::format("P(category | θ); a = {:.2f}", fit.items[item].discrimination))
      .x_label("Ability θ").y_label("Probability").y_limits(0, 1.3);  // headroom for the legend
  std::vector<double> total(theta.size(), 0.0);
  const bool legend = items.size() <= 10;
  double info_max = 0;
  for (std::size_t j = 0; j < items.size(); ++j) {
    std::vector<double> inf(theta.size());
    for (std::size_t k = 0; k < theta.size(); ++k) inf[k] = graded_item_information(fit.items[j], theta[k]), total[k] += inf[k];
    info_max = std::max(info_max, *std::ranges::max_element(inf));
    info.line(theta, inf, legend ? items[j] : "", graphics::class_color(j), 1.8);
  }
  info.title("Item information").subtitle("spread over the item's threshold range").x_label("Ability θ")
      .y_label("Information").y_limits(0, (legend ? 1.1 + 0.07 * items.size() : 1.1) * info_max);
  auto layout = RLayout::create(1, 3);
  layout.add(crc).add(info).add(information_panel(theta, total)).size(1400, 460).fit_panels();
  return layout;
}

RPlot plot_person_item_map(const IrtFit& fit, const DenseMatrix<double>& responses, const std::vector<std::string>& items) {
  if (items.size() != fit.items.size() || responses.cols() != fit.items.size())
    throw std::invalid_argument("plot_person_item_map: one name and one response column per item");
  if (responses.rows() == 0) throw std::invalid_argument("plot_person_item_map: no responses");
  const auto scores = irt_scores(fit, responses);
  std::vector<double> ability(scores.size());
  for (std::size_t i = 0; i < scores.size(); ++i) ability[i] = scores[i].eap;
  double lo = *std::ranges::min_element(ability), hi = *std::ranges::max_element(ability);
  for (const auto& it : fit.items) lo = std::min(lo, it.difficulty), hi = std::max(hi, it.difficulty);
  const double width = 0.25;
  const double start = std::floor(lo / width) * width, stop = std::ceil(hi / width) * width + width;
  const std::size_t bins = static_cast<std::size_t>(std::round((stop - start) / width));
  std::vector<double> count(bins, 0.0);
  for (double a : ability) count[std::min(bins - 1, static_cast<std::size_t>((a - start) / width))] += 1;
  const double peak = *std::ranges::max_element(count);
  std::vector<double> left, bottom, right, top;
  for (std::size_t b = 0; b < bins; ++b)
    if (count[b] > 0) left.push_back(start + b * width), right.push_back(start + (b + 1) * width), bottom.push_back(0), top.push_back(count[b]);
  auto plot = RPlot::create();
  plot.rectangles(left, bottom, right, top, "persons (EAP ability)", faded(kBlue, 0.55));
  plot.abline_h(0, kInk, 1.2);
  // Items below the axis, staggered over four rows in order of difficulty.
  std::vector<std::size_t> order(items.size());
  for (std::size_t j = 0; j < order.size(); ++j) order[j] = j;
  std::ranges::sort(order, [&](auto a, auto b) { return fit.items[a].difficulty < fit.items[b].difficulty; });
  std::vector<double> ix, iy;
  for (std::size_t r = 0; r < order.size(); ++r) {
    const auto j = order[r];
    const double y = -(0.14 + 0.14 * static_cast<double>(r % 4)) * peak;
    ix.push_back(fit.items[j].difficulty), iy.push_back(y);
    plot.segments({fit.items[j].difficulty}, {0}, {fit.items[j].difficulty}, {y}, kLight, 1.0);
    // Text is centred, so shift it right by half its approximate width (6 px per character).
    const double units_per_px = (stop - start + 0.8) / 620.0;
    plot.text(fit.items[j].difficulty + units_per_px * (3.0 * items[j].size() + 10), y, items[j], kInk, 11);
  }
  plot.points(ix, iy, "items (difficulty b)", kRed, 6.0);
  const double step = std::max(1.0, std::ceil(peak / 4));
  std::vector<double> ticks;
  std::vector<std::string> labels;
  for (double t = 0; t <= peak + 1e-9; t += step) ticks.push_back(t), labels.push_back(std::format("{:.0f}", t));
  plot.y_ticks(ticks, labels).y_limits(-0.72 * peak, 1.15 * peak).x_limits(start - 0.2, stop + 0.6);
  double mean = 0;
  for (double a : ability) mean += a / ability.size();
  plot.title("Person–item map")
      .subtitle(std::format("{} persons (mean EAP {:.2f}) above the axis; {} items at their difficulties below",
                            ability.size(), mean, items.size()))
      .x_label("Ability θ").y_label("Persons").size(760, 520);
  return plot;
}

RLayout plot_item_total(const AlphaEstimate& alpha, const std::vector<std::string>& items) {
  const auto& st = alpha.item_statistics;
  if (items.size() != st.size()) throw std::invalid_argument("plot_item_total: one name per item");
  const std::size_t p = st.size();
  std::vector<double> rest(p), deleted(p), rows(p);
  std::vector<RGBA> colors(p);
  for (std::size_t j = 0; j < p; ++j) {
    rest[j] = st[j].item_rest, deleted[j] = st[j].alpha_if_deleted, rows[j] = static_cast<double>(j);
    colors[j] = rest[j] < 0.3 ? kRed : kBlue;
  }
  auto left = RPlot::create();
  hbars(left, rest, colors);
  left.abline_v(0.3, kGrey, 1.2);
  label_rows(left, items);
  const double top_row = p - 0.4 + 1.0;  // headroom for the legend on the right
  left.x_limits(std::min(0.0, *std::ranges::min_element(rest) - 0.05), 1.0).y_limits(-0.6, top_row);
  left.title("Corrected item–rest correlation").subtitle("item against the sum of the other items; red below 0.3")
      .x_label("Correlation").y_label("");
  fit_row_labels(left, items, true);
  auto right = RPlot::create();
  right.rectangles({alpha.asymptotic_lower}, {-0.6}, {alpha.asymptotic_upper}, {p - 0.4}, "", faded(kGrey, 0.18));
  right.abline_v(alpha.alpha, kInk, 1.4);
  std::vector<double> worse_x, worse_y, better_x, better_y;
  for (std::size_t j = 0; j < p; ++j) {
    right.segments({alpha.alpha}, {rows[j]}, {deleted[j]}, {rows[j]}, kLight, 1.2);
    (deleted[j] > alpha.alpha ? better_x : worse_x).push_back(deleted[j]);
    (deleted[j] > alpha.alpha ? better_y : worse_y).push_back(rows[j]);
  }
  if (!worse_x.empty()) right.points(worse_x, worse_y, "alpha falls without the item", kBlue, 7.0);
  if (!better_x.empty()) right.points(better_x, better_y, "alpha rises without the item", kRed, 7.0);
  label_rows(right, items);
  double lo = std::min(alpha.asymptotic_lower, *std::ranges::min_element(deleted));
  double hi = std::max(alpha.asymptotic_upper, *std::ranges::max_element(deleted));
  const double pad = 0.1 * (hi - lo + 1e-9);
  right.x_limits(lo - pad, hi + pad).y_limits(-0.6, top_row);
  right.title("Alpha if item deleted")
      .subtitle(std::format("all items: α = {:.3f} (line; band: 95% interval {:.3f}–{:.3f})", alpha.alpha,
                            alpha.asymptotic_lower, alpha.asymptotic_upper))
      .x_label("Cronbach's alpha").y_label("");
  fit_row_labels(right, items, true);
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right).size(1150, std::max<std::size_t>(380, 140 + 34 * p)).fit_panels();
  return layout;
}

RPlot plot_agreement_chart(const std::vector<std::vector<std::size_t>>& table, const std::vector<std::string>& categories,
                           const std::array<std::string, 2>& raters) {
  const std::size_t k = table.size();
  if (k == 0) throw std::invalid_argument("plot_agreement_chart: empty table");
  for (const auto& row : table)
    if (row.size() != k) throw std::invalid_argument("plot_agreement_chart: the table must be square");
  if (categories.size() != k) throw std::invalid_argument("plot_agreement_chart: one name per category");
  std::vector<double> row_total(k, 0), col_total(k, 0);
  double n = 0;
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < k; ++j) row_total[i] += table[i][j], col_total[j] += table[i][j], n += table[i][j];
  for (std::size_t i = 0; i < k; ++i)
    if (row_total[i] == 0 || col_total[i] == 0) throw std::invalid_argument("plot_agreement_chart: every category needs a rating from both raters");
  auto plot = RPlot::create();
  double x0 = 0, y0 = 0, exact = 0, partial = 0, expected = 0;
  std::vector<double> mid_x, mid_y;
  for (std::size_t c = 0; c < k; ++c) {
    // Rectangle for category c: first rater's count wide, second rater's count high.
    plot.rectangles({x0}, {y0}, {x0 + row_total[c]}, {y0 + col_total[c]}, "", RGBA{255, 255, 255, 1.0});
    plot.polygon({x0, x0 + row_total[c], x0 + row_total[c], x0}, {y0, y0, y0 + col_total[c], y0 + col_total[c]}, kInk, false);
    // Offsets: ratings of category c by one rater that the other put in an earlier category.
    double off_x = 0, off_y = 0;
    for (std::size_t l = 0; l < c; ++l) off_x += table[c][l], off_y += table[l][c];
    if (k > 2) {
      // Partial agreement: the exact square extended by the cells one category away.
      const double before_x = c > 0 ? table[c][c - 1] : 0, after_x = c + 1 < k ? table[c][c + 1] : 0;
      const double before_y = c > 0 ? table[c - 1][c] : 0, after_y = c + 1 < k ? table[c + 1][c] : 0;
      const double px0 = x0 + off_x - before_x, py0 = y0 + off_y - before_y;
      const double px1 = x0 + off_x + table[c][c] + after_x, py1 = y0 + off_y + table[c][c] + after_y;
      plot.rectangles({px0}, {py0}, {px1}, {py1}, "", RGBA{156, 163, 175, 0.55});
      partial += (px1 - px0) * (py1 - py0);
    }
    const double d = static_cast<double>(table[c][c]);
    plot.rectangles({x0 + off_x}, {y0 + off_y}, {x0 + off_x + d}, {y0 + off_y + d}, "", kInk);
    exact += d * d, expected += row_total[c] * col_total[c];
    mid_x.push_back(x0 + 0.5 * row_total[c]), mid_y.push_back(y0 + 0.5 * col_total[c]);
    x0 += row_total[c], y0 += col_total[c];
  }
  plot.lines({0, n}, {0, n}, faded(kRed, 0.7), 1.2);
  plot.x_ticks(mid_x, categories).y_ticks(mid_y, categories).x_limits(0, n).y_limits(0, n).aspect(1.0);
  const auto kappa = cohen_kappa(table).kappa;
  std::string sub = std::format("B = {:.3f}", exact / expected);
  if (k > 2) sub += std::format("; with one-step partial agreement {:.3f}", (partial) / expected);
  sub += std::format("; Cohen's κ = {:.3f}", kappa);
  plot.title("Agreement chart").subtitle(sub).x_label(raters[0]).y_label(raters[1]).show_grid(false).size(600, 620);
  return plot;
}

RLayout plot_polychoric(const std::vector<std::vector<int>>& columns, const std::vector<std::string>& names) {
  const std::size_t p = columns.size();
  if (p < 2) throw std::invalid_argument("plot_polychoric: need at least two variables");
  if (names.size() != p) throw std::invalid_argument("plot_polychoric: one name per variable");
  const std::size_t n = columns[0].size();
  for (const auto& c : columns)
    if (c.size() != n) throw std::invalid_argument("plot_polychoric: variables must have the same length");
  const auto poly = polychoric_matrix(columns);
  std::vector<std::vector<double>> cells(p, std::vector<double>(p, 1.0));
  for (std::size_t i = 0; i < p; ++i)
    for (std::size_t j = 0; j < p; ++j) {
      if (i < j) cells[i][j] = poly(i, j);
      if (i > j) {
        double mi = 0, mj = 0, sij = 0, sii = 0, sjj = 0;
        for (std::size_t r = 0; r < n; ++r) mi += columns[i][r] / static_cast<double>(n), mj += columns[j][r] / static_cast<double>(n);
        for (std::size_t r = 0; r < n; ++r) {
          const double a = columns[i][r] - mi, b = columns[j][r] - mj;
          sij += a * b, sii += a * a, sjj += b * b;
        }
        cells[i][j] = sij / std::sqrt(sii * sjj);
      }
    }
  auto heat = RPlot::create();
  graphics::add_heatmap(heat, cells, {.row_labels = names, .col_labels = names,
                                      .scale = graphics::ColorScale::diverging(-1, 1, 0), .show_values = p <= 12,
                                      .color_bar_label = "correlation"});
  heat.title("Correlations").subtitle("upper triangle: polychoric; lower triangle: Pearson of the codes")
      .x_label("").y_label("");
  auto thr = RPlot::create();
  std::vector<std::string> rows;
  for (std::size_t v = 0; v < p; ++v) {
    std::map<int, double> freq;
    for (int c : columns[v]) freq[c] += 1;
    if (freq.size() < 2) throw std::invalid_argument("plot_polychoric: every variable needs at least two categories");
    double cum = 0;
    std::vector<double> tx;
    std::size_t index = 0;
    for (const auto& [code, f] : freq) {
      if (++index == freq.size()) break;
      cum += f / static_cast<double>(n);
      tx.push_back(random::normal_quantile(cum));
    }
    const double y = static_cast<double>(p - 1 - v);
    thr.segments({tx.front()}, {y}, {tx.back()}, {y}, kLight, 1.5);
    thr.points(tx, std::vector<double>(tx.size(), y), graphics::class_color(v), 7.0);
    for (std::size_t t = 0; t < tx.size(); ++t) thr.text(tx[t], y + 0.3, std::format("{}|{}", t, t + 1), kGrey, 10);
    rows.insert(rows.begin(), names[v]);
  }
  label_rows(thr, rows);
  thr.y_limits(-0.6, p - 0.3).x_limits(-3, 3);
  thr.title("Thresholds").subtitle("normal quantiles of cumulative proportions; k|k+1 between categories")
      .x_label("Latent scale (standard normal)").y_label("");
  fit_row_labels(thr, rows, true);
  auto layout = RLayout::create(1, 2);
  layout.add(heat).add(thr).size(1150, std::max<std::size_t>(440, 160 + 40 * p)).fit_panels();
  return layout;
}

} // namespace datamunge::stats
