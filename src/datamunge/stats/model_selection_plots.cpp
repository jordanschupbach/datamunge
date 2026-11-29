/// @file model_selection_plots.cpp
/// @brief Model selection and resampling figures.

#include <datamunge/stats/model_selection_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace datamunge::stats {
namespace {

using graphics::RGBA;
using graphics::RPlot;

constexpr RGBA kTrain{37, 99, 235};
constexpr RGBA kValid{220, 38, 38};
constexpr RGBA kGrey{107, 114, 128};

/// @brief Mean and sample SD of a vector (SD 0 for one value).
/// @param v Values.
/// @return {mean, sd}.
std::array<double, 2> mean_sd(const std::vector<double>& v) {
  const double n = static_cast<double>(v.size());
  const double m = std::accumulate(v.begin(), v.end(), 0.0) / n;
  double ss = 0;
  for (double x : v) ss += (x - m) * (x - m);
  return {m, v.size() > 1 ? std::sqrt(ss / (n - 1)) : 0.0};
}

/// @brief Rows not in @p fold, in increasing order.
/// @param n Number of rows.
/// @param fold Held-out rows (sorted).
/// @return The complement.
std::vector<std::size_t> complement(std::size_t n, const std::vector<std::size_t>& fold) {
  std::vector<std::size_t> out;
  std::size_t              k = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (k < fold.size() && fold[k] == i) { ++k; continue; }
    out.push_back(i);
  }
  return out;
}

/// @brief Whether score @p a beats score @p b.
/// @param a Candidate.
/// @param b Incumbent.
/// @param lower Lower is better.
/// @return True if strictly better.
bool better(double a, double b, bool lower) { return lower ? a < b : a > b; }

/// @brief Applies log10 to every value when @p log_x.
/// @param v Values.
/// @param log_x Switch.
/// @return Transformed values.
/// @throws std::invalid_argument If a value is not positive under log_x.
std::vector<double> axis_values(const std::vector<double>& v, bool log_x) {
  if (!log_x) return v;
  std::vector<double> out;
  for (double x : v) {
    if (!(x > 0)) throw std::invalid_argument("log axis needs positive parameter values");
    out.push_back(std::log10(x));
  }
  return out;
}

/// @brief Labels log10 ticks with the original values.
/// @param plot Plot.
/// @param v Original values.
void log_ticks(RPlot& plot, const std::vector<double>& v) {
  const auto [lo, hi] = std::ranges::minmax(v);
  std::vector<double>      t;
  std::vector<std::string> l;
  for (int e = static_cast<int>(std::floor(std::log10(lo))); e <= static_cast<int>(std::ceil(std::log10(hi))); ++e)
    t.push_back(e), l.push_back(graphics::format_value(std::pow(10.0, e), 6));
  plot.x_ticks(t, l);
}

/// @brief Draws a density-free histogram of @p values as polygons and returns the peak count.
/// @param plot Plot.
/// @param values Sample.
/// @param bins Bins.
/// @param color Fill for bins not matched by @p shade.
/// @param shade Predicate on a bin centre; matching bins get @p shade_color.
/// @param shade_color Fill of shaded bins.
/// @return {peak count, bin width}.
std::array<double, 2> histogram_bars(RPlot& plot, const std::vector<double>& values, std::size_t bins, RGBA color,
                                     const std::function<bool(double)>& shade = {}, RGBA shade_color = {}) {
  const auto [lo, hi] = std::ranges::minmax(values);
  const double width   = hi > lo ? (hi - lo) / static_cast<double>(bins) : 1.0;
  std::vector<double> count(bins, 0.0);
  for (double v : values) count[std::min(bins - 1, static_cast<std::size_t>((v - lo) / width))] += 1;
  for (std::size_t b = 0; b < bins; ++b) {
    if (count[b] <= 0) continue;
    const double l = lo + width * static_cast<double>(b);
    const bool   s = shade && shade(l + width / 2);
    plot.polygon({l, l + width, l + width, l}, {0, 0, count[b], count[b]}, s ? shade_color : color, true);
  }
  return {*std::ranges::max_element(count), width};
}

/// @brief Type-7 quantile of sorted values.
/// @param s Sorted values.
/// @param p Probability.
/// @return The quantile.
double quantile_sorted(const std::vector<double>& s, double p) {
  const double h = p * static_cast<double>(s.size() - 1);
  const auto   k = static_cast<std::size_t>(h);
  return k + 1 < s.size() ? s[k] + (h - static_cast<double>(k)) * (s[k + 1] - s[k]) : s.back();
}

} // namespace

std::vector<std::vector<std::size_t>> kfold_indices(std::size_t n, std::size_t k, std::uint64_t seed) {
  if (k < 2 || k > n) throw std::invalid_argument("kfold_indices: need 2 <= k <= n");
  std::vector<std::size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::mt19937_64 gen(seed);
  std::shuffle(idx.begin(), idx.end(), gen);
  std::vector<std::vector<std::size_t>> folds(k);
  for (std::size_t i = 0; i < n; ++i) folds[i % k].push_back(idx[i]);
  for (auto& f : folds) std::ranges::sort(f);
  return folds;
}

LearningCurve learning_curve(std::size_t n, const FitScore& fit_score, std::vector<double> fractions, std::size_t folds,
                             std::uint64_t seed) {
  if (fractions.empty())
    for (int k = 1; k <= 10; ++k) fractions.push_back(k / 10.0);
  for (double f : fractions)
    if (!(f > 0 && f <= 1)) throw std::invalid_argument("learning_curve: fractions must lie in (0, 1]");
  const auto parts = kfold_indices(n, folds, seed);
  std::mt19937_64 gen(seed + 1);
  std::vector<std::vector<std::size_t>> shuffled;
  for (const auto& p : parts) {
    auto tr = complement(n, p);
    std::shuffle(tr.begin(), tr.end(), gen);
    shuffled.push_back(std::move(tr));
  }
  LearningCurve lc;
  for (double f : fractions) {
    std::vector<double> tr_s, va_s;
    double              size = 0;
    for (std::size_t k = 0; k < folds; ++k) {
      const auto m = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(f * static_cast<double>(shuffled[k].size()))));
      std::vector<std::size_t> sub(shuffled[k].begin(), shuffled[k].begin() + static_cast<std::ptrdiff_t>(m));
      std::ranges::sort(sub);
      const auto s = fit_score(sub, parts[k]);
      tr_s.push_back(s[0]), va_s.push_back(s[1]), size += static_cast<double>(m) / static_cast<double>(folds);
    }
    const auto a = mean_sd(tr_s), b = mean_sd(va_s);
    lc.sizes.push_back(std::round(size));
    lc.train.push_back(tr_s), lc.valid.push_back(va_s);
    lc.train_mean.push_back(a[0]), lc.train_sd.push_back(a[1]), lc.valid_mean.push_back(b[0]), lc.valid_sd.push_back(b[1]);
  }
  return lc;
}

RPlot plot_learning_curve(const LearningCurve& curve, const std::string& score_name) {
  auto plot = RPlot::create();
  auto band = [&](const std::vector<double>& m, const std::vector<double>& s, RGBA c) {
    std::vector<double> lo, hi;
    for (std::size_t k = 0; k < m.size(); ++k) lo.push_back(m[k] - s[k]), hi.push_back(m[k] + s[k]);
    plot.ribbon(curve.sizes, lo, hi, RGBA{c.r, c.g, c.b, 0.18});
  };
  band(curve.train_mean, curve.train_sd, kTrain);
  band(curve.valid_mean, curve.valid_sd, kValid);
  plot.lines(curve.sizes, curve.train_mean, kTrain, 2.0).points(curve.sizes, curve.train_mean, kTrain, 3.5);
  plot.lines(curve.sizes, curve.valid_mean, kValid, 2.0).points(curve.sizes, curve.valid_mean, kValid, 3.5);
  plot.legend({"training", "validation"}, {kTrain, kValid});
  plot.title("Learning curve").x_label("Training-set size").y_label(score_name);
  return plot;
}

ValidationCurve validation_curve(std::size_t n, const std::vector<double>& params, const ParamFitScore& fit_score,
                                 const ValidationCurveOptions& options) {
  if (params.empty()) throw std::invalid_argument("validation_curve: need at least one parameter value");
  const auto parts = kfold_indices(n, options.folds, options.seed);
  ValidationCurve vc;
  vc.params = params;
  for (double p : params) {
    std::vector<double> tr, va;
    for (const auto& fold : parts) {
      const auto s = fit_score(p, complement(n, fold), fold);
      tr.push_back(s[0]), va.push_back(s[1]);
    }
    const auto a = mean_sd(tr), b = mean_sd(va);
    vc.train_mean.push_back(a[0]), vc.train_sd.push_back(a[1]);
    vc.valid_mean.push_back(b[0]), vc.valid_se.push_back(b[1] / std::sqrt(static_cast<double>(options.folds)));
  }
  for (std::size_t k = 1; k < params.size(); ++k)
    if (better(vc.valid_mean[k], vc.valid_mean[vc.best], options.lower_is_better)) vc.best = k;
  const double bound = options.lower_is_better ? vc.valid_mean[vc.best] + vc.valid_se[vc.best]
                                               : vc.valid_mean[vc.best] - vc.valid_se[vc.best];
  vc.one_se = vc.best;
  for (std::size_t k = 0; k < params.size(); ++k) {
    const bool within = options.lower_is_better ? vc.valid_mean[k] <= bound : vc.valid_mean[k] >= bound;
    if (!within) continue;
    const bool simpler = options.larger_is_simpler ? params[k] > params[vc.one_se] : params[k] < params[vc.one_se];
    if (simpler) vc.one_se = k;
  }
  return vc;
}

RPlot plot_validation_curve(const ValidationCurve& curve, const std::string& param_name, bool log_x) {
  const auto x = axis_values(curve.params, log_x);
  auto plot = RPlot::create();
  std::vector<double> lo, hi;
  for (std::size_t k = 0; k < x.size(); ++k)
    lo.push_back(curve.valid_mean[k] - curve.valid_se[k]), hi.push_back(curve.valid_mean[k] + curve.valid_se[k]);
  plot.lines(x, curve.train_mean, kTrain, 2.0);
  plot.error_bars(x, lo, hi, 0.0, kValid, 1.2);
  plot.lines(x, curve.valid_mean, kValid, 2.0).points(x, curve.valid_mean, kValid, 3.5);
  plot.abline_v(x[curve.best], kValid, 1.0).abline_v(x[curve.one_se], kGrey, 1.0);
  plot.legend({"training", "validation ± SE", std::format("best: {}", graphics::format_value(curve.params[curve.best], 4)),
               std::format("one-SE: {}", graphics::format_value(curve.params[curve.one_se], 4))},
              {kTrain, kValid, kValid, kGrey});
  plot.title("Validation curve").x_label(param_name).y_label("Score");
  if (log_x) log_ticks(plot, curve.params);
  return plot;
}

RPlot plot_fold_scores(const std::vector<std::vector<double>>& scores, const std::vector<std::string>& names,
                       const std::string& score_name) {
  if (scores.empty() || names.size() != scores.size()) throw std::invalid_argument("plot_fold_scores: one name per model");
  const std::size_t folds = scores[0].size();
  for (const auto& s : scores)
    if (s.size() != folds || folds == 0) throw std::invalid_argument("plot_fold_scores: models need equal fold counts");
  auto plot = RPlot::create();
  std::vector<double> pos;
  for (std::size_t m = 0; m < scores.size(); ++m) pos.push_back(static_cast<double>(m));
  // Boxes: quartiles and whiskers to the extremes.
  for (std::size_t m = 0; m < scores.size(); ++m) {
    auto s = scores[m];
    std::ranges::sort(s);
    const double q1 = quantile_sorted(s, 0.25), q2 = quantile_sorted(s, 0.5), q3 = quantile_sorted(s, 0.75);
    const RGBA   c  = graphics::class_color(m);
    const double x  = pos[m];
    plot.polygon({x - 0.25, x + 0.25, x + 0.25, x - 0.25}, {q1, q1, q3, q3}, RGBA{c.r, c.g, c.b, 0.2}, true);
    plot.segments({x - 0.25, x, x}, {q2, q3, q1}, {x + 0.25, x, x}, {q2, s.back(), s.front()}, c, 1.6);
  }
  // Paired fold lines across models.
  for (std::size_t f = 0; f < folds; ++f) {
    std::vector<double> y;
    for (const auto& s : scores) y.push_back(s[f]);
    plot.lines(pos, y, RGBA{156, 163, 175, 0.6}, 0.8);
  }
  for (std::size_t m = 0; m < scores.size(); ++m)
    plot.points(std::vector<double>(folds, pos[m]), scores[m], graphics::class_color(m), 3.5);
  std::vector<std::string> labels;
  for (std::size_t m = 0; m < scores.size(); ++m)
    labels.push_back(std::format("{} ({:.3f})", names[m], mean_sd(scores[m])[0]));
  plot.x_ticks(pos, labels).x_limits(-0.6, static_cast<double>(scores.size()) - 0.4);
  plot.title("Cross-validation scores by fold").x_label("").y_label(score_name);
  return plot;
}

RPlot plot_hyperparameter_grid(const std::vector<double>& x_values, const std::vector<double>& y_values,
                               const std::vector<std::vector<double>>& scores, const std::string& x_name,
                               const std::string& y_name, bool lower_is_better) {
  if (scores.size() != y_values.size() || y_values.empty()) throw std::invalid_argument("plot_hyperparameter_grid: one row per y value");
  for (const auto& r : scores)
    if (r.size() != x_values.size()) throw std::invalid_argument("plot_hyperparameter_grid: one column per x value");
  std::size_t bi = 0, bj = 0;
  for (std::size_t i = 0; i < scores.size(); ++i)
    for (std::size_t j = 0; j < x_values.size(); ++j)
      if (better(scores[i][j], scores[bi][bj], lower_is_better)) bi = i, bj = j;
  std::vector<std::string> rows, cols;
  for (double v : y_values) rows.push_back(graphics::format_value(v, 4));
  for (double v : x_values) cols.push_back(graphics::format_value(v, 4));
  std::vector<double> flat;
  for (const auto& r : scores) flat.insert(flat.end(), r.begin(), r.end());
  auto pal = graphics::viridis_colors(256);
  if (lower_is_better) std::ranges::reverse(pal);
  auto plot = graphics::heatmap(scores, {.row_labels = rows, .col_labels = cols, .scale = graphics::ColorScale::fit(flat, pal),
                                         .show_values = true, .digits = 3, .color_bar_label = "score"});
  // Outline the best cell: cell (i, j) spans [j − ½, j + ½] × [rows − 1 − i ± ½].
  const double cx = static_cast<double>(bj), cy = static_cast<double>(scores.size() - 1 - bi);
  // Cells tied with the best (to rounding) get a thinner orange outline.
  std::size_t ties = 0;
  const double tol = 1e-12 * std::max(1.0, std::abs(scores[bi][bj]));
  for (std::size_t i = 0; i < scores.size(); ++i)
    for (std::size_t j = 0; j < x_values.size(); ++j) {
      if (!(std::abs(scores[i][j] - scores[bi][bj]) <= tol)) continue;
      ++ties;
      if (i == bi && j == bj) continue;
      const double tx = static_cast<double>(j), ty = static_cast<double>(scores.size() - 1 - i);
      plot.segments({tx - 0.45, tx + 0.45, tx + 0.45, tx - 0.45}, {ty - 0.45, ty - 0.45, ty + 0.45, ty + 0.45},
                    {tx + 0.45, tx + 0.45, tx - 0.45, tx - 0.45}, {ty - 0.45, ty + 0.45, ty + 0.45, ty - 0.45}, RGBA{249, 115, 22}, 2.0);
    }
  plot.segments({cx - 0.5, cx + 0.5, cx + 0.5, cx - 0.5}, {cy - 0.5, cy - 0.5, cy + 0.5, cy + 0.5},
                {cx + 0.5, cx + 0.5, cx - 0.5, cx - 0.5}, {cy - 0.5, cy + 0.5, cy + 0.5, cy - 0.5}, RGBA{220, 38, 38}, 3.0);
  plot.title("Validation score over the hyperparameter grid").x_label(x_name).y_label(y_name);
  plot.subtitle(std::format("best {} at {} = {}, {} = {}{}", graphics::format_value(scores[bi][bj], 4), x_name, cols[bj], y_name, rows[bi],
                            ties > 1 ? std::format("; {} cells tie", ties) : std::string()));
  return plot;
}

RPlot plot_search_history(const std::vector<double>& scores, bool lower_is_better) {
  if (scores.empty()) throw std::invalid_argument("plot_search_history: no trials");
  std::vector<double> trial, best;
  for (std::size_t t = 0; t < scores.size(); ++t) {
    trial.push_back(static_cast<double>(t + 1));
    best.push_back(t == 0 || better(scores[t], best.back(), lower_is_better) ? scores[t] : best.back());
  }
  auto plot = RPlot::create();
  plot.points(trial, scores, "trial", RGBA{147, 197, 253}, 3.5);
  plot.steps(trial, best, "best so far", kValid, 2.2);
  plot.title("Search history").x_label("Trial").y_label("Score");
  return plot;
}

RPlot plot_trials_parallel(const std::vector<std::vector<double>>& params, const std::vector<std::string>& names,
                           const std::vector<double>& scores) {
  if (params.size() != scores.size() || params.empty()) throw std::invalid_argument("plot_trials_parallel: one score per trial");
  const std::size_t k = names.size();
  for (const auto& p : params)
    if (p.size() != k) throw std::invalid_argument("plot_trials_parallel: one value per hyperparameter");
  std::vector<double> lo(k + 1, std::numeric_limits<double>::infinity()), hi(k + 1, -std::numeric_limits<double>::infinity());
  for (std::size_t t = 0; t < params.size(); ++t)
    for (std::size_t j = 0; j <= k; ++j) {
      const double v = j < k ? params[t][j] : scores[t];
      lo[j] = std::min(lo[j], v), hi[j] = std::max(hi[j], v);
    }
  const auto scale = graphics::ColorScale::fit(scores, graphics::viridis_colors(256));
  // Draw worse trials first so the best end on top.
  std::vector<std::size_t> order(params.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return scores[a] < scores[b]; });
  auto plot = RPlot::create();
  std::vector<double> axes;
  for (std::size_t j = 0; j <= k; ++j) axes.push_back(static_cast<double>(j));
  for (double a : axes) plot.segments({a}, {0}, {a}, {1}, RGBA{17, 24, 39}, 1.0);
  for (auto t : order) {
    std::vector<double> y;
    for (std::size_t j = 0; j <= k; ++j) {
      const double v = j < k ? params[t][j] : scores[t];
      y.push_back(hi[j] > lo[j] ? (v - lo[j]) / (hi[j] - lo[j]) : 0.5);
    }
    const RGBA c = scale(scores[t]);
    plot.lines(axes, y, RGBA{c.r, c.g, c.b, 0.75}, 1.4);
  }
  std::vector<std::string> labels = names;
  labels.push_back("score");
  for (std::size_t j = 0; j <= k; ++j) {
    plot.text(axes[j], -0.06, graphics::format_value(lo[j], 3), RGBA{75, 85, 99}, 10);
    plot.text(axes[j], 1.06, graphics::format_value(hi[j], 3), RGBA{75, 85, 99}, 10);
  }
  plot.x_ticks(axes, labels).y_ticks({}, {}).y_limits(-0.12, 1.12).show_grid(false);
  graphics::add_color_bar(plot, scale, {.label = "score"});
  plot.title("Search trials in parallel coordinates").x_label("").y_label("");
  return plot;
}

NestedCv nested_cross_validation(std::size_t n, const std::vector<double>& params, const ParamFitScore& fit_score,
                                 std::size_t outer, std::size_t inner, bool lower_is_better, std::uint64_t seed) {
  if (params.empty()) throw std::invalid_argument("nested_cross_validation: need candidate values");
  const auto outer_folds = kfold_indices(n, outer, seed);
  NestedCv   r;
  r.params = params;
  for (std::size_t o = 0; o < outer; ++o) {
    const auto train = complement(n, outer_folds[o]);
    // Inner CV on the outer training rows, mapping inner positions back to row ids.
    const auto inner_folds = kfold_indices(train.size(), inner, seed + 1 + o);
    std::vector<double> means;
    for (double p : params) {
      double sum = 0;
      for (const auto& f : inner_folds) {
        std::vector<std::size_t> te, tr;
        for (auto i : f) te.push_back(train[i]);
        for (auto i : complement(train.size(), f)) tr.push_back(train[i]);
        sum += fit_score(p, tr, te)[1];
      }
      means.push_back(sum / static_cast<double>(inner));
    }
    std::size_t best = 0;
    for (std::size_t k = 1; k < params.size(); ++k)
      if (better(means[k], means[best], lower_is_better)) best = k;
    r.inner_mean.push_back(means);
    r.selected.push_back(params[best]);
    r.outer_score.push_back(fit_score(params[best], train, outer_folds[o])[1]);
  }
  return r;
}

graphics::RLayout plot_nested_cv(const NestedCv& result, const std::string& param_name, bool log_x) {
  const std::size_t outer = result.outer_score.size();
  auto left = RPlot::create();
  std::vector<double> fold;
  for (std::size_t o = 0; o < outer; ++o) fold.push_back(static_cast<double>(o + 1));
  const auto ms = mean_sd(result.outer_score);
  const double se = ms[1] / std::sqrt(static_cast<double>(outer));
  left.ribbon({0.5, static_cast<double>(outer) + 0.5}, {ms[0] - se, ms[0] - se}, {ms[0] + se, ms[0] + se}, RGBA{220, 38, 38, 0.15});
  left.abline_h(ms[0], kValid, 1.5);
  left.points_colored(fold, result.outer_score, [&] {
    std::vector<RGBA> c;
    for (std::size_t o = 0; o < outer; ++o) c.push_back(graphics::class_color(o));
    return c;
  }(), 6.0);
  double span = 0;
  for (double v : result.outer_score) span = std::max(span, std::abs(v - ms[0]));
  for (std::size_t o = 0; o < outer; ++o)
    left.text(fold[o], result.outer_score[o] + 0.25 * std::max(span, 1e-9),
              param_name + " = " + graphics::format_value(result.selected[o], 4), RGBA{55, 65, 81}, 10);
  left.x_ticks(fold, [&] {
    std::vector<std::string> l;
    for (double f : fold) l.push_back(std::format("fold {}", static_cast<int>(f)));
    return l;
  }()).x_limits(0.5, static_cast<double>(outer) + 0.5);
  left.title("Outer-fold scores").subtitle(std::format("mean {} ± {} (SE)", graphics::format_value(ms[0], 4), graphics::format_value(se, 3)))
      .x_label("").y_label("Outer test score");
  auto right = RPlot::create();
  const auto x = axis_values(result.params, log_x);
  for (std::size_t o = 0; o < outer; ++o) {
    const RGBA c = graphics::class_color(o);
    right.lines(x, result.inner_mean[o], RGBA{c.r, c.g, c.b, 0.8}, 1.6);
    const auto k = static_cast<std::size_t>(std::ranges::find(result.params, result.selected[o]) - result.params.begin());
    right.points({x[k]}, {result.inner_mean[o][k]}, c, 6.0);
  }
  right.title("Inner cross-validation per outer fold").x_label(param_name).y_label("Inner CV score");
  if (log_x) log_ticks(right, result.params);
  auto fig = graphics::RLayout::create(1, 2);
  fig.size(1150, 460).add(left).add(right).fit_panels();
  return fig;
}

ModelComparison corrected_comparison(const std::vector<double>& a, const std::vector<double>& b, double test_train_ratio,
                                     double level) {
  if (a.size() != b.size() || a.size() < 2) throw std::invalid_argument("corrected_comparison: need at least two paired folds");
  std::vector<double> d;
  for (std::size_t k = 0; k < a.size(); ++k) d.push_back(a[k] - b[k]);
  const auto   ms = mean_sd(d);
  const double J  = static_cast<double>(d.size());
  ModelComparison c;
  c.mean_difference = ms[0];
  c.standard_error  = std::sqrt((1 / J + test_train_ratio) * ms[1] * ms[1]);
  const double t = random::student_t_quantile(0.5 + level / 2, J - 1);
  c.lower = ms[0] - t * c.standard_error, c.upper = ms[0] + t * c.standard_error;
  if (c.standard_error > 0) {
    const double stat = std::abs(ms[0]) / c.standard_error;
    c.p_value = 2 * (1 - random::student_t_cdf(stat, J - 1));
  } else {
    c.p_value = ms[0] == 0 ? 1.0 : 0.0;
  }
  return c;
}

RPlot plot_model_comparison(const std::vector<std::vector<double>>& scores, const std::vector<std::string>& names,
                            std::size_t reference, double test_train_ratio) {
  if (scores.size() != names.size() || reference >= scores.size()) throw std::invalid_argument("plot_model_comparison: bad names or reference");
  auto plot = RPlot::create();
  std::vector<double>      ys;
  std::vector<std::string> labels;
  double                   y = 0;
  for (std::size_t m = 0; m < scores.size(); ++m) {
    if (m == reference) continue;
    const auto c = corrected_comparison(scores[m], scores[reference], test_train_ratio);
    const RGBA col = c.lower > 0 ? RGBA{22, 163, 74} : c.upper < 0 ? kValid : kGrey;
    plot.segments({c.lower}, {y}, {c.upper}, {y}, col, 3.0);
    plot.points({c.mean_difference}, {y}, col, 5.5);
    ys.push_back(y), labels.push_back(std::format("{} (p = {})", names[m], graphics::format_value(c.p_value, 3)));
    y -= 1;
  }
  plot.abline_v(0.0, RGBA{17, 24, 39}, 1.0);
  plot.y_ticks(ys, labels).y_limits(y + 0.4, 0.6);
  plot.title("Corrected paired comparison (95%)").x_label("Score difference from " + names[reference]).y_label("");
  return plot;
}

RPlot plot_bootstrap(const BootstrapResult& result, const StudentizedBootstrapResult* studentized,
                     const std::string& statistic_name) {
  if (result.replicates.empty()) throw std::invalid_argument("plot_bootstrap: no replicates");
  auto plot = RPlot::create();
  const std::size_t bins = std::clamp<std::size_t>(static_cast<std::size_t>(std::sqrt(result.replicates.size())), 5, 50);
  const auto [peak, width] = histogram_bars(plot, result.replicates, bins, RGBA{191, 219, 254});
  std::vector<std::pair<std::string, std::pair<double, double>>> rows{
      {"percentile", result.percentile_interval}, {"basic", result.basic_interval},
      {"normal", result.normal_interval}, {"BCa", result.bca_interval}};
  if (studentized) rows.push_back({"studentized", studentized->interval});
  const double step = 0.09 * peak;
  for (std::size_t k = 0; k < rows.size(); ++k) {
    const double y = peak * 1.08 + step * static_cast<double>(k);
    const RGBA   c = graphics::class_color(k);
    const auto [lo, hi] = rows[k].second;
    plot.segments({lo, lo, hi}, {y, y - step * 0.25, y - step * 0.25}, {hi, lo, hi}, {y, y + step * 0.25, y + step * 0.25}, c, 2.2);
  }
  plot.abline_v(result.estimate, RGBA{17, 24, 39}, 1.5);
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  for (std::size_t k = 0; k < rows.size(); ++k)
    labels.push_back(std::format("{}: [{}, {}]", rows[k].first, graphics::format_value(rows[k].second.first, 4),
                                 graphics::format_value(rows[k].second.second, 4))),
        colors.push_back(graphics::class_color(k));
  plot.legend(labels, colors);
  plot.title(std::format("Bootstrap distribution (B = {})", result.replicates.size()))
      .subtitle(std::format("estimate {}, bias {}, SE {}, {:.0f}% intervals", graphics::format_value(result.estimate, 4),
                            graphics::format_value(result.bias, 3), graphics::format_value(result.standard_error, 3),
                            100 * result.confidence_level))
      .x_label(statistic_name).y_label("Replicates");
  (void)width;
  return plot;
}

RPlot plot_permutation_null(const PermutationTestResult& result, Alternative alternative, const std::string& statistic_name) {
  if (result.null_distribution.empty()) throw std::invalid_argument("plot_permutation_null: empty null distribution");
  const double obs = result.observed, centre = result.null_mean;
  auto extreme = [&](double v) {
    switch (alternative) {
      case Alternative::Greater: return v >= obs;
      case Alternative::Less: return v <= obs;
      default: return std::abs(v - centre) >= std::abs(obs - centre);
    }
  };
  auto plot = RPlot::create();
  const std::size_t bins = std::clamp<std::size_t>(static_cast<std::size_t>(std::sqrt(result.null_distribution.size())), 10, 60);
  histogram_bars(plot, result.null_distribution, bins, RGBA{191, 219, 254}, extreme, RGBA{248, 113, 113, 0.9});
  plot.abline_v(obs, RGBA{17, 24, 39}, 2.0);
  if (alternative == Alternative::TwoSided) plot.abline_v(2 * centre - obs, RGBA{17, 24, 39, 0.4}, 1.2);
  plot.legend({"null distribution", "at least as extreme", "observed"}, {RGBA{191, 219, 254}, RGBA{248, 113, 113}, RGBA{17, 24, 39}});
  plot.title("Permutation null distribution")
      .subtitle(std::format("observed {}, p = {} from {} permutations", graphics::format_value(obs, 4),
                            graphics::format_value(result.p_value, 3), result.null_distribution.size()))
      .x_label(statistic_name).y_label("Permutations");
  return plot;
}

JackAfterBoot jackknife_after_bootstrap(const std::vector<double>& data,
                                        const std::function<double(const std::vector<double>&)>& statistic,
                                        std::size_t resamples, std::uint64_t seed, std::vector<double> probabilities) {
  const std::size_t n = data.size();
  if (n < 3) throw std::invalid_argument("jackknife_after_bootstrap: need at least three observations");
  const double theta = statistic(data);
  std::mt19937_64 gen(seed);
  std::uniform_int_distribution<std::size_t> pick(0, n - 1);
  std::vector<double> reps(resamples);
  std::vector<std::vector<bool>> uses(resamples, std::vector<bool>(n, false));
  std::vector<double> sample(n);
  for (std::size_t b = 0; b < resamples; ++b) {
    for (std::size_t i = 0; i < n; ++i) {
      const auto j = pick(gen);
      sample[i] = data[j], uses[b][j] = true;
    }
    reps[b] = statistic(sample) - theta;
  }
  // Jackknife values.
  std::vector<double> jack(n), rest;
  for (std::size_t i = 0; i < n; ++i) {
    rest.clear();
    for (std::size_t k = 0; k < n; ++k)
      if (k != i) rest.push_back(data[k]);
    jack[i] = statistic(rest);
  }
  const double jbar = std::accumulate(jack.begin(), jack.end(), 0.0) / static_cast<double>(n);
  std::vector<double> infl(n);
  double ss = 0;
  for (std::size_t i = 0; i < n; ++i) infl[i] = static_cast<double>(n - 1) * (jbar - jack[i]), ss += infl[i] * infl[i];
  const double sd = std::sqrt(ss / static_cast<double>(n - 1));
  JackAfterBoot r;
  r.probabilities = probabilities;
  for (auto& v : infl) v = sd > 0 ? v / sd : 0.0;
  r.influence = infl;
  auto sorted_all = reps;
  std::ranges::sort(sorted_all);
  r.quantiles.assign(probabilities.size(), std::vector<double>(n, std::numeric_limits<double>::quiet_NaN()));
  for (double p : probabilities) r.overall.push_back(quantile_sorted(sorted_all, p));
  for (std::size_t i = 0; i < n; ++i) {
    std::vector<double> without;
    for (std::size_t b = 0; b < resamples; ++b)
      if (!uses[b][i]) without.push_back(reps[b]);
    if (without.size() < 2) continue;
    std::ranges::sort(without);
    for (std::size_t q = 0; q < probabilities.size(); ++q) r.quantiles[q][i] = quantile_sorted(without, probabilities[q]);
  }
  return r;
}

RPlot plot_jackknife_after_bootstrap(const JackAfterBoot& result) {
  const std::size_t n = result.influence.size();
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return result.influence[a] < result.influence[b]; });
  auto plot = RPlot::create();
  double ymin = std::numeric_limits<double>::infinity();
  for (std::size_t q = 0; q < result.probabilities.size(); ++q) {
    std::vector<double> x, y;
    for (auto i : order)
      if (std::isfinite(result.quantiles[q][i])) x.push_back(result.influence[i]), y.push_back(result.quantiles[q][i]), ymin = std::min(ymin, y.back());
    const bool median = std::abs(result.probabilities[q] - 0.5) < 1e-12;
    plot.abline_h(result.overall[q], RGBA{156, 163, 175}, 0.8);
    plot.lines(x, y, median ? kValid : RGBA{37, 99, 235}, median ? 2.0 : 1.3).points(x, y, median ? kValid : RGBA{37, 99, 235}, 2.5);
  }
  // Number the influential observations (|influence| > 1) so they can be traced back.
  const double span = std::abs(ymin) * 0.15 + 1e-9;
  for (auto i : order)
    if (std::abs(result.influence[i]) > 1) plot.text(result.influence[i], ymin - span, std::to_string(i + 1), RGBA{75, 85, 99}, 10);
  std::string levels;
  for (double p : result.probabilities) levels += (levels.empty() ? "" : ", ") + graphics::format_value(100 * p, 3);
  plot.title("Jackknife-after-bootstrap").subtitle("quantiles (" + levels + "%) of the centred replicates omitting each observation")
      .x_label("Standardized jackknife influence").y_label("Replicate − estimate");
  return plot;
}

RPlot plot_stability_path(const StabilitySelectionResult& result, const std::vector<std::string>& names, double threshold,
                          bool log_x) {
  const std::size_t p = result.frequencies.cols();
  if (!names.empty() && names.size() != p) throw std::invalid_argument("plot_stability_path: one name per feature");
  std::vector<std::size_t> order(result.levels.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return result.levels[a] < result.levels[b]; });
  std::vector<double> lv;
  for (auto k : order) lv.push_back(result.levels[k]);
  const auto x = axis_values(lv, log_x);
  auto plot = RPlot::create();
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  std::size_t              shown = 0;
  // Unstable features first (grey), then stable ones in colour on top.
  for (int pass = 0; pass < 2; ++pass)
    for (std::size_t f = 0; f < p; ++f) {
      const bool stable = result.maximum_frequency[f] >= threshold;
      if (stable != (pass == 1)) continue;
      std::vector<double> y;
      for (auto k : order) y.push_back(result.frequencies(k, f));
      if (stable) {
        const RGBA c = graphics::class_color(shown++);
        plot.lines(x, y, c, 2.2);
        labels.push_back(names.empty() ? std::format("x{}", f + 1) : names[f]), colors.push_back(c);
      } else {
        plot.lines(x, y, RGBA{156, 163, 175, 0.7}, 1.0);
      }
    }
  plot.abline_h(threshold, RGBA{17, 24, 39}, 1.2);
  if (!labels.empty()) plot.legend(labels, colors);
  plot.y_limits(0, 1.02).title("Stability-selection path")
      .subtitle(std::format("{} of {} features reach the threshold {}", labels.size(), p, graphics::format_value(threshold, 3)))
      .x_label("Regularization level").y_label("Selection probability");
  if (log_x) log_ticks(plot, lv);
  return plot;
}

BiasVariance bias_variance(const std::vector<double>& truth,
                           const std::vector<std::vector<std::vector<double>>>& predictions, double noise_variance) {
  BiasVariance r;
  r.noise = noise_variance;
  const double m = static_cast<double>(truth.size());
  if (truth.empty()) throw std::invalid_argument("bias_variance: no test points");
  for (const auto& reps : predictions) {
    if (reps.size() < 2) throw std::invalid_argument("bias_variance: need at least two replicates per complexity");
    double b2 = 0, var = 0;
    for (std::size_t i = 0; i < truth.size(); ++i) {
      double mean = 0;
      for (const auto& rep : reps) {
        if (rep.size() != truth.size()) throw std::invalid_argument("bias_variance: one prediction per test point");
        mean += rep[i] / static_cast<double>(reps.size());
      }
      double v = 0;
      for (const auto& rep : reps) v += (rep[i] - mean) * (rep[i] - mean) / static_cast<double>(reps.size());
      b2 += (mean - truth[i]) * (mean - truth[i]) / m, var += v / m;
    }
    r.bias2.push_back(b2), r.variance.push_back(var), r.error.push_back(b2 + var + noise_variance);
  }
  return r;
}

RPlot plot_bias_variance(const std::vector<double>& complexity, const BiasVariance& result, const std::string& complexity_name) {
  if (complexity.size() != result.error.size()) throw std::invalid_argument("plot_bias_variance: one complexity per entry");
  auto plot = RPlot::create();
  plot.lines(complexity, result.bias2, "squared bias", graphics::class_color(0), 2.0);
  plot.lines(complexity, result.variance, "variance", graphics::class_color(3), 2.0);
  plot.lines(complexity, std::vector<double>(complexity.size(), result.noise), "noise", kGrey, 1.2);
  plot.lines(complexity, result.error, "expected error", RGBA{17, 24, 39}, 2.6);
  const auto best = static_cast<std::size_t>(std::ranges::min_element(result.error) - result.error.begin());
  plot.abline_v(complexity[best], kValid, 1.0);
  plot.title("Bias–variance decomposition")
      .subtitle(std::format("smallest expected error {} at {} = {}", graphics::format_value(result.error[best], 4),
                            complexity_name, graphics::format_value(complexity[best], 4)))
      .x_label(complexity_name).y_label("Squared error");
  return plot;
}

} // namespace datamunge::stats
