/// @file class_conditional_plots.cpp
/// @brief Class-conditional distribution and evidence plots.

#include <datamunge/stats/class_conditional_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

namespace {

void need(const dstruct::DataFrame& f, const std::vector<std::string>& cols, const char* who) {
  for (const auto& c : cols)
    if (!f.has_column(c)) throw std::invalid_argument(std::format("{}: missing column '{}'", who, c));
}

void add_unique(std::vector<std::string>& v, const std::string& s) {
  if (std::ranges::find(v, s) == v.end()) v.push_back(s);
}

RGBA class_colour(std::size_t c) {
  const auto& pal = graphics::class_palette();
  return pal[c % pal.size()];
}

} // namespace

RLayout plot_class_conditionals(const dstruct::DataFrame& g, const dstruct::DataFrame& t, const ClassConditionalOptions& o) {
  constexpr const char* who = "plot_class_conditionals";
  if (g.nrows() == 0 && t.nrows() == 0) throw std::invalid_argument("plot_class_conditionals: no predictors");
  if (g.nrows()) need(g, {"predictor", "class", "mean", "sd"}, who);
  if (t.nrows()) need(t, {"predictor", "class", "level", "probability"}, who);
  if (o.data && o.response.empty()) throw std::invalid_argument("plot_class_conditionals: data needs a response column");
  std::vector<std::string> classes, numeric, categorical;
  for (std::size_t i = 0; i < g.nrows(); ++i) add_unique(classes, g.string_at("class", i)), add_unique(numeric, g.string_at("predictor", i));
  for (std::size_t i = 0; i < t.nrows(); ++i) add_unique(classes, t.string_at("class", i)), add_unique(categorical, t.string_at("predictor", i));
  const auto cidx = [&](const std::string& c) { return static_cast<std::size_t>(std::ranges::find(classes, c) - classes.begin()); };
  const std::size_t panels = numeric.size() + categorical.size();
  const std::size_t cols = std::max<std::size_t>(1, std::min(o.columns, panels));
  auto layout = RLayout::create((panels + cols - 1) / cols, cols);
  bool first = true; // only the first panel carries the class legend
  for (const auto& p : numeric) {
    std::vector<double> mean(classes.size(), std::nan("")), sd(classes.size(), std::nan(""));
    for (std::size_t i = 0; i < g.nrows(); ++i)
      if (g.string_at("predictor", i) == p) {
        const std::size_t c = cidx(g.string_at("class", i));
        mean[c] = g.double_at("mean", i), sd[c] = g.double_at("sd", i);
        if (!(sd[c] > 0)) throw std::invalid_argument("plot_class_conditionals: sd must be positive");
      }
    double lo = INFINITY, hi = -INFINITY, peak = 0, var_sum = 0;
    std::size_t present = 0;
    for (std::size_t c = 0; c < classes.size(); ++c)
      if (!std::isnan(mean[c])) {
        lo = std::min(lo, mean[c] - 3.5 * sd[c]), hi = std::max(hi, mean[c] + 3.5 * sd[c]);
        peak = std::max(peak, 1.0 / (sd[c] * std::sqrt(2 * std::numbers::pi)));
        var_sum += sd[c] * sd[c], ++present;
      }
    auto plot = RPlot::create();
    std::vector<double> xs;
    for (int k = 0; k <= 240; ++k) xs.push_back(lo + (hi - lo) * k / 240.0);
    for (std::size_t c = 0; c < classes.size(); ++c) {
      if (std::isnan(mean[c])) continue;
      std::vector<double> ys;
      for (double x : xs) {
        const double z = (x - mean[c]) / sd[c];
        ys.push_back(std::exp(-0.5 * z * z) / (sd[c] * std::sqrt(2 * std::numbers::pi)));
      }
      if (first) plot.lines(xs, ys, classes[c], class_colour(c), 2.2);
      else plot.lines(xs, ys, class_colour(c), 2.2);
    }
    if (o.data && o.data->has_column(p)) {
      // Rug: one row of ticks per class below zero.
      const double h = 0.06 * peak;
      for (std::size_t c = 0; c < classes.size(); ++c) {
        std::vector<double> x0, y0, y1;
        for (std::size_t i = 0; i < o.data->nrows(); ++i) {
          const auto v = o.data->optional_double_at(p, i);
          const auto lab = o.data->optional_string_at(o.response, i);
          if (!v || !lab || *lab != classes[c]) continue;
          x0.push_back(*v), y0.push_back(-h * (static_cast<double>(c) + 1)), y1.push_back(-h * (static_cast<double>(c) + 0.25));
        }
        if (!x0.empty()) {
          RGBA col = class_colour(c);
          col.alpha = 0.6;
          plot.segments(x0, y0, x0, y1, col, 1.0);
        }
      }
    }
    double gap = 0;
    for (std::size_t a = 0; a < classes.size(); ++a)
      for (std::size_t b = a + 1; b < classes.size(); ++b)
        if (!std::isnan(mean[a]) && !std::isnan(mean[b])) gap = std::max(gap, std::abs(mean[a] - mean[b]));
    const double pooled = std::sqrt(var_sum / static_cast<double>(std::max<std::size_t>(1, present)));
    // Explicit ticks with significant figures: densities of large-unit predictors are tiny.
    const double step = std::pow(10.0, std::floor(std::log10(peak / 4)));
    const double nice = peak / 4 / step < 2 ? step : peak / 4 / step < 5 ? 2 * step : 5 * step;
    std::vector<double> at;
    std::vector<std::string> lab;
    for (double v = 0; v <= peak * 1.0001; v += nice) at.push_back(v), lab.push_back(std::format("{:.3g}", v));
    plot.y_ticks(at, lab);
    plot.title(p).subtitle(std::format("largest mean gap {} pooled SDs", graphics::format_value(gap / pooled, 3)))
        .x_label(p).y_label("density");
    layout.add(plot);
    first = false;
  }
  for (const auto& p : categorical) {
    std::vector<std::string> levels;
    for (std::size_t i = 0; i < t.nrows(); ++i)
      if (t.string_at("predictor", i) == p) add_unique(levels, t.string_at("level", i));
    auto plot = RPlot::create();
    const double w = 0.8 / static_cast<double>(classes.size());
    std::vector<bool> shown(classes.size(), false);
    for (std::size_t i = 0; i < t.nrows(); ++i) {
      if (t.string_at("predictor", i) != p) continue;
      const std::size_t c = cidx(t.string_at("class", i));
      const auto l = static_cast<double>(std::ranges::find(levels, t.string_at("level", i)) - levels.begin());
      const double x0 = l - 0.4 + w * static_cast<double>(c), v = t.double_at("probability", i);
      plot.polygon({x0, x0 + w, x0 + w, x0}, {0, 0, v, v}, class_colour(c), true);
      shown[c] = true;
    }
    std::vector<std::string> legend_names;
    std::vector<RGBA> legend_colours;
    for (std::size_t c = 0; c < classes.size(); ++c)
      if (shown[c]) legend_names.push_back(classes[c]), legend_colours.push_back(class_colour(c));
    if (first) plot.legend(legend_names, legend_colours);
    first = false;
    std::vector<double> pos;
    for (std::size_t l = 0; l < levels.size(); ++l) pos.push_back(static_cast<double>(l));
    plot.x_ticks(pos, levels).x_limits(-0.6, static_cast<double>(levels.size()) - 0.4).y_limits(0, 1)
        .title(p).subtitle("smoothed level probability per class").x_label("").y_label("P(level | class)");
    layout.add(plot);
  }
  layout.size(static_cast<int>(430 * cols), static_cast<int>(380 * ((panels + cols - 1) / cols))).fit_panels();
  return layout;
}

RPlot plot_evidence(const dstruct::DataFrame& terms, const std::string& a, const std::string& b) {
  need(terms, {"term", a, b}, "plot_evidence");
  std::vector<std::string> names;
  std::vector<double> d;
  for (std::size_t i = 0; i < terms.nrows(); ++i) {
    const auto name = terms.string_at("term", i);
    if (name == "log joint" || name == "posterior") continue;
    names.push_back(name);
    d.push_back(terms.double_at(a, i) - terms.double_at(b, i));
  }
  if (d.empty()) throw std::invalid_argument("plot_evidence: no additive terms");
  const RGBA ca{220, 38, 38}, cb{37, 99, 235};
  auto plot = RPlot::create();
  // Rows top to bottom: terms, then the total; row i sits at y = n - i.
  const std::size_t n = d.size();
  double cum = 0, lo = 0, hi = 0;
  std::vector<std::string> labels;
  for (std::size_t i = 0; i < n; ++i) {
    const double y = static_cast<double>(n - i), next = cum + d[i];
    plot.polygon({cum, next, next, cum}, {y - 0.35, y - 0.35, y + 0.35, y + 0.35}, d[i] >= 0 ? ca : cb, true);
    if (i + 1 < n) plot.segments({next}, {y - 0.35}, {next}, {y - 0.65}, kGrey, 1.0);
    plot.text(std::max(cum, next), y, std::format("  {:+.2f}", d[i]), kInk, 11, 0.0);
    cum = next, lo = std::min(lo, cum), hi = std::max(hi, cum);
  }
  plot.polygon({0, cum, cum, 0}, {-0.35, -0.35, 0.35, 0.35}, cum >= 0 ? ca : cb, true);
  plot.text(std::max(0.0, cum), 0, std::format("  {:+.2f}", cum), kInk, 11, 0.0);
  plot.abline_v(0.0, kInk, 1.0);
  std::vector<double> at;
  for (std::size_t i = 0; i < n; ++i) at.push_back(static_cast<double>(n - i)), labels.push_back(names[i]);
  at.push_back(0), labels.push_back("log posterior odds");
  // Headroom above the first bar keeps the top-right legend clear of the bars and labels.
  plot.y_ticks(at, labels).y_limits(-0.7, static_cast<double>(n) + 1.9);
  const double pad = 0.18 * std::max(1e-9, hi - lo);
  plot.x_limits(lo - 0.05 * pad, hi + pad);
  plot.legend({"favours " + a, "favours " + b}, {ca, cb});
  plot.title(std::format("Evidence for {} against {}", a, b))
      .subtitle(std::format("log odds {} : {} = {} (posterior ratio {})", a, b, graphics::format_value(cum, 3),
                            graphics::format_value(std::exp(cum), 3)))
      .x_label("cumulative log odds").y_label("");
  fit_row_labels(plot, labels, true);
  return plot;
}

} // namespace datamunge::stats
