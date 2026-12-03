/// @file class_conditional_plots.cpp
/// @brief Class-conditional distribution and evidence plots (DataFrame marshalling and layout
///        over class_conditional_plots.h).

#include <datamunge/stats/class_conditional_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/class_conditional_plots.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

namespace {

void need(const dstruct::DataFrame& f, const std::vector<std::string>& cols, const char* who) {
  for (const auto& c : cols)
    if (!f.has_column(c)) throw std::invalid_argument(std::format("{}: missing column '{}'", who, c));
}

void add_unique(std::vector<std::string>& v, const std::string& s) {
  if (std::ranges::find(v, s) == v.end()) v.push_back(s);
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
  const graphics::detail::TextArray class_text(classes);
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
    const bool rug = o.data && o.data->has_column(p);
    std::vector<std::vector<double>> rug_x(rug ? classes.size() : 0);
    if (rug)
      for (std::size_t c = 0; c < classes.size(); ++c)
        for (std::size_t i = 0; i < o.data->nrows(); ++i) {
          const auto v = o.data->optional_double_at(p, i);
          const auto lab = o.data->optional_string_at(o.response, i);
          if (!v || !lab || *lab != classes[c]) continue;
          rug_x[c].push_back(*v);
        }
    const auto rug_views = graphics::detail::rows(rug_x);
    auto plot = RPlot::create();
    {
      graphics::detail::Builder b(plot);
      base::check(datamunge_stats_plot_class_density_panel(b.c(), class_text.data(), classes.size(), mean.data(), sd.data(),
                                                           rug ? rug_views.data() : nullptr, first, base::text(p)));
    }
    layout.add(plot);
    first = false;
  }
  for (const auto& p : categorical) {
    std::vector<std::string> levels;
    for (std::size_t i = 0; i < t.nrows(); ++i)
      if (t.string_at("predictor", i) == p) add_unique(levels, t.string_at("level", i));
    std::vector<std::size_t> bar_class, bar_level;
    std::vector<double> bar_probability;
    for (std::size_t i = 0; i < t.nrows(); ++i) {
      if (t.string_at("predictor", i) != p) continue;
      bar_class.push_back(cidx(t.string_at("class", i)));
      bar_level.push_back(static_cast<std::size_t>(std::ranges::find(levels, t.string_at("level", i)) - levels.begin()));
      bar_probability.push_back(t.double_at("probability", i));
    }
    const graphics::detail::TextArray level_text(levels);
    auto plot = RPlot::create();
    {
      graphics::detail::Builder b(plot);
      base::check(datamunge_stats_plot_class_level_panel(b.c(), class_text.data(), classes.size(), level_text.data(),
                                                         levels.size(), bar_class.data(), bar_level.data(),
                                                         bar_probability.data(), bar_probability.size(), first,
                                                         base::text(p)));
    }
    first = false;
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
  const graphics::detail::TextArray n(names);
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_evidence(builder.c(), n.data(), d.data(), d.size(), base::text(a), base::text(b)));
  return plot;
}

} // namespace datamunge::stats
