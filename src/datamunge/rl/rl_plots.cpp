/// @file rl_plots.cpp
/// @brief Reinforcement-learning figures from plain numbers.

#include <datamunge/rl/rl_plots.hpp>

#include <datamunge/plot/generative_monitors.hpp>
#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace datamunge::rl {

namespace g = graphics;

namespace {
const std::vector<g::RGBA> kSeries{{37, 99, 235}, {234, 88, 12}, {22, 163, 74}, {147, 51, 234}, {219, 39, 119}, {13, 148, 136}};
const g::RGBA kWall{51, 65, 85}, kInk{30, 41, 59};

// Cell (r, c) spans x in [c, c + 1] and y in [rows − r − 1, rows − r].
double cx(const GridMap& m, std::size_t s) { return static_cast<double>(s % static_cast<std::size_t>(m.cols)) + 0.5; }
double cy(const GridMap& m, std::size_t s) { return m.rows - static_cast<double>(s / static_cast<std::size_t>(m.cols)) - 0.5; }

void check_map(const GridMap& m, std::size_t n, const char* what) {
  if (m.rows <= 0 || m.cols <= 0 || m.cells.size() != static_cast<std::size_t>(m.rows) * static_cast<std::size_t>(m.cols))
    throw std::invalid_argument(std::string(what) + ": malformed grid");
  if (n != m.cells.size()) throw std::invalid_argument(std::string(what) + ": one entry per grid cell");
}

void frame(g::RPlot& p, const GridMap& m) {
  p.x_limits(0, m.cols).y_limits(0, m.rows).hide_axes();
  // Outline of the grid.
  p.lines({0, double(m.cols), double(m.cols), 0, 0}, {0, 0, double(m.rows), double(m.rows), 0}, "", kWall, 1.2);
}

g::RGBA text_on(g::RGBA bg) { return 0.299 * bg.r + 0.587 * bg.g + 0.114 * bg.b < 140 ? g::RGBA{255, 255, 255} : kInk; }

// Fills the cells: walls dark, others coloured by `fill` (or white), special glyphs written.
template <class Fill>
void cells(g::RPlot& p, const GridMap& m, Fill fill, bool glyphs) {
  for (std::size_t s = 0; s < m.cells.size(); ++s) {
    const double x = cx(m, s) - 0.5, y = cy(m, s) - 0.5;
    const g::RGBA c = m.wall(s) ? kWall : fill(s);
    p.rectangles({x}, {y}, {x + 1}, {y + 1}, "", c);
    if (glyphs && !m.wall(s) && m.cells[s] != '.') {
      const std::string label = m.cells[s] == 'G' ? "goal" : m.cells[s] == 'S' ? "start" : std::string(1, m.cells[s]);
      p.text(x + 0.05, y + 0.12, label, text_on(c), 9, 0.0);
    }
  }
  // Thin grid lines.
  for (int c = 1; c < m.cols; ++c) p.lines({double(c), double(c)}, {0, double(m.rows)}, "", g::RGBA{148, 163, 184, 0.6}, 0.6);
  for (int r = 1; r < m.rows; ++r) p.lines({0, double(m.cols)}, {double(r), double(r)}, "", g::RGBA{148, 163, 184, 0.6}, 0.6);
}

std::string fixed(double v, int digits) { return std::format("{:.{}f}", v, digits); }

g::RPlot value_map(const GridMap& m, const std::vector<double>& v, const g::ColorScale& scale, const GridPlotOptions& o,
                   const std::vector<std::string>& labels) {
  auto p = g::RPlot::create();
  cells(p, m, [&](std::size_t s) { return std::isfinite(v[s]) ? scale(v[s]) : scale.missing; }, true);
  if (o.annotate)
    for (std::size_t s = 0; s < v.size(); ++s)
      if (!m.wall(s) && std::isfinite(v[s])) p.text(cx(m, s), cy(m, s) - 0.12, labels[s], text_on(scale(v[s])), 10);
  frame(p, m);
  return p;
}
}  // namespace

GridMap GridMap::parse(const std::string& text) {
  GridMap m;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    std::vector<char> row;
    std::istringstream ls(line);
    std::string glyph;
    while (ls >> glyph) row.push_back(glyph == "A" ? 'S' : glyph[0]);
    if (row.empty()) continue;
    if (m.rows > 0 && static_cast<int>(row.size()) != m.cols) throw std::invalid_argument("GridMap::parse: rows of different lengths");
    m.cols = static_cast<int>(row.size());
    ++m.rows;
    m.cells.insert(m.cells.end(), row.begin(), row.end());
  }
  if (m.rows == 0) throw std::invalid_argument("GridMap::parse: empty grid");
  return m;
}

g::RLayout plot_learning_curves(const std::vector<LearningCurve>& curves, const LearningCurveOptions& o) {
  if (curves.empty()) throw std::invalid_argument("plot_learning_curves: no curves");
  if (o.window == 0) throw std::invalid_argument("plot_learning_curves: window must be positive");
  const bool lengths = !curves.front().lengths.empty();
  for (const auto& c : curves) {
    if (c.returns.empty()) throw std::invalid_argument("plot_learning_curves: an agent has no seeds");
    if (c.lengths.empty() == lengths) throw std::invalid_argument("plot_learning_curves: give lengths for every agent or none");
    for (const auto& s : c.returns)
      if (s.empty() || s.size() != c.returns.front().size()) throw std::invalid_argument("plot_learning_curves: ragged or empty seeds");
    if (lengths && (c.lengths.size() != c.returns.size()))
      throw std::invalid_argument("plot_learning_curves: one length series per seed");
    for (const auto& s : c.lengths)
      if (s.size() != c.returns.front().size()) throw std::invalid_argument("plot_learning_curves: lengths and returns differ in length");
  }
  const auto panel = [&](bool returns) {
    auto p = g::RPlot::create();
    std::string sub;
    bool clamped = false;
    for (std::size_t k = 0; k < curves.size(); ++k) {
      const auto& seeds = returns ? curves[k].returns : curves[k].lengths;
      const std::size_t n = seeds.front().size(), m = seeds.size();
      std::vector<std::vector<double>> smooth;
      for (const auto& s : seeds) smooth.push_back(g::moving_average(s, std::min(o.window, n)));
      std::vector<double> x(n), mean(n), lo(n), hi(n);
      for (std::size_t t = 0; t < n; ++t) {
        x[t] = static_cast<double>(t + 1);
        double s1 = 0, s2 = 0, mn = 1e300, mx = -1e300;
        for (const auto& s : smooth) s1 += s[t], s2 += s[t] * s[t], mn = std::min(mn, s[t]), mx = std::max(mx, s[t]);
        mean[t] = s1 / double(m);
        const double sd = m > 1 ? std::sqrt(std::max(0.0, (s2 - double(m) * mean[t] * mean[t]) / double(m - 1))) : 0.0;
        const double half = o.band == SeedBand::StdError ? sd / std::sqrt(double(m)) : sd;
        lo[t] = o.band == SeedBand::MinMax ? mn : mean[t] - half;
        hi[t] = o.band == SeedBand::MinMax ? mx : mean[t] + half;
      }
      if (returns && std::isfinite(o.return_limits[0]) && std::isfinite(o.return_limits[1]))
        for (auto* v : {&mean, &lo, &hi})
          for (auto& y : *v) {
            const double z = std::clamp(y, o.return_limits[0], o.return_limits[1]);
            clamped |= z != y, y = z;
          }
      const auto c = kSeries[k % kSeries.size()];
      p.ribbon(x, lo, hi, g::RGBA{c.r, c.g, c.b, 0.2});
      p.lines(x, mean, curves[k].name, c, 2.0);
      if (returns) {
        // Mean over the final window of raw episodes, across seeds.
        const std::size_t w = std::min(o.window, n);
        double tail = 0;
        for (const auto& s : seeds) tail += std::accumulate(s.end() - static_cast<std::ptrdiff_t>(w), s.end(), 0.0) / double(w);
        sub += std::format("{}{} {}", sub.empty() ? "" : ", ", curves[k].name, g::format_value(tail / double(m), 1));
      }
    }
    const char* band = o.band == SeedBand::StdDev ? "± 1 SD" : o.band == SeedBand::StdError ? "± 1 SE" : "min–max";
    p.x_label(o.x_label).y_label(returns ? "episode return" : "episode length");
    if (returns && std::isfinite(o.return_limits[0]) && std::isfinite(o.return_limits[1])) p.y_limits(o.return_limits[0], o.return_limits[1]);
    p.title(std::format("{} ({}, {} seeds)", returns ? "Return" : "Length", band, curves.front().returns.size()));
    const std::size_t w = std::min(o.window, curves.front().returns.front().size());
    p.subtitle(returns ? std::format("{}-episode average; last {}: {}{}", o.window, w, sub, clamped ? std::format("; clamped at {}", g::format_value(o.return_limits[0], 3)) : "")
                       : std::format("{}-episode average", o.window));
    return p;
  };
  auto layout = g::RLayout::create(1, lengths ? 2 : 1);
  layout.add(panel(true));
  if (lengths) layout.add(panel(false));
  layout.title(o.title).size(lengths ? 1100 : 760, 460).fit_panels();
  return layout;
}

g::RPlot plot_grid_values(const GridMap& m, const std::vector<double>& v, const GridPlotOptions& o) {
  check_map(m, v.size(), "plot_grid_values");
  double lo = 1e300, hi = -1e300;
  for (std::size_t s = 0; s < v.size(); ++s)
    if (!m.wall(s) && std::isfinite(v[s])) lo = std::min(lo, v[s]), hi = std::max(hi, v[s]);
  if (lo > hi) throw std::invalid_argument("plot_grid_values: no finite values on open cells");
  const auto scale = g::ColorScale::sequential(lo, hi > lo ? hi : lo + 1, o.palette);
  std::vector<std::string> labels;
  for (double x : v) labels.push_back(fixed(x, o.digits));
  auto p = value_map(m, v, scale, o, labels);
  g::add_color_bar(p, scale, {.label = o.value_label, .digits = o.digits});
  p.title(o.title).subtitle(std::format("values from {} to {}", g::format_value(lo, o.digits), g::format_value(hi, o.digits)));
  return p;
}

std::vector<std::vector<double>> greedy_probabilities(const std::vector<std::vector<double>>& q, double tol) {
  if (q.empty() || q.front().empty()) throw std::invalid_argument("greedy_probabilities: empty table");
  std::vector<std::vector<double>> p;
  for (const auto& row : q) {
    if (row.size() != q.front().size()) throw std::invalid_argument("greedy_probabilities: ragged table");
    std::vector<double> r(row.size(), 0.0);
    if (!std::all_of(row.begin(), row.end(), [](double x) { return std::isfinite(x); })) {
      p.push_back(std::move(r));
      continue;
    }
    const double mx = *std::max_element(row.begin(), row.end());
    double k = 0;
    for (std::size_t a = 0; a < row.size(); ++a) k += r[a] = row[a] >= mx - tol;
    for (auto& x : r) x /= k;
    p.push_back(std::move(r));
  }
  return p;
}

g::RPlot plot_grid_policy(const GridMap& m, const std::vector<std::vector<double>>& prob, const std::vector<std::array<int, 2>>& moves,
                          const std::string& title) {
  check_map(m, prob.size(), "plot_grid_policy");
  auto p = g::RPlot::create();
  cells(p, m, [&](std::size_t s) { return m.cells[s] == 'G' ? g::RGBA{220, 252, 231} : m.cells[s] == '.' || m.cells[s] == 'S' ? g::RGBA{255, 255, 255} : g::RGBA{254, 226, 226}; }, true);
  std::size_t shown = 0, deterministic = 0;
  for (std::size_t s = 0; s < prob.size(); ++s) {
    if (prob[s].size() != moves.size()) throw std::invalid_argument("plot_grid_policy: one probability per move");
    for (double x : prob[s])
      if (!(x >= 0) || !std::isfinite(x)) throw std::invalid_argument("plot_grid_policy: probabilities must be finite and non-negative");
    if (m.wall(s) || m.cells[s] == 'G' || *std::max_element(prob[s].begin(), prob[s].end()) <= 0) continue;
    ++shown;
    if (*std::max_element(prob[s].begin(), prob[s].end()) > 0.99) ++deterministic;
    for (std::size_t a = 0; a < moves.size(); ++a) {
      if (prob[s][a] <= 0.01) continue;
      const double len = 0.42 * prob[s][a];
      p.arrows({cx(m, s)}, {cy(m, s)}, {moves[a][1] * len}, {-moves[a][0] * len}, 0.4, g::RGBA{37, 99, 235}, 1.8);
    }
  }
  frame(p, m);
  p.title(title).subtitle(std::format("{} of {} cells deterministic", deterministic, shown));
  return p;
}

g::RLayout plot_grid_q_values(const GridMap& m, const std::vector<std::vector<double>>& q, const std::vector<std::string>& names,
                              const GridPlotOptions& o) {
  check_map(m, q.size(), "plot_grid_q_values");
  const std::size_t A = q.front().size();
  if (A == 0 || (!names.empty() && names.size() != A)) throw std::invalid_argument("plot_grid_q_values: one name per action");
  double lo = 1e300, hi = -1e300;
  for (std::size_t s = 0; s < q.size(); ++s) {
    if (q[s].size() != A) throw std::invalid_argument("plot_grid_q_values: ragged table");
    if (!m.wall(s))
      for (double x : q[s])
        if (std::isfinite(x)) lo = std::min(lo, x), hi = std::max(hi, x);
  }
  if (lo > hi) throw std::invalid_argument("plot_grid_q_values: no finite values");
  const auto scale = g::ColorScale::sequential(lo, hi > lo ? hi : lo + 1, o.palette);
  const auto greedy = greedy_probabilities(q);
  auto layout = g::RLayout::create((A + 1) / 2, std::min<std::size_t>(A, 2));
  for (std::size_t a = 0; a < A; ++a) {
    std::vector<double> v;
    std::vector<std::string> labels;
    for (const auto& row : q) v.push_back(row[a]), labels.push_back(fixed(row[a], o.digits));
    auto p = value_map(m, v, scale, o, labels);
    std::size_t best = 0;
    for (std::size_t s = 0; s < q.size(); ++s)
      if (!m.wall(s) && m.cells[s] != 'G' && greedy[s][a] > 0) {
        ++best;
        const double x = cx(m, s) - 0.5, y = cy(m, s) - 0.5;
        p.lines({x + 0.06, x + 0.94, x + 0.94, x + 0.06, x + 0.06}, {y + 0.06, y + 0.06, y + 0.94, y + 0.94, y + 0.06}, "", kInk, 2.0);
      }
    g::add_color_bar(p, scale, {.label = o.value_label, .digits = o.digits});
    p.title(names.empty() ? std::format("action {}", a) : names[a]).subtitle(std::format("greedy in {} cells (outlined)", best));
    layout.add(p);
  }
  layout.title(o.title).size(1100, 60 + 300 * static_cast<int>((A + 1) / 2));
  return layout;
}

g::RPlot plot_q_value_bars(const std::vector<std::string>& states, const std::vector<std::vector<double>>& q, const std::vector<std::string>& actions,
                           const std::string& title) {
  if (states.empty() || states.size() != q.size()) throw std::invalid_argument("plot_q_value_bars: one row per state");
  const std::size_t A = actions.size();
  if (A == 0) throw std::invalid_argument("plot_q_value_bars: no actions");
  for (const auto& r : q)
    if (r.size() != A) throw std::invalid_argument("plot_q_value_bars: one value per action");
  const auto greedy = greedy_probabilities(q);
  auto p = g::RPlot::create();
  const double w = 0.8 / double(A);
  for (std::size_t a = 0; a < A; ++a) {
    std::vector<double> x, y;
    for (std::size_t s = 0; s < q.size(); ++s) x.push_back(double(s) - 0.4 + w * (double(a) + 0.5)), y.push_back(q[s][a]);
    p.bars(x, y, actions[a], kSeries[a % kSeries.size()], w * 0.92);
    for (std::size_t s = 0; s < q.size(); ++s)
      if (greedy[s][a] > 0) {
        const double l = x[s] - 0.46 * w, r = x[s] + 0.46 * w;
        p.lines({l, l, r, r, l}, {0, y[s], y[s], 0, 0}, "", kInk, 1.6);
      }
  }
  std::vector<double> ticks;
  for (std::size_t s = 0; s < states.size(); ++s) ticks.push_back(double(s));
  p.x_ticks(ticks, states).x_label("state").y_label("action value").title(title).subtitle("greedy action outlined");
  return p;
}

g::RPlot plot_state_visits(const GridMap& m, const std::vector<double>& counts, const std::string& title) {
  check_map(m, counts.size(), "plot_state_visits");
  double total = 0, hi = 0;
  std::size_t open = 0, visited = 0;
  std::vector<double> lg;
  std::vector<std::string> labels;
  for (std::size_t s = 0; s < counts.size(); ++s) {
    if (!(counts[s] >= 0) || !std::isfinite(counts[s])) throw std::invalid_argument("plot_state_visits: counts must be finite and non-negative");
    lg.push_back(std::log10(1 + counts[s]));
    labels.push_back(counts[s] >= 1e4 ? std::format("{:.2g}", counts[s]) : std::format("{:.0f}", counts[s]));
    if (m.wall(s)) continue;
    ++open, total += counts[s], visited += counts[s] > 0, hi = std::max(hi, lg.back());
  }
  const auto scale = g::ColorScale::sequential(0, std::max(hi, 1.0), {{255, 255, 255}, {191, 219, 254}, {59, 130, 246}, {30, 58, 138}});
  auto p = value_map(m, lg, scale, {}, labels);
  std::vector<double> ticks;
  for (int k = 0; k <= static_cast<int>(std::floor(std::max(hi, 1.0))); ++k) ticks.push_back(k);
  g::add_color_bar(p, scale, {.label = "log10(1 + visits)", .ticks = ticks, .digits = 0});
  p.title(title).subtitle(std::format("{} of {} open cells visited; {:.0f} visits", visited, open, total));
  return p;
}

g::RPlot plot_grid_trajectories(const GridMap& m, const std::vector<std::vector<std::size_t>>& paths, const std::vector<std::string>& names,
                                const std::string& title) {
  check_map(m, m.cells.size(), "plot_grid_trajectories");
  if (paths.empty()) throw std::invalid_argument("plot_grid_trajectories: no paths");
  if (!names.empty() && names.size() != paths.size()) throw std::invalid_argument("plot_grid_trajectories: one name per path");
  auto p = g::RPlot::create();
  cells(p, m, [&](std::size_t s) { return m.cells[s] == 'G' ? g::RGBA{220, 252, 231} : m.cells[s] == '.' || m.cells[s] == 'S' ? g::RGBA{255, 255, 255} : g::RGBA{254, 226, 226}; }, true);
  std::string sub;
  const auto cols = static_cast<std::size_t>(m.cols);
  for (std::size_t k = 0; k < paths.size(); ++k) {
    const auto& path = paths[k];
    if (path.empty()) throw std::invalid_argument("plot_grid_trajectories: empty path");
    // Offset each path slightly so overlapping paths stay visible.
    const double off = paths.size() > 1 ? 0.22 * (double(k) / double(paths.size() - 1) - 0.5) : 0.0;
    std::vector<double> x, y;
    const auto flush = [&] {
      if (x.size() > 1) p.lines(x, y, "", kSeries[k % kSeries.size()], 2.2);
      x.clear(), y.clear();
    };
    std::size_t start_state = path.front();
    for (std::size_t t = 0; t < path.size(); ++t) {
      const std::size_t s = path[t];
      if (s >= m.cells.size()) throw std::invalid_argument("plot_grid_trajectories: state outside the grid");
      if (t > 0) {
        const std::size_t a = path[t - 1];
        const long dr = std::labs(long(a / cols) - long(s / cols)), dc = std::labs(long(a % cols) - long(s % cols));
        if (dr + dc > 1) {
          if (s != start_state) throw std::invalid_argument("plot_grid_trajectories: a move between non-adjacent cells");
          flush();  // a reset to the start (e.g. falling off a cliff) breaks the line
        }
      }
      x.push_back(cx(m, s) + off), y.push_back(cy(m, s) + off);
    }
    flush();
    const auto c = kSeries[k % kSeries.size()];
    const std::string name = names.empty() ? std::format("rollout {}", k + 1) : names[k];
    p.points({cx(m, path.front()) + off}, {cy(m, path.front()) + off}, "", c, 7);
    p.points({cx(m, path.back()) + off}, {cy(m, path.back()) + off}, name, c, 11);
    sub += std::format("{}{}: {} step{}", sub.empty() ? "" : "; ", name, path.size() - 1, path.size() == 2 ? "" : "s");
  }
  frame(p, m);
  p.y_limits(0, m.rows + 0.25 + 0.3 * double(paths.size()));  // headroom for the legend
  p.title(title).subtitle(sub);
  return p;
}

g::RLayout plot_state_traces(const std::vector<std::vector<std::vector<double>>>& rollouts, const std::vector<std::string>& names, double dt,
                             const std::string& title, const std::vector<std::string>& rollout_names) {
  if (rollouts.empty()) throw std::invalid_argument("plot_state_traces: no rollouts");
  if (!rollout_names.empty() && rollout_names.size() != rollouts.size()) throw std::invalid_argument("plot_state_traces: one name per rollout");
  if (!(dt > 0)) throw std::invalid_argument("plot_state_traces: dt must be positive");
  const std::size_t J = names.size();
  if (J == 0) throw std::invalid_argument("plot_state_traces: no variables");
  for (const auto& r : rollouts) {
    if (r.empty()) throw std::invalid_argument("plot_state_traces: empty rollout");
    for (const auto& row : r)
      if (row.size() != J) throw std::invalid_argument("plot_state_traces: one value per variable");
  }
  auto layout = g::RLayout::create((J + 1) / 2, std::min<std::size_t>(J, 2));
  for (std::size_t j = 0; j < J; ++j) {
    auto p = g::RPlot::create();
    for (std::size_t k = 0; k < rollouts.size(); ++k) {
      std::vector<double> x, y;
      for (std::size_t t = 0; t < rollouts[k].size(); ++t) x.push_back(double(t) * dt), y.push_back(rollouts[k][t][j]);
      p.lines(x, y, j == 0 ? (rollout_names.empty() ? std::format("rollout {}", k + 1) : rollout_names[k]) : "", kSeries[k % kSeries.size()], 1.8);
    }
    p.title(names[j]).x_label(dt == 1.0 ? "step" : "time").y_label(names[j]);
    layout.add(p);
  }
  layout.title(title).size(1100, 60 + 340 * static_cast<int>((J + 1) / 2)).fit_panels();
  return layout;
}

g::RLayout plot_training_monitors(const std::vector<TrainingMonitor>& monitors, std::size_t window, const std::string& title,
                                  std::size_t max_points) {
  if (monitors.empty()) throw std::invalid_argument("plot_training_monitors: no monitors");
  if (window == 0) throw std::invalid_argument("plot_training_monitors: window must be positive");
  if (max_points < 2) throw std::invalid_argument("plot_training_monitors: max_points must be at least 2");
  auto layout = g::RLayout::create((monitors.size() + 1) / 2, std::min<std::size_t>(monitors.size(), 2));
  for (std::size_t k = 0; k < monitors.size(); ++k) {
    const auto& m = monitors[k];
    const std::size_t n = m.values.size();
    if (n == 0 || n != m.steps.size()) throw std::invalid_argument("plot_training_monitors: one step per value");
    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(m.values[i]) || (m.log10 && m.values[i] < 0)) throw std::invalid_argument("plot_training_monitors: bad value in " + m.name);
      if (i > 0 && !(m.steps[i] > m.steps[i - 1])) throw std::invalid_argument("plot_training_monitors: steps must increase");
    }
    const auto tr = [&](double v) {
      if (!m.log10) return v;
      if (!(v > 0)) throw std::invalid_argument("plot_training_monitors: an average of zero on the log panel " + m.name);
      return std::log10(v);
    };
    const std::size_t w = std::min(window, n);
    const auto smooth = g::moving_average(m.values, w);
    // Bin consecutive values when there are too many to draw.
    const std::size_t bins = std::min(n, max_points);
    std::vector<double> bx, braw, bsmooth;
    for (std::size_t b = 0; b < bins; ++b) {
      const std::size_t lo = b * n / bins, hi = (b + 1) * n / bins;
      double s = 0;
      for (std::size_t i = lo; i < hi; ++i) s += m.values[i];
      bx.push_back(m.steps[hi - 1]), braw.push_back(tr(s / double(hi - lo))), bsmooth.push_back(tr(smooth[hi - 1]));
    }
    const auto c = kSeries[k % kSeries.size()];
    auto p = g::RPlot::create();
    if (w > 1) p.lines(bx, braw, "", g::RGBA{c.r, c.g, c.b, 0.3}, 0.8);
    p.lines(bx, bsmooth, "", c, 2.0);
    const double first = std::accumulate(m.values.begin(), m.values.begin() + static_cast<std::ptrdiff_t>(w), 0.0) / double(w);
    const double last = std::accumulate(m.values.end() - static_cast<std::ptrdiff_t>(w), m.values.end(), 0.0) / double(w);
    p.title(m.name).x_label("step").y_label(m.log10 ? "log10 " + m.name : m.name);
    p.subtitle(std::format("mean of first {} {}, of last {} {}", w, g::format_value(first, 3), w, g::format_value(last, 3)));
    layout.add(p);
  }
  layout.title(title).size(1100, 60 + 330 * static_cast<int>((monitors.size() + 1) / 2)).fit_panels();
  return layout;
}

g::RPlot plot_search_tree(const std::vector<SearchTreeNode>& nodes, const SearchTreeOptions& o) {
  if (nodes.empty() || nodes.front().parent != -1) throw std::invalid_argument("plot_search_tree: node 0 must be the root");
  const std::size_t n = nodes.size();
  std::vector<std::vector<std::size_t>> kids(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& v = nodes[i];
    if (!(v.visits >= 0) || !std::isfinite(v.visits)) throw std::invalid_argument("plot_search_tree: visits must be finite and non-negative");
    if (!(v.value >= -1 && v.value <= 1)) throw std::invalid_argument("plot_search_tree: values must lie in [-1, 1]");
    if (i > 0) {
      if (v.parent < 0 || static_cast<std::size_t>(v.parent) >= i) throw std::invalid_argument("plot_search_tree: parents must precede children");
      kids[static_cast<std::size_t>(v.parent)].push_back(i);
    }
  }
  // Choose the drawn children: most visited first, then shown in their original order.
  std::vector<std::vector<std::size_t>> shown(n);
  std::vector<std::size_t> hidden(n, 0);
  std::vector<int> depth(n, 0);
  std::vector<std::size_t> order{0};
  for (std::size_t q = 0; q < order.size(); ++q) {
    const std::size_t i = order[q];
    if (depth[i] >= o.max_depth) {
      hidden[i] = 0;
      continue;
    }
    auto c = kids[i];
    std::erase_if(c, [&](std::size_t k) { return nodes[k].visits < o.min_visits; });
    std::stable_sort(c.begin(), c.end(), [&](std::size_t a, std::size_t b) { return nodes[a].visits > nodes[b].visits; });
    if (c.size() > o.max_children) c.resize(o.max_children);
    std::sort(c.begin(), c.end());
    hidden[i] = kids[i].size() - c.size();
    for (auto k : c) depth[k] = depth[i] + 1, order.push_back(k);
    shown[i] = std::move(c);
  }
  // Tidy layout: leaves at consecutive x, parents centred over their children.
  std::vector<double> x(n, 0);
  double next = 0;
  const auto place = [&](auto&& self, std::size_t i) -> void {
    if (shown[i].empty()) {
      x[i] = next++;
      return;
    }
    for (auto k : shown[i]) self(self, k);
    x[i] = (x[shown[i].front()] + x[shown[i].back()]) / 2;
  };
  place(place, 0);
  const double root_visits = std::max(nodes[0].visits, 1.0);
  auto p = g::RPlot::create();
  const auto scale = g::ColorScale::diverging(-1, 1, 0, {{220, 38, 38}, {255, 255, 255}, {37, 99, 235}});
  for (auto i : order)
    for (auto k : shown[i]) {
      const double w = 0.8 + 6.0 * nodes[k].visits / root_visits;
      p.lines({x[i], x[k]}, {-double(depth[i]), -double(depth[k])}, "", g::RGBA{100, 116, 139, 0.7}, w);
      p.text(x[i] + 0.55 * (x[k] - x[i]) + 0.08, -(depth[i] + 0.55), nodes[k].label, g::RGBA{30, 41, 59}, 10, 0.0);
    }
  int max_d = 0;
  for (auto i : order) {
    max_d = std::max(max_d, depth[i]);
    const double size = 8 + 18 * std::sqrt(nodes[i].visits / root_visits);
    p.points({x[i]}, {-double(depth[i])}, "", g::RGBA{51, 65, 85}, size + 2);
    p.points({x[i]}, {-double(depth[i])}, "", scale(nodes[i].value), size);
    p.text(x[i], -(depth[i] + 0.36), std::format("{:.0f} | {:+.2f}", nodes[i].visits, nodes[i].value), g::RGBA{30, 41, 59}, 9);
    if (hidden[i] > 0) p.text(x[i] + 0.3, -double(depth[i]) + 0.1, std::format("+{} more", hidden[i]), g::RGBA{100, 116, 139}, 9, 0.0);
  }
  g::add_color_bar(p, scale, {.label = "value (root player)", .ticks = {-1, 0, 1}, .digits = 0});
  p.x_limits(-0.6, std::max(next - 0.4, 0.6) + 0.9).y_limits(-(max_d + 0.6), 0.4).hide_axes().title(o.title);
  p.subtitle(std::format("root visits {:.0f}; {} of {} nodes drawn; labels: visits | value", nodes[0].visits, order.size(), n));
  return p;
}

g::RLayout plot_replay_distributions(const std::vector<double>& pr, const std::vector<double>& ret, std::size_t bins, const std::string& label,
                                     const std::string& title) {
  if (pr.empty() || pr.size() != ret.size()) throw std::invalid_argument("plot_replay_distributions: one return per priority");
  if (bins == 0) throw std::invalid_argument("plot_replay_distributions: bins must be positive");
  double total = 0;
  for (std::size_t i = 0; i < pr.size(); ++i) {
    if (!(pr[i] > 0) || !std::isfinite(pr[i])) throw std::invalid_argument("plot_replay_distributions: priorities must be positive and finite");
    if (!std::isfinite(ret[i])) throw std::invalid_argument("plot_replay_distributions: returns must be finite");
    total += pr[i];
  }
  const double n = double(pr.size());
  // Left: log10 priority histogram, as shares of transitions.
  std::vector<double> lp;
  for (double p : pr) lp.push_back(std::log10(p));
  const auto [plo, phi] = std::ranges::minmax(lp);
  const auto edges = [&](double lo, double hi) {
    if (hi <= lo) lo -= 0.5, hi += 0.5;
    return std::pair{lo, (hi - lo) / double(bins)};
  };
  const auto [l0, lw] = edges(plo, phi);
  std::vector<double> lx(bins), ly(bins, 0);
  for (std::size_t b = 0; b < bins; ++b) lx[b] = l0 + (double(b) + 0.5) * lw;
  for (double v : lp) ly[std::min(bins - 1, static_cast<std::size_t>((v - l0) / lw))] += 1 / n;
  auto left = g::RPlot::create();
  left.bars(lx, ly, "", kSeries[0], lw * 0.95);
  std::vector<double> sorted = pr;
  std::ranges::sort(sorted, std::greater{});
  const std::size_t top = std::max<std::size_t>(1, pr.size() / 10);
  const double top_mass = std::accumulate(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(top), 0.0) / total;
  left.title("Priorities").x_label("log10 priority").y_label("share of stored transitions");
  left.subtitle(std::format("{} transitions; the top {} hold {}% of the sampling mass", pr.size(), top, g::format_value(100 * top_mass, 1)));
  // Right: stored share vs sampling-weighted share of the quantity; one bar per value when the
  // quantity takes few distinct values (e.g. rewards), otherwise histogram bins.
  std::vector<double> distinct(ret);
  std::ranges::sort(distinct);
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  const bool categorical = distinct.size() <= 12;
  const std::size_t nb = categorical ? distinct.size() : bins;
  const auto [rlo, rhi] = std::ranges::minmax(ret);
  const auto [r0, rw] = edges(rlo, rhi);
  const auto bin_of = [&](double v) {
    return categorical ? static_cast<std::size_t>(std::ranges::lower_bound(distinct, v) - distinct.begin())
                       : std::min(bins - 1, static_cast<std::size_t>((v - r0) / rw));
  };
  const double width = categorical ? 1.0 : rw;
  std::vector<double> rx(nb), stored(nb, 0), sampled(nb, 0);
  for (std::size_t b = 0; b < nb; ++b) rx[b] = categorical ? double(b) : r0 + (double(b) + 0.5) * rw;
  double stored_mean = 0, sampled_mean = 0;
  for (std::size_t i = 0; i < ret.size(); ++i) {
    const std::size_t b = bin_of(ret[i]);
    stored[b] += 1 / n, sampled[b] += pr[i] / total;
    stored_mean += ret[i] / n, sampled_mean += ret[i] * pr[i] / total;
  }
  auto right = g::RPlot::create();
  std::vector<double> xs(rx), xp(rx);
  for (auto& x : xs) x -= width * 0.2;
  for (auto& x : xp) x += width * 0.2;
  right.bars(xs, stored, "stored", g::RGBA{148, 163, 184}, width * 0.38);
  right.bars(xp, sampled, "sampled (by priority)", kSeries[1], width * 0.38);
  if (categorical) {
    std::vector<std::string> names;
    for (double v : distinct) names.push_back(g::format_value(v, 3));
    const double top = std::max(*std::ranges::max_element(stored), *std::ranges::max_element(sampled));
    right.x_ticks(rx, names).x_limits(-0.6, double(nb) - 0.4).y_limits(0, 1.35 * top);
    for (std::size_t b = 0; b < nb; ++b) {
      right.text(xs[b], stored[b] + 0.03, g::format_value(100 * stored[b], 1) + "%", g::RGBA{71, 85, 105}, 10);
      right.text(xp[b], sampled[b] + 0.03, g::format_value(100 * sampled[b], 1) + "%", kSeries[1], 10);
    }
  }
  right.title(std::format("{}: stored vs sampled", label)).x_label(label).y_label("share");
  right.subtitle(std::format("mean {}: stored {}, sampled {}", label, g::format_value(stored_mean, 3), g::format_value(sampled_mean, 3)));
  auto layout = g::RLayout::create(1, 2);
  layout.add(left).add(right).title(title).size(1100, 440).fit_panels();
  return layout;
}

g::RPlot plot_agent_returns(const std::vector<std::string>& names, const std::vector<std::vector<double>>& values, std::size_t window,
                            const std::string& label, bool team_total, const std::string& title) {
  if (names.empty() || names.size() != values.size()) throw std::invalid_argument("plot_agent_returns: one series per agent");
  if (window == 0) throw std::invalid_argument("plot_agent_returns: window must be positive");
  const std::size_t n = values.front().size();
  for (const auto& v : values) {
    if (v.empty() || v.size() != n) throw std::invalid_argument("plot_agent_returns: ragged or empty series");
    for (double x : v)
      if (!std::isfinite(x)) throw std::invalid_argument("plot_agent_returns: values must be finite");
  }
  const std::size_t w = std::min(window, n);
  std::vector<double> x(n);
  for (std::size_t i = 0; i < n; ++i) x[i] = double(i + 1);
  auto p = g::RPlot::create();
  std::string sub;
  const auto tail = [&](const std::vector<double>& v) { return std::accumulate(v.end() - static_cast<std::ptrdiff_t>(w), v.end(), 0.0) / double(w); };
  for (std::size_t k = 0; k < values.size(); ++k) {
    const auto c = kSeries[k % kSeries.size()];
    if (w > 1) p.lines(x, values[k], "", g::RGBA{c.r, c.g, c.b, 0.25}, 0.8);
    p.lines(x, g::moving_average(values[k], w), names[k], c, 2.0);
    sub += std::format("{}{} {}", sub.empty() ? "" : ", ", names[k], g::format_value(tail(values[k]), 2));
  }
  if (team_total) {
    std::vector<double> total(n, 0);
    for (const auto& v : values)
      for (std::size_t i = 0; i < n; ++i) total[i] += v[i];
    const auto sm = g::moving_average(total, w);
    // Dashed effect: draw every other short segment.
    for (std::size_t i = 0; i + 1 < n; i += 2) p.lines({x[i], x[i + 1]}, {sm[i], sm[i + 1]}, i == 0 ? "team total" : "", kInk, 1.6);
    sub += std::format(", team {}", g::format_value(tail(total), 2));
  }
  p.x_label("episode").y_label(label).title(title).subtitle(std::format("last {} episodes: {}", w, sub));
  return p;
}

g::RPlot plot_agent_influence(const std::vector<std::vector<double>>& m, const std::vector<std::string>& names, const std::string& label,
                              const std::string& title) {
  const std::size_t n = m.size();
  if (n == 0 || names.size() != n) throw std::invalid_argument("plot_agent_influence: one name per agent");
  double lo = 1e300, hi = -1e300, off = 0, self = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (m[i].size() != n) throw std::invalid_argument("plot_agent_influence: the matrix must be square");
    for (std::size_t j = 0; j < n; ++j) {
      if (!std::isfinite(m[i][j])) throw std::invalid_argument("plot_agent_influence: values must be finite");
      lo = std::min(lo, m[i][j]), hi = std::max(hi, m[i][j]);
      (i == j ? self : off) += m[i][j];
    }
  }
  const auto scale = g::ColorScale::sequential(std::min(lo, 0.0), hi > std::min(lo, 0.0) ? hi : std::min(lo, 0.0) + 1);
  auto p = g::RPlot::create();
  std::vector<double> ticks;
  std::vector<std::string> rows;
  for (std::size_t i = 0; i < n; ++i) {
    const double y = double(n - 1 - i);
    ticks.push_back(double(i)), rows.push_back(names[n - 1 - i]);
    for (std::size_t j = 0; j < n; ++j) {
      const auto c = scale(m[i][j]);
      p.rectangles({double(j) - 0.5}, {y - 0.5}, {double(j) + 0.5}, {y + 0.5}, "", c);
      p.text(double(j), y - 0.05, g::format_value(m[i][j], 3), text_on(c), 12);
      if (i == j) p.lines({j - 0.46, j + 0.46, j + 0.46, j - 0.46, j - 0.46}, {y - 0.46, y - 0.46, y + 0.46, y + 0.46, y - 0.46}, "", kInk, 1.6);
    }
  }
  p.x_ticks(ticks, names).y_ticks(ticks, rows).x_limits(-0.5, double(n) - 0.5).y_limits(-0.5, double(n) - 0.5);
  p.x_label("receiving agent").y_label("sending agent").title(title);
  g::add_color_bar(p, scale, {.label = label, .digits = 2});
  p.subtitle(std::format("mean between agents {}, mean self {}", g::format_value(n > 1 ? off / double(n * (n - 1)) : 0.0, 3),
                         g::format_value(self / double(n), 3)));
  return p;
}

g::RPlot plot_qd_archive(const std::vector<double>& fit, std::array<std::size_t, 2> bins, std::array<double, 2> widths, const QdArchiveOptions& o) {
  if (bins[0] == 0 || bins[1] == 0 || fit.size() != bins[0] * bins[1]) throw std::invalid_argument("plot_qd_archive: one value per cell");
  if (!(widths[0] > 0) || !(widths[1] > 0)) throw std::invalid_argument("plot_qd_archive: widths must be positive");
  double lo = 1e300, hi = -1e300;
  std::size_t filled = 0, best = 0;
  for (std::size_t c = 0; c < fit.size(); ++c)
    if (std::isfinite(fit[c])) {
      if (!filled || fit[c] > fit[best]) best = c;
      ++filled, lo = std::min(lo, fit[c]), hi = std::max(hi, fit[c]);
    }
  if (filled == 0) throw std::invalid_argument("plot_qd_archive: no filled cell");
  if (std::isfinite(o.fitness_range[0]) && std::isfinite(o.fitness_range[1])) lo = o.fitness_range[0], hi = o.fitness_range[1];
  const auto scale = g::ColorScale::sequential(lo, hi > lo ? hi : lo + 1);
  auto p = g::RPlot::create();
  double qd = 0;
  for (std::size_t c = 0; c < fit.size(); ++c) {
    const double x0 = double(c / bins[1]) * widths[0], y0 = double(c % bins[1]) * widths[1];
    if (!std::isfinite(fit[c])) {
      p.rectangles({x0}, {y0}, {x0 + widths[0]}, {y0 + widths[1]}, "", g::RGBA{241, 245, 249});
      continue;
    }
    qd += fit[c] - lo;
    p.rectangles({x0}, {y0}, {x0 + widths[0]}, {y0 + widths[1]}, "", scale(std::clamp(fit[c], lo, hi)));
  }
  // Grid lines and the best cell.
  const double W = double(bins[0]) * widths[0], H = double(bins[1]) * widths[1];
  for (std::size_t i = 0; i <= bins[0]; ++i) p.lines({double(i) * widths[0], double(i) * widths[0]}, {0, H}, "", g::RGBA{255, 255, 255}, 1.0);
  for (std::size_t j = 0; j <= bins[1]; ++j) p.lines({0, W}, {double(j) * widths[1], double(j) * widths[1]}, "", g::RGBA{255, 255, 255}, 1.0);
  const double bx = double(best / bins[1]) * widths[0], by = double(best % bins[1]) * widths[1];
  p.lines({bx, bx + widths[0], bx + widths[0], bx, bx}, {by, by, by + widths[1], by + widths[1], by}, "", g::RGBA{234, 88, 12}, 2.6);
  p.x_limits(0, W).y_limits(0, H);
  g::add_color_bar(p, scale, {.label = o.fitness_label, .digits = 2});
  p.x_label(o.descriptor_names[0]).y_label(o.descriptor_names[1]).title(o.title);
  p.subtitle(std::format("{} of {} cells filled; best {} (outlined); QD score {}", filled, fit.size(), g::format_value(fit[best], 3), g::format_value(qd, 3)));
  return p;
}

g::RPlot plot_qd_archive(const MapElites& archive, const QdArchiveOptions& o) {
  std::vector<double> fit;
  for (const auto& c : archive.cells()) fit.push_back(c ? c->score : std::nan(""));
  return plot_qd_archive(fit, archive.bins(), archive.widths(), o);
}

} // namespace datamunge::rl
