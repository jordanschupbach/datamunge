/// @file hmm_plots.cpp
/// @brief HMM state diagrams, decoding plots and trellises.

#include <datamunge/algorithms/hmm_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::algorithms {

namespace {
using graphics::DiagramPoint;
using graphics::DiagramStroke;
std::string state_name(const std::vector<std::string>& names, std::size_t i) { return names.empty() ? std::format("state {}", i) : names[i]; }
DiagramPoint operator+(DiagramPoint a, DiagramPoint b) { return {a.x + b.x, a.y + b.y}; }
DiagramPoint operator*(double s, DiagramPoint a) { return {s * a.x, s * a.y}; }
graphics::RGB rgb(graphics::RGBA c) { return graphics::RGB{c.r, c.g, c.b}; }
} // namespace

graphics::Diagram hmm_state_diagram(const std::vector<std::vector<double>>& A, const std::vector<std::string>& names,
                                    const std::vector<std::string>& emission, const std::vector<double>& initial, double min_p) {
  const std::size_t n = A.size();
  if (n == 0) throw std::invalid_argument("hmm_state_diagram: need at least one state");
  for (const auto& row : A) {
    if (row.size() != n) throw std::invalid_argument("hmm_state_diagram: transition matrix must be square");
    double s = 0;
    for (double p : row) {
      if (!(p >= 0)) throw std::invalid_argument("hmm_state_diagram: negative transition probability");
      s += p;
    }
    if (std::abs(s - 1) > 1e-6) throw std::invalid_argument("hmm_state_diagram: transition rows must sum to 1");
  }
  if ((!names.empty() && names.size() != n) || (!emission.empty() && emission.size() != n) || (!initial.empty() && initial.size() != n))
    throw std::invalid_argument("hmm_state_diagram: one name, emission summary and initial probability per state");
  const double r = 1.15, R = n == 1 ? 0.0 : std::max(3.2, 1.25 * static_cast<double>(n));
  std::vector<DiagramPoint> c(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double a = n == 2 ? std::numbers::pi * static_cast<double>(1 - i) : std::numbers::pi / 2 + 2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(n);
    c[i] = {R * std::cos(a), R * std::sin(a)};
  }
  const auto pal = graphics::class_palette();
  graphics::Diagram d(60, 1000);
  std::size_t omitted = 0;
  const auto fmt = [](double p) { return std::format("{:.2f}", p); };
  // Edges first so circles cover their ends.
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      const double p = A[i][j];
      if (p < min_p) {
        omitted += p > 0;
        continue;
      }
      DiagramStroke st{graphics::RGB{51, 65, 85}, 1.0 + 5.0 * p};
      st.arrow = true;
      if (i == j) {
        // Outward loop: a 300° arc of a small circle tangent to the state's outer edge.
        DiagramPoint u = n == 1 ? DiagramPoint{0, 1} : DiagramPoint{c[i].x / R, c[i].y / R};
        const DiagramPoint ctr = c[i] + (r + 0.35) * u;
        const double base = std::atan2(u.y, u.x) + std::numbers::pi;
        std::vector<DiagramPoint> pts;
        for (int k = 0; k <= 24; ++k) {
          const double a = base + 0.55 + (2 * std::numbers::pi - 1.1) * k / 24.0;
          pts.push_back(ctr + 0.55 * DiagramPoint{std::cos(a), std::sin(a)});
        }
        d.path(pts, st).label(ctr + 1.0 * u, fmt(p), 15);
        continue;
      }
      const double dx = c[j].x - c[i].x, dy = c[j].y - c[i].y, L = std::hypot(dx, dy);
      const DiagramPoint u{dx / L, dy / L}, nrm{-u.y, u.x};
      const double off = A[j][i] >= min_p ? 0.28 : 0.0;
      const DiagramPoint a = c[i] + (r + 0.05) * u + off * nrm, b = c[j] + (-(r + 0.12)) * u + off * nrm;
      d.path({a, b}, st).label(0.5 * (a + b) + (off > 0 ? 0.42 : 0.35) * nrm, fmt(p), 15);
    }
  for (std::size_t i = 0; i < n; ++i) {
    const auto col = pal[i % pal.size()];
    d.ellipse(c[i], r, r, graphics::RGB{static_cast<std::uint8_t>((col.r + 3 * 255) / 4), static_cast<std::uint8_t>((col.g + 3 * 255) / 4),
                                         static_cast<std::uint8_t>((col.b + 3 * 255) / 4)},
              DiagramStroke{rgb(col), 2.5});
    const bool em = !emission.empty() && !emission[i].empty();
    d.label(c[i] + DiagramPoint{0, em ? 0.3 : 0.0}, state_name(names, i), 19);
    if (em) d.label(c[i] + DiagramPoint{0, -0.35}, emission[i], 12, graphics::RGB{71, 85, 105});
    if (!initial.empty()) {
      const DiagramPoint u = n == 1 ? DiagramPoint{-1, 0} : DiagramPoint{-c[i].y / R, c[i].x / R};
      DiagramStroke st{graphics::RGB{148, 163, 184}, 1.4};
      st.arrow = true;
      st.dashed = true;
      d.path({c[i] + (r + 0.9) * u, c[i] + (r + 0.08) * u}, st).label(c[i] + (r + 1.3) * u, std::format("start {}", fmt(initial[i])), 13,
                                                                          graphics::RGB{100, 116, 139});
    }
  }
  if (omitted > 0)
    d.label({0, -(R + r + 1.6)}, std::format("{} transition(s) below {} not drawn", omitted, graphics::format_value(min_p, 3)), 13,
            graphics::RGB{100, 116, 139});
  return d;
}

graphics::RLayout plot_hmm_decoding(const std::vector<double>& x, const std::vector<std::vector<double>>& post, const std::vector<std::size_t>& path,
                                    const std::vector<std::string>& names, const std::vector<std::size_t>& truth) {
  const std::size_t T = x.size();
  if (T == 0 || post.size() != T || path.size() != T || (!truth.empty() && truth.size() != T))
    throw std::invalid_argument("plot_hmm_decoding: observations, posterior, path and truth need one entry per step");
  const std::size_t K = post.front().size();
  if (K == 0 || (!names.empty() && names.size() != K)) throw std::invalid_argument("plot_hmm_decoding: one name per state");
  for (std::size_t t = 0; t < T; ++t)
    if (post[t].size() != K || path[t] >= K || (!truth.empty() && truth[t] >= K)) throw std::invalid_argument("plot_hmm_decoding: state index out of range");
  const auto pal = graphics::class_palette();
  std::vector<double> time(T);
  for (std::size_t t = 0; t < T; ++t) time[t] = static_cast<double>(t);
  auto top = graphics::RPlot::create();
  top.lines(time, x, graphics::RGBA{203, 213, 225}, 1.0);
  for (std::size_t k = 0; k < K; ++k) {
    std::vector<double> tx, ty;
    for (std::size_t t = 0; t < T; ++t)
      if (path[t] == k) tx.push_back(time[t]), ty.push_back(x[t]);
    if (!tx.empty()) top.points(tx, ty, std::format("decoded {}", state_name(names, k)), pal[k % pal.size()], 4.5);
  }
  std::size_t segments = 1, agree = 0, match = 0, unsure = 0;
  for (std::size_t t = 0; t < T; ++t) {
    if (t > 0 && path[t] != path[t - 1]) ++segments;
    const auto arg = static_cast<std::size_t>(std::ranges::max_element(post[t]) - post[t].begin());
    agree += arg == path[t];
    unsure += post[t][arg] < 0.9;
    if (!truth.empty()) match += truth[t] == path[t];
  }
  const auto pct = [&](std::size_t a) { return std::format("{:.1f}", 100.0 * static_cast<double>(a) / static_cast<double>(T)); };
  std::string sub = std::format("Viterbi path: {} segments; agrees with the posterior argmax at {}% of steps", segments, pct(agree));
  if (!truth.empty()) sub += std::format("; matches the true states at {}%", pct(match));
  const auto [lo, hi] = std::ranges::minmax(x);
  top.y_limits(lo - 0.05 * (hi - lo + 1e-12), hi + 0.35 * (hi - lo + 1e-12));
  top.title("Observations and decoded states").subtitle(sub).x_label("time step").y_label("observation");
  auto bottom = graphics::RPlot::create();
  for (std::size_t k = 0; k < K; ++k) {
    std::vector<double> p(T);
    for (std::size_t t = 0; t < T; ++t) p[t] = post[t][k];
    bottom.lines(time, p, std::format("P({} | all data)", state_name(names, k)), pal[k % pal.size()], 1.8);
  }
  if (!truth.empty()) {
    std::vector<double> tx, ty;
    for (std::size_t t = 0; t < T; ++t)
      if (truth[t] != path[t]) tx.push_back(time[t]), ty.push_back(1.06);
    if (!tx.empty()) bottom.points(tx, ty, "decoding error", graphics::RGBA{17, 24, 39}, 4.0);
  }
  bottom.y_limits(0, 1.45).title("Posterior state probabilities")
      .subtitle(std::format("{} of {} steps have max posterior below 0.9", unsure, T)).x_label("time step").y_label("probability");
  return graphics::RLayout::create(2, 1).add(top).add(bottom);
}

graphics::Diagram hmm_trellis_diagram(const std::vector<std::vector<double>>& S, const std::vector<std::vector<std::size_t>>& pred,
                                      const std::vector<std::size_t>& path, const std::vector<std::string>& names,
                                      const std::vector<std::string>& obs, int digits) {
  const std::size_t T = S.size();
  if (T == 0 || S.front().empty()) throw std::invalid_argument("hmm_trellis_diagram: need at least one step and one state");
  const std::size_t N = S.front().size();
  for (const auto& row : S)
    if (row.size() != N) throw std::invalid_argument("hmm_trellis_diagram: ragged scores");
  if (!pred.empty()) {
    if (pred.size() != T) throw std::invalid_argument("hmm_trellis_diagram: one predecessor row per step");
    for (std::size_t t = 1; t < T; ++t) {
      if (pred[t].size() != N) throw std::invalid_argument("hmm_trellis_diagram: ragged predecessors");
      for (auto p : pred[t])
        if (p >= N) throw std::invalid_argument("hmm_trellis_diagram: predecessor out of range");
    }
  }
  if (!path.empty() && path.size() != T) throw std::invalid_argument("hmm_trellis_diagram: path length differs");
  for (auto s : path)
    if (s >= N) throw std::invalid_argument("hmm_trellis_diagram: path state out of range");
  if ((!names.empty() && names.size() != N) || (!obs.empty() && obs.size() != T))
    throw std::invalid_argument("hmm_trellis_diagram: one name per state and one observation label per step");
  const double dx = 2.9, dy = 1.7, r = 0.55;
  const auto at = [&](std::size_t t, std::size_t i) { return DiagramPoint{dx * static_cast<double>(t), -dy * static_cast<double>(i)}; };
  graphics::Diagram d(64, 1100);
  const auto seg = [&](std::size_t t, std::size_t from, std::size_t to, DiagramStroke st) {
    const DiagramPoint a = at(t - 1, from), b = at(t, to);
    const double L = std::hypot(b.x - a.x, b.y - a.y);
    const DiagramPoint u{(b.x - a.x) / L, (b.y - a.y) / L};
    d.path({a + r * u, b + (-(r + 0.06)) * u}, st);
  };
  for (std::size_t t = 1; t < T; ++t)
    for (std::size_t i = 0; i < N; ++i)
      for (std::size_t j = 0; j < N; ++j) seg(t, i, j, DiagramStroke{graphics::RGB{226, 232, 240}, 1.0});
  if (!pred.empty())
    for (std::size_t t = 1; t < T; ++t)
      for (std::size_t j = 0; j < N; ++j) {
        DiagramStroke st{graphics::RGB{100, 116, 139}, 1.8};
        st.arrow = true;
        seg(t, pred[t][j], j, st);
      }
  for (std::size_t t = 1; t < path.size(); ++t) {
    DiagramStroke st{graphics::RGB{220, 38, 38}, 3.6};
    st.arrow = true;
    seg(t, path[t - 1], path[t], st);
  }
  for (std::size_t t = 0; t < T; ++t) {
    d.label(at(t, 0) + DiagramPoint{0, 1.05}, obs.empty() ? std::format("t = {}", t) : obs[t], 15, graphics::RGB{71, 85, 105});
    for (std::size_t i = 0; i < N; ++i) {
      const bool on = !path.empty() && path[t] == i;
      d.ellipse(at(t, i), r, r, on ? graphics::RGB{254, 226, 226} : graphics::RGB{241, 245, 249},
                DiagramStroke{on ? graphics::RGB{220, 38, 38} : graphics::RGB{100, 116, 139}, on ? 2.6 : 1.4});
      d.label(at(t, i), std::format("{:.{}f}", S[t][i], digits), 13);
    }
  }
  for (std::size_t i = 0; i < N; ++i) d.label(at(0, i) + DiagramPoint{-1.55, 0}, state_name(names, i), 16);
  return d;
}

} // namespace datamunge::algorithms
