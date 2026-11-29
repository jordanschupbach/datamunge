/// @file tree_pruning.cpp
/// @brief Weakest-link pruning, its cross-validation and plot.

#include <datamunge/stats/tree_pruning.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

void validate(const std::vector<BinaryTreeNode>& t) {
  if (t.empty()) throw std::invalid_argument("tree pruning: empty tree");
  for (const auto& n : t)
    if (!n.leaf && (n.left >= t.size() || n.right >= t.size())) throw std::invalid_argument("tree pruning: malformed tree");
}

double node_risk(const BinaryTreeNode& n) {
  if (!n.class_counts.empty()) return static_cast<double>(n.samples) - *std::ranges::max_element(n.class_counts);
  return n.impurity * static_cast<double>(n.samples);
}

/// Leaves and risk of the current subtree below i, treating collapsed nodes as leaves.
std::pair<std::size_t, double> subtree(const std::vector<BinaryTreeNode>& t, const std::vector<char>& cut, std::size_t i) {
  if (t[i].leaf || cut[i]) return {1, node_risk(t[i])};
  const auto [a, ra] = subtree(t, cut, t[i].left);
  const auto [b, rb] = subtree(t, cut, t[i].right);
  return {a + b, ra + rb};
}

void weakest(const std::vector<BinaryTreeNode>& t, const std::vector<char>& cut, std::size_t i, std::vector<std::pair<double, std::size_t>>& g) {
  if (t[i].leaf || cut[i]) return;
  const auto [leaves, risk] = subtree(t, cut, i);
  g.emplace_back((node_risk(t[i]) - risk) / static_cast<double>(leaves - 1), i);
  weakest(t, cut, t[i].left, g);
  weakest(t, cut, t[i].right, g);
}

std::vector<BinaryTreeNode> extract(const std::vector<BinaryTreeNode>& t, const std::vector<char>& cut) {
  std::vector<BinaryTreeNode> out;
  const auto copy = [&](auto&& self, std::size_t i) -> std::size_t {
    const std::size_t k = out.size();
    out.push_back(t[i]);
    if (t[i].leaf || cut[i]) {
      out[k].leaf = true, out[k].left = out[k].right = 0;
      return k;
    }
    const std::size_t l = self(self, t[i].left);
    const std::size_t r = self(self, t[i].right);
    out[k].left = l, out[k].right = r;
    return k;
  };
  copy(copy, 0);
  return out;
}

} // namespace

std::vector<PruningStep> cost_complexity_path(const std::vector<BinaryTreeNode>& t) {
  validate(t);
  std::vector<char> cut(t.size(), 0);
  std::vector<PruningStep> steps;
  double alpha = 0;
  for (std::size_t guard = 0; guard <= t.size(); ++guard) {
    std::vector<std::pair<double, std::size_t>> g;
    weakest(t, cut, 0, g);
    // Collapse every node whose g does not exceed the current alpha (ties and zero-gain splits).
    bool changed = true;
    while (changed) {
      changed = false;
      g.clear();
      weakest(t, cut, 0, g);
      for (const auto& [v, i] : g)
        if (v <= alpha + 1e-12 * std::max(1.0, std::abs(alpha))) cut[i] = 1, changed = true;
    }
    const auto [leaves, risk] = subtree(t, cut, 0);
    steps.push_back({alpha, leaves, risk, extract(t, cut)});
    g.clear();
    weakest(t, cut, 0, g);
    if (g.empty()) break;
    alpha = std::ranges::min_element(g)->first;
  }
  return steps;
}

std::vector<BinaryTreeNode> prune_tree(const std::vector<BinaryTreeNode>& t, double alpha) {
  if (!(alpha >= 0)) throw std::invalid_argument("prune_tree: alpha must be non-negative");
  const auto path = cost_complexity_path(t);
  std::size_t k = 0;
  while (k + 1 < path.size() && path[k + 1].alpha <= alpha) ++k;
  return path[k].tree;
}

double tree_predict(const std::vector<BinaryTreeNode>& t, const std::vector<double>& x) {
  validate(t);
  std::size_t i = 0;
  for (std::size_t guard = 0; !t[i].leaf; ++guard) {
    if (guard > t.size()) throw std::invalid_argument("tree_predict: tree has a cycle");
    if (t[i].feature >= x.size()) throw std::invalid_argument("tree_predict: feature index outside the observation");
    i = x[t[i].feature] <= t[i].threshold ? t[i].left : t[i].right;
  }
  return t[i].value;
}

CostComplexityCV cross_validate_cost_complexity(const std::vector<BinaryTreeNode>& full,
                                                const std::function<std::vector<BinaryTreeNode>(const std::vector<std::size_t>&)>& fit,
                                                const std::vector<std::vector<double>>& x, const std::vector<double>& y,
                                                const std::vector<std::size_t>& fold) {
  const std::size_t n = y.size();
  if (n == 0 || x.size() != n || fold.size() != n) throw std::invalid_argument("cross_validate_cost_complexity: sizes do not match");
  const std::size_t folds = *std::ranges::max_element(fold) + 1;
  if (folds < 2) throw std::invalid_argument("cross_validate_cost_complexity: need at least two folds");
  CostComplexityCV out;
  out.path = cost_complexity_path(full);
  out.classification = !full[0].class_counts.empty();
  const std::size_t K = out.path.size();
  for (std::size_t k = 0; k < K; ++k)
    out.alpha.push_back(k + 1 < K ? std::sqrt(out.path[k].alpha * out.path[k + 1].alpha) : kInf);
  std::vector<std::vector<double>> loss(K, std::vector<double>(n, 0.0));
  for (std::size_t f = 0; f < folds; ++f) {
    std::vector<std::size_t> train, test;
    for (std::size_t i = 0; i < n; ++i) (fold[i] == f ? test : train).push_back(i);
    if (test.empty() || train.empty()) throw std::invalid_argument("cross_validate_cost_complexity: empty fold");
    const auto tree = fit(train);
    const auto fp = cost_complexity_path(tree);
    for (std::size_t k = 0; k < K; ++k) {
      std::size_t s = 0;
      while (s + 1 < fp.size() && fp[s + 1].alpha <= out.alpha[k]) ++s;
      for (std::size_t i : test) {
        const double p = tree_predict(fp[s].tree, x[i]);
        loss[k][i] = out.classification ? (p != y[i] ? 1.0 : 0.0) : (p - y[i]) * (p - y[i]);
      }
    }
  }
  const double nd = static_cast<double>(n);
  for (std::size_t k = 0; k < K; ++k) {
    const double m = std::accumulate(loss[k].begin(), loss[k].end(), 0.0) / nd;
    double ss = 0;
    for (double l : loss[k]) ss += (l - m) * (l - m);
    out.cv_error.push_back(m);
    out.cv_se.push_back(std::sqrt(ss / (nd - 1) / nd));
  }
  out.root_error = out.path.back().risk / static_cast<double>(full[0].samples > 0 ? full[0].samples : n);
  out.best = static_cast<std::size_t>(std::ranges::min_element(out.cv_error) - out.cv_error.begin());
  const double limit = out.cv_error[out.best] + out.cv_se[out.best];
  out.one_se = out.best;
  for (std::size_t k = K; k-- > 0;)
    if (out.cv_error[k] <= limit) {
      out.one_se = k;  // largest step index = smallest tree within one SE
      break;
    }
  return out;
}

RPlot plot_cost_complexity(const CostComplexityCV& cv) {
  const std::size_t K = cv.path.size();
  if (K == 0 || cv.cv_error.size() != K || cv.cv_se.size() != K) throw std::invalid_argument("plot_cost_complexity: empty result");
  const double root = cv.root_error > 0 ? cv.root_error : 1.0;
  const double n_root = cv.path.back().risk / root;  // training rows
  std::vector<double> lv, tr, ce, lo, hi;
  for (std::size_t k = 0; k < K; ++k) {
    lv.push_back(static_cast<double>(cv.path[k].leaves));
    tr.push_back(cv.path[k].risk / n_root / root);
    ce.push_back(cv.cv_error[k] / root);
    lo.push_back((cv.cv_error[k] - cv.cv_se[k]) / root), hi.push_back((cv.cv_error[k] + cv.cv_se[k]) / root);
  }
  const double line = (cv.cv_error[cv.best] + cv.cv_se[cv.best]) / root;
  auto p = RPlot::create();
  p.abline_h(line, RGBA{148, 163, 184}, 1.2).abline_h(1.0, kLight, 1.0);
  p.lines(lv, tr, "training", kGrey, 2.0).points(lv, tr, kGrey, 4);
  p.segments(lv, lo, lv, hi, kBlue, 1.6).lines(lv, ce, "cross-validated (±1 SE)", kBlue, 2.0).points(lv, ce, kBlue, 5);
  p.points({lv[cv.best]}, {ce[cv.best]}, "minimum", kRed, 9).points({lv[cv.one_se]}, {ce[cv.one_se]}, "one-SE rule", RGBA{22, 163, 74}, 9);
  double top = 1.05;
  for (double v : hi) top = std::max(top, v);
  const auto a = [](double v) { return std::isinf(v) ? std::string("∞") : std::format("{:.3g}", v); };
  p.title("Cost-complexity pruning")
      .subtitle(std::format("minimum: {} leaves (α {}); one-SE rule: {} leaves (α {})", cv.path[cv.best].leaves, a(cv.alpha[cv.best]),
                            cv.path[cv.one_se].leaves, a(cv.alpha[cv.one_se])))
      .x_label("Leaves")
      .y_label(cv.classification ? "Misclassification rate / root" : "Mean squared error / root")
      .x_limits(0.5, *std::ranges::max_element(lv) + 0.5)
      .y_limits(0, 1.15 * top);
  return p;
}

} // namespace datamunge::stats
