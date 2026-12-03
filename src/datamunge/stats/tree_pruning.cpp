/// @file tree_pruning.cpp
/// @brief Weakest-link pruning, its cross-validation and plot (wrappers over tree_pruning.h).

#include <datamunge/stats/tree_pruning.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/tree_pruning.h>

#include "../plot/detail/builder.hpp"

#include <cstddef>
#include <memory>

namespace datamunge::stats {

namespace {

/// @brief Borrowed C nodes of a C++ tree (class counts point into @p t).
std::vector<datamunge_stats_BinaryTreeNode> c_nodes(const std::vector<BinaryTreeNode>& t) {
  std::vector<datamunge_stats_BinaryTreeNode> out;
  out.reserve(t.size());
  for (const auto& n : t)
    out.push_back({n.leaf ? 1 : 0, n.feature, n.threshold, n.left, n.right, n.depth, n.samples, n.value, n.impurity,
                   const_cast<double*>(n.class_counts.data()), n.class_counts.size()});
  return out;
}

/// @brief Owned C++ nodes of a C tree.
std::vector<BinaryTreeNode> cpp_nodes(const datamunge_stats_BinaryTreeNode* t, std::size_t n) {
  std::vector<BinaryTreeNode> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& c = t[i];
    auto& o = out[i];
    o.leaf = c.leaf != 0, o.feature = c.feature, o.threshold = c.threshold, o.left = c.left, o.right = c.right;
    o.depth = c.depth, o.samples = c.samples, o.value = c.value, o.impurity = c.impurity;
    if (c.class_count) o.class_counts.assign(c.class_counts, c.class_counts + c.class_count);
  }
  return out;
}

/// @brief Owned C++ steps of a C path.
std::vector<PruningStep> cpp_path(const datamunge_stats_PruningPath& p) {
  std::vector<PruningStep> out;
  out.reserve(p.n_steps);
  for (std::size_t k = 0; k < p.n_steps; ++k) {
    const auto& s = p.steps[k];
    out.push_back({s.alpha, s.leaves, s.risk, cpp_nodes(s.tree, s.n_nodes)});
  }
  return out;
}

/// @brief A C path released on scope exit.
struct CPath {
  datamunge_stats_PruningPath p{}; ///< The C record.
  CPath() = default;
  CPath(const CPath&) = delete;
  CPath& operator=(const CPath&) = delete;
  ~CPath() { datamunge_stats_PruningPath_clear(&p); }
};

/// @brief A C cross-validation result released on scope exit.
struct CCV {
  datamunge_stats_CostComplexityCV c{}; ///< The C record.
  CCV() = default;
  CCV(const CCV&) = delete;
  CCV& operator=(const CCV&) = delete;
  ~CCV() { datamunge_stats_CostComplexityCV_clear(&c); }
};

/// @brief State of the refit trampoline: the caller's function and the last tree it returned.
struct FitState {
  const std::function<std::vector<BinaryTreeNode>(const std::vector<std::size_t>&)>* fit; ///< Caller's refit.
  std::vector<BinaryTreeNode> tree;               ///< Last fitted tree.
  std::vector<datamunge_stats_BinaryTreeNode> c;  ///< Its C view.
};

datamunge_status fit_trampoline(void* user, const std::size_t* train, std::size_t n_train,
                                const datamunge_stats_BinaryTreeNode** nodes, std::size_t* n_nodes) {
  return base::guard([&] {
    auto* s = static_cast<FitState*>(user);
    s->tree = (*s->fit)(std::vector<std::size_t>(train, train + n_train));
    s->c = c_nodes(s->tree);
    *nodes = s->c.data();
    *n_nodes = s->c.size();
  });
}

} // namespace

std::vector<PruningStep> cost_complexity_path(const std::vector<BinaryTreeNode>& t) {
  const auto c = c_nodes(t);
  CPath path;
  base::check(datamunge_stats_cost_complexity_path(c.data(), c.size(), &path.p));
  return cpp_path(path.p);
}

std::vector<BinaryTreeNode> prune_tree(const std::vector<BinaryTreeNode>& t, double alpha) {
  const auto c = c_nodes(t);
  datamunge_stats_BinaryTreeNode* out = nullptr;
  std::size_t n = 0;
  base::check(datamunge_stats_prune_tree(c.data(), c.size(), alpha, &out, &n));
  const std::unique_ptr<datamunge_stats_BinaryTreeNode, decltype(&datamunge_free)> owned(out, &datamunge_free);
  return cpp_nodes(out, n);
}

double tree_predict(const std::vector<BinaryTreeNode>& t, const std::vector<double>& x) {
  const auto c = c_nodes(t);
  double out = 0;
  base::check(datamunge_stats_tree_predict(c.data(), c.size(), x.data(), x.size(), &out));
  return out;
}

CostComplexityCV cross_validate_cost_complexity(const std::vector<BinaryTreeNode>& full,
                                                const std::function<std::vector<BinaryTreeNode>(const std::vector<std::size_t>&)>& fit,
                                                const std::vector<std::vector<double>>& x, const std::vector<double>& y,
                                                const std::vector<std::size_t>& fold) {
  const auto c = c_nodes(full);
  const auto rows = graphics::detail::rows(x);
  FitState state{&fit, {}, {}};
  CCV cv;
  base::check(datamunge_stats_cross_validate_cost_complexity(c.data(), c.size(), &fit_trampoline, &state, rows.data(),
                                                             rows.size(), y.data(), y.size(), fold.data(), fold.size(),
                                                             &cv.c));
  CostComplexityCV out;
  const std::size_t K = cv.c.path.n_steps;
  out.path = cpp_path(cv.c.path);
  out.alpha.assign(cv.c.alpha, cv.c.alpha + K);
  out.cv_error.assign(cv.c.cv_error, cv.c.cv_error + K);
  out.cv_se.assign(cv.c.cv_se, cv.c.cv_se + K);
  out.root_error = cv.c.root_error;
  out.classification = cv.c.classification;
  out.best = cv.c.best;
  out.one_se = cv.c.one_se;
  return out;
}

graphics::RPlot plot_cost_complexity(const CostComplexityCV& cv) {
  std::vector<std::size_t> leaves;
  std::vector<double> risk;
  leaves.reserve(cv.path.size());
  risk.reserve(cv.path.size());
  for (const auto& s : cv.path) leaves.push_back(s.leaves), risk.push_back(s.risk);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_cost_complexity(b.c(), leaves.data(), risk.data(), leaves.size(), cv.alpha.data(),
                                                   cv.alpha.size(), cv.cv_error.data(), cv.cv_error.size(),
                                                   cv.cv_se.data(), cv.cv_se.size(), cv.root_error,
                                                   cv.classification, cv.best, cv.one_se));
  return plot;
}

} // namespace datamunge::stats
