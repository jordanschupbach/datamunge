/// @file bayes_network_bart_plots_tests.cpp
/// @brief Checks Bayesian-network and BART figures against the models they draw.

#include <datamunge/bayes/network_plots.hpp>
#include <datamunge/stats/bart_plots.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

namespace by = datamunge::bayes;
namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;

namespace {

std::vector<const g::DataSeries*> of_kind(const g::Plot& p, Kind k) {
  std::vector<const g::DataSeries*> out;
  for (const auto& d : p.series())
    if (d.kind == k) out.push_back(&d);
  return out;
}

by::DiscreteBayesianNetwork rain() {
  const datamunge::causal::DAG graph(3, {{0, 1}, {0, 2}, {1, 2}});
  return by::DiscreteBayesianNetwork(graph, {2, 2, 2},
                                     {{.6, .4}, {.9, .1, .3, .7}, {.95, .05, .2, .8, .3, .7, .05, .95}});
}

} // namespace

TEST(NetworkPlots, DiagramListsEveryTableRow) {
  const auto svg = by::network_diagram(rain(), {{0, 3}, {-5, 0}, {5, 0}}, {"Rain", "Sprinkler", "Wet"}).to_svg();
  for (const char* row : {"0.60  0.40", "Rain=1: 0.30  0.70", "Rain=1, Sprinkler=0: 0.30  0.70",
                          "Rain=0, Sprinkler=1: 0.20  0.80"})
    EXPECT_NE(svg.find(row), std::string::npos) << row;
}

TEST(NetworkPlots, MarginalBarsAreTheNetworksMarginals) {
  const auto net = rain();
  const auto p = by::plot_network_marginals(net, {"Rain", "Sprinkler", "Wet"}, {{2, 1}});
  const auto seg = of_kind(p, Kind::Segment);
  ASSERT_EQ(seg.size(), 2u);
  // Segment layers hold (x0, y0, x1, y1) pairs; row order is node 0 state 0, 1, node 1, ...
  std::vector<double> post;
  for (std::size_t k = 1; k < seg[1]->x.size(); k += 2) post.push_back(seg[1]->x[k]);
  std::vector<double> expected;
  for (std::size_t v = 0; v < 3; ++v)
    for (double q : net.marginal(v, {{2, 1}})) expected.push_back(q);
  ASSERT_EQ(post.size(), expected.size());
  for (std::size_t i = 0; i < post.size(); ++i) EXPECT_NEAR(post[i], expected[i], 1e-12);
  EXPECT_NE(p.subtitle_text().find("given Wet = 1"), std::string::npos);
}

TEST(BartPlots, StructureCountsAreConsistent) {
  std::mt19937_64 rng(3);
  std::uniform_real_distribution<double> u(-1, 1);
  datamunge::linalg::DenseMatrix<double> x(120, 2);
  std::vector<double> y(120);
  for (std::size_t i = 0; i < 120; ++i) {
    x(i, 0) = u(rng), x(i, 1) = u(rng) > 0;
    y[i] = (x(i, 0) > 0 ? 1.0 : -1.0) + 0.1 * u(rng);
  }
  const datamunge::stats::BART fit(x, y, {.num_trees = 10, .warmup = 50, .draws = 40});
  const auto leaves = fit.tree_leaf_counts();
  const auto splits = fit.variable_split_counts();
  ASSERT_EQ(leaves.size(), 40u);
  for (std::size_t d = 0; d < leaves.size(); ++d) {
    // A binary tree with L leaves has L - 1 splits.
    double internal = 0;
    for (auto l : leaves[d]) internal += static_cast<double>(l) - 1;
    EXPECT_DOUBLE_EQ(splits(d, 0) + splits(d, 1), internal);
  }
  const auto l = datamunge::stats::plot_bart(fit, x, {"x", "flag"}, {1});
  ASSERT_EQ(l.panel_count(), 4u);
  // The binary predictor's partial dependence is evaluated at its two values.
  const auto pts = of_kind(l.panel(3), Kind::Scatter);
  ASSERT_EQ(pts.size(), 1u);
  EXPECT_EQ(pts[0]->x, (std::vector<double>{0, 1}));
  // Its value at 0 is the posterior mean of the average prediction with flag = 0.
  datamunge::linalg::DenseMatrix<double> q = x;
  for (std::size_t i = 0; i < 120; ++i) q(i, 1) = 0;
  const auto mean = fit.predict(q);
  double avg = 0;
  for (double v : mean) avg += v / 120;
  EXPECT_NEAR(pts[0]->y[0], avg, 1e-9);
}
