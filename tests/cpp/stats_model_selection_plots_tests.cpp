/// @file stats_model_selection_plots_tests.cpp
/// @brief Checks model selection and resampling figures against directly computed values.

#include <datamunge/stats/model_selection_plots.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <random>
#include <set>

namespace s = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;

namespace {
/// @brief Noisy quadratic data for polynomial-degree experiments.
struct Poly {
  std::vector<double> x, y;
  explicit Poly(std::size_t n, unsigned seed = 1) {
    std::mt19937 g(seed);
    std::normal_distribution<double> z(0, 0.3);
    for (std::size_t i = 0; i < n; ++i) {
      const double t = -1 + 2.0 * i / (n - 1);
      x.push_back(t), y.push_back(t * t + z(g));
    }
  }
  /// @brief Mean squared error of a least-squares polynomial of @p degree fitted on @p tr, on @p te.
  double mse(int degree, const std::vector<std::size_t>& tr, const std::vector<std::size_t>& te) const {
    const int p = degree + 1;
    std::vector<std::vector<double>> a(p, std::vector<double>(p + 1, 0.0));
    for (auto i : tr)
      for (int r = 0; r < p; ++r) {
        for (int c = 0; c < p; ++c) a[r][c] += std::pow(x[i], r + c);
        a[r][p] += std::pow(x[i], r) * y[i];
      }
    for (int c = 0; c < p; ++c) {
      for (int r = c + 1; r < p; ++r) {
        const double f = a[r][c] / a[c][c];
        for (int k = c; k <= p; ++k) a[r][k] -= f * a[c][k];
      }
    }
    std::vector<double> b(p);
    for (int r = p - 1; r >= 0; --r) {
      double v = a[r][p];
      for (int k = r + 1; k < p; ++k) v -= a[r][k] * b[k];
      b[r] = v / a[r][r];
    }
    double e = 0;
    for (auto i : te) {
      double f = 0;
      for (int r = 0; r < p; ++r) f += b[r] * std::pow(x[i], r);
      e += (f - y[i]) * (f - y[i]) / te.size();
    }
    return e;
  }
};
} // namespace

TEST(ModelSelectionPlots, FoldsPartitionRows) {
  const auto f = s::kfold_indices(23, 4, 7);
  std::set<std::size_t> all;
  for (const auto& fold : f) {
    EXPECT_GE(fold.size(), 5u);
    all.insert(fold.begin(), fold.end());
  }
  EXPECT_EQ(all.size(), 23u);
}

TEST(ModelSelectionPlots, LearningAndValidationCurvesMatchDirectFits) {
  const Poly d(60);
  const s::FitScore fs = [&](const auto& tr, const auto& te) { return std::array<double, 2>{d.mse(2, tr, tr), d.mse(2, tr, te)}; };
  const auto lc = s::learning_curve(60, fs, {0.5, 1.0}, 5, 3);
  // At fraction 1 every fold trains on its full complement.
  const auto folds = s::kfold_indices(60, 5, 3);
  double direct = 0;
  for (const auto& te : folds) {
    std::vector<std::size_t> tr;
    for (std::size_t i = 0; i < 60; ++i)
      if (!std::ranges::binary_search(te, i)) tr.push_back(i);
    direct += d.mse(2, tr, te) / 5;
  }
  EXPECT_NEAR(lc.valid_mean[1], direct, 1e-12);
  EXPECT_DOUBLE_EQ(lc.sizes[1], 48);
  const auto plot = s::plot_learning_curve(lc, "MSE");
  bool found = false;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Line && sr.y == lc.valid_mean) found = true;
  EXPECT_TRUE(found);

  const auto vc = s::validation_curve(60, {1, 2, 3, 4, 5, 6}, [&](double p, const auto& tr, const auto& te) {
    return std::array<double, 2>{d.mse(static_cast<int>(p), tr, tr), d.mse(static_cast<int>(p), tr, te)}; },
    {.lower_is_better = true, .larger_is_simpler = false});
  EXPECT_GE(vc.params[vc.best], 2);           // a line underfits the quadratic
  EXPECT_LE(vc.params[vc.one_se], vc.params[vc.best]);
  EXPECT_LE(vc.valid_mean[vc.one_se], vc.valid_mean[vc.best] + vc.valid_se[vc.best]);
}

TEST(ModelSelectionPlots, GridAndHistory) {
  const auto plot = s::plot_hyperparameter_grid({1, 2, 3}, {0.1, 1}, {{0.5, 0.2, 0.3}, {0.4, 0.6, 0.1}}, "a", "b", true);
  EXPECT_EQ(plot.subtitle_text(), "best 0.1 at a = 3, b = 1");
  const auto h = s::plot_search_history({3, 2, 4, 1, 5}, true);
  // The step curve's levels are the running minima 3, 2, 1 (steps() repeats each corner).
  auto levels = h.series()[1].y;
  levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
  EXPECT_EQ(levels, (std::vector<double>{3, 2, 1}));
  const auto pc = s::plot_trials_parallel({{1, 10}, {2, 30}, {3, 20}}, {"u", "v"}, {0.1, 0.9, 0.5});
  // The last polyline is the best trial: u normalized to 0.5, v to 1, score to 1.
  std::vector<double> last;
  for (const auto& sr : pc.series())
    if (sr.kind == Kind::Line && sr.x.size() == 3) last = sr.y;
  EXPECT_EQ(last, (std::vector<double>{0.5, 1.0, 1.0}));
}

TEST(ModelSelectionPlots, NestedCvAndCorrectedComparison) {
  const Poly d(48, 4);
  const auto r = s::nested_cross_validation(48, {1, 2, 5}, [&](double p, const auto& tr, const auto& te) {
    return std::array<double, 2>{0.0, d.mse(static_cast<int>(p), tr, te)}; }, 4, 3, true);
  ASSERT_EQ(r.outer_score.size(), 4u);
  for (std::size_t o = 0; o < 4; ++o) {
    const auto k = std::ranges::min_element(r.inner_mean[o]) - r.inner_mean[o].begin();
    EXPECT_EQ(r.selected[o], r.params[k]);
  }
  EXPECT_EQ(s::plot_nested_cv(r, "degree").panel_count(), 2u);
  const auto c = s::corrected_comparison({0.9, 0.8, 0.85, 0.88}, {0.8, 0.82, 0.75, 0.8}, 1.0 / 3);
  const std::vector<double> diff{0.1, -0.02, 0.1, 0.08};
  const double m = 0.065, var = (0.035 * 0.035 + 0.085 * 0.085 + 0.035 * 0.035 + 0.015 * 0.015) / 3;
  EXPECT_NEAR(c.mean_difference, m, 1e-12);
  EXPECT_NEAR(c.standard_error, std::sqrt((0.25 + 1.0 / 3) * var), 1e-12);
  EXPECT_LT(c.lower, m);
  EXPECT_GT(c.p_value, 0);
  EXPECT_EQ(s::plot_fold_scores({{1, 2}, {2, 3}}, {"a", "b"}).series().empty(), false);
}

TEST(ModelSelectionPlots, BootstrapAndPermutationFigures) {
  const auto b = s::bootstrap_summary(2.5, {1, 2, 2.5, 3, 4, 3.5, 2, 2.8}, {}, 0.9);
  const auto plot = s::plot_bootstrap(b);
  // The percentile bar spans the percentile interval.
  bool found = false;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Segment && sr.x.size() == 6 && sr.x[0] == b.percentile_interval.first &&
        sr.x[1] == b.percentile_interval.second) found = true;
  EXPECT_TRUE(found);
  double total = 0;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Polygon) total += sr.y[2];
  EXPECT_DOUBLE_EQ(total, 8);  // every replicate is counted once

  const auto r = s::permutation_test_two_sample({1, 2, 3, 4}, {3, 4, 5, 6, 7}, {}, {500, s::Alternative::TwoSided, 3});
  const auto np = s::plot_permutation_null(r, s::Alternative::TwoSided);
  EXPECT_DOUBLE_EQ(np.reference_lines()[0].value, r.observed);
}

TEST(ModelSelectionPlots, JackknifeAfterBootstrapFlagsTheOutlier) {
  const auto mean = [](const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); };
  const auto j = s::jackknife_after_bootstrap({1, 2, 1.5, 2.2, 1.8, 12}, mean, 2000, 2);
  // The outlier has the largest influence, and dropping it shrinks the spread of replicates.
  EXPECT_EQ(std::ranges::max_element(j.influence) - j.influence.begin(), 5);
  const std::size_t q95 = 6, q05 = 0;
  EXPECT_LT(j.quantiles[q95][5] - j.quantiles[q05][5], j.overall[q95] - j.overall[q05]);
}

TEST(ModelSelectionPlots, StabilityPathAndBiasVariance) {
  datamunge::linalg::DenseMatrix<double> x(6, 3);
  for (std::size_t i = 0; i < 6; ++i) x(i, 0) = i, x(i, 1) = 1.0 * (i % 2), x(i, 2) = 0.5 * i;
  const auto r = s::stability_selection(x, {0, 1, 0, 1, 0, 1}, {0.1, 1, 10},
      [](const auto&, const auto&, double level) { return level < 5 ? std::vector<std::size_t>{1} : std::vector<std::size_t>{}; },
      {.subsamples = 10});
  const auto plot = s::plot_stability_path(r, {"a", "b", "c"}, 0.6);
  ASSERT_EQ(plot.legend_entries().size(), 1u);
  EXPECT_EQ(plot.legend_entries()[0].label, "b");
  bool found = false;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Line && sr.y == std::vector<double>{1, 1, 0}) found = true;
  EXPECT_TRUE(found);
  const auto bv = s::bias_variance({0, 1}, {{{0.5, 1.5}, {0.5, 1.5}}, {{0, 2}, {0, 0}}}, 0.1);
  EXPECT_DOUBLE_EQ(bv.bias2[0], 0.25);
  EXPECT_DOUBLE_EQ(bv.variance[0], 0);
  EXPECT_DOUBLE_EQ(bv.bias2[1], 0);
  EXPECT_DOUBLE_EQ(bv.variance[1], 0.5);
  EXPECT_DOUBLE_EQ(bv.error[1], 0.6);
}
