/// @file stats_classifier_plots_tests.cpp
/// @brief Checks classifier evaluation curves and figures against hand-computed rates.

#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/classifier_plots.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <random>

namespace s = datamunge::stats;
namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;

namespace {
/// @brief Binary labels and noisy scores with a given separation.
std::pair<std::vector<int>, std::vector<double>> binormal(std::size_t n, double shift, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<double> z;
  std::vector<int> t(n);
  std::vector<double> sc(n);
  for (std::size_t i = 0; i < n; ++i) {
    t[i] = i % 2;
    sc[i] = z(gen) + shift * t[i];
  }
  return {t, sc};
}
} // namespace

TEST(ClassifierPlots, ConfusionMatrixCountsAndRates) {
  const std::vector<std::string> t{"a", "a", "a", "b", "b", "c"}, p{"a", "b", "a", "b", "c", "c"};
  const auto cm = s::confusion_matrix(t, p);
  EXPECT_EQ(cm.labels, (std::vector<std::string>{"a", "b", "c"}));
  EXPECT_EQ(cm.counts[0], (std::vector<std::size_t>{2, 1, 0}));
  EXPECT_EQ(cm.counts[1], (std::vector<std::size_t>{0, 1, 1}));
  EXPECT_DOUBLE_EQ(cm.row_rates()[0][0], 2.0 / 3);
  EXPECT_DOUBLE_EQ(cm.accuracy(), 4.0 / 6);
  const auto plot = s::plot_confusion_matrix(t, p, true);
  std::vector<std::string> texts;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Text) texts.push_back(sr.label);
  EXPECT_EQ(texts[0], "0.67 (2)");
  EXPECT_THROW(s::confusion_matrix({"a"}, {"z"}, {"a"}), std::invalid_argument);
  const auto m = s::class_metrics(cm);
  EXPECT_DOUBLE_EQ(m[1].precision, 0.5);
  EXPECT_DOUBLE_EQ(m[1].recall, 0.5);
  EXPECT_DOUBLE_EQ(m[2].f1, 2 * 0.5 * 1.0 / 1.5);
  EXPECT_EQ(m[0].support, 3u);
}

TEST(ClassifierPlots, RocPointsEqualComputedRatesAndAucMatchesMannWhitney) {
  const auto [t, sc] = binormal(400, 1.0, 1);
  const auto r = s::roc_curve(t, sc);
  // Each point equals the rates of the rule score >= threshold.
  for (std::size_t k = 1; k < r.fpr.size(); k += 37) {
    double tp = 0, fp = 0, P = 0, N = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
      (t[i] ? P : N) += 1;
      if (sc[i] >= r.thresholds[k]) (t[i] ? tp : fp) += 1;
    }
    EXPECT_DOUBLE_EQ(r.tpr[k], tp / P);
    EXPECT_DOUBLE_EQ(r.fpr[k], fp / N);
  }
  double wins = 0, pairs = 0;
  for (std::size_t i = 0; i < t.size(); ++i)
    for (std::size_t j = 0; j < t.size(); ++j)
      if (t[i] == 1 && t[j] == 0) pairs += 1, wins += sc[i] > sc[j] ? 1.0 : sc[i] == sc[j] ? 0.5 : 0.0;
  EXPECT_NEAR(r.auc, wins / pairs, 1e-12);
  const auto plot = s::plot_roc(t, {sc}, {.names = {"m"}, .band = true});
  const auto& line = plot.series()[1];
  EXPECT_EQ(line.x, r.fpr);
  EXPECT_EQ(line.y, r.tpr);
  EXPECT_NE(plot.legend_entries()[0].label.find(std::format("AUC {:.3f} (", r.auc)), std::string::npos);
  EXPECT_THROW(s::roc_curve({0, 0}, {1, 2}), std::invalid_argument);
}

TEST(ClassifierPlots, MulticlassRocAverages) {
  const std::vector<std::size_t> t{0, 0, 1, 1, 2, 2};
  const std::vector<std::vector<double>> p{{.7, .2, .1}, {.4, .5, .1}, {.3, .6, .1}, {.2, .3, .5}, {.1, .1, .8}, {.3, .2, .5}};
  const auto m = s::multiclass_roc(t, p, {"a", "b", "c"});
  ASSERT_EQ(m.per_class.size(), 3u);
  double mean = 0;
  for (const auto& r : m.per_class) mean += r.auc / 3;
  EXPECT_DOUBLE_EQ(m.macro_auc, mean);
  // Micro average pools 18 (observation, class) pairs.
  std::vector<int> pt;
  std::vector<double> ps;
  for (std::size_t i = 0; i < 6; ++i)
    for (std::size_t k = 0; k < 3; ++k) pt.push_back(t[i] == k), ps.push_back(p[i][k]);
  EXPECT_DOUBLE_EQ(m.micro.auc, s::roc_curve(pt, ps).auc);
  EXPECT_DOUBLE_EQ(m.macro_tpr.back(), 1.0);
}

TEST(ClassifierPlots, PrecisionRecallAndAveragePrecision) {
  const auto pr = s::pr_curve({1, 0, 1, 1, 0}, {0.9, 0.8, 0.7, 0.4, 0.3});
  EXPECT_EQ(pr.precision, (std::vector<double>{1, 1, 0.5, 2.0 / 3, 0.75, 0.6}));
  EXPECT_NEAR(pr.average_precision, (1.0 / 3) * 1 + (1.0 / 3) * (2.0 / 3) + (1.0 / 3) * 0.75, 1e-12);
  EXPECT_DOUBLE_EQ(pr.prevalence, 0.6);
  const auto plot = s::plot_precision_recall({1, 0, 1, 1, 0}, {{0.9, 0.8, 0.7, 0.4, 0.3}});
  EXPECT_DOUBLE_EQ(plot.reference_lines()[0].value, 0.6);
}

TEST(ClassifierPlots, CalibrationBinsAndEce) {
  const std::vector<int> t{0, 0, 1, 1, 1, 0, 1, 1};
  const std::vector<double> p{0.1, 0.2, 0.3, 0.6, 0.7, 0.75, 0.9, 0.95};
  const auto c = s::calibration_curve(t, p, 4);
  // Bins [0,.25): .1 .2 -> obs 0; [.25,.5): .3 -> 1; [.5,.75): .6 .7 -> 1; [.75,1]: .75 .9 .95 -> 2/3.
  EXPECT_EQ(c.count, (std::vector<std::size_t>{2, 1, 2, 3}));
  EXPECT_DOUBLE_EQ(c.observed[3], 2.0 / 3);
  const double ece = (2 * 0.15 + 1 * 0.7 + 2 * 0.35 + 3 * std::abs(2.0 / 3 - (0.75 + 0.9 + 0.95) / 3)) / 8;
  EXPECT_NEAR(c.ece, ece, 1e-12);
  for (std::size_t k = 0; k < c.observed.size(); ++k) {
    EXPECT_LE(c.lower[k], c.observed[k]);
    EXPECT_GE(c.upper[k], c.observed[k]);
  }
  const auto plot = s::plot_calibration(t, {p}, {"m"}, 4);
  bool found = false;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Line && sr.y == c.observed) found = true;
  EXPECT_TRUE(found);
  EXPECT_THROW(s::calibration_curve({1}, {1.5}), std::invalid_argument);
}

TEST(ClassifierPlots, ThresholdGainsKsDecisionAndCost) {
  const std::vector<int> t{1, 0, 1, 0, 1, 0};
  const std::vector<double> sc{0.9, 0.8, 0.7, 0.4, 0.35, 0.1};
  const auto th = s::threshold_curve(t, sc);
  EXPECT_EQ(th.thresholds.front(), 0.1);
  // At threshold 0.7: predicted positive {.9,.8,.7}: TP 2, FP 1.
  const auto k = static_cast<std::size_t>(std::ranges::find(th.thresholds, 0.7) - th.thresholds.begin());
  EXPECT_DOUBLE_EQ(th.sensitivity[k], 2.0 / 3);
  EXPECT_DOUBLE_EQ(th.specificity[k], 2.0 / 3);
  EXPECT_DOUBLE_EQ(th.precision[k], 2.0 / 3);
  const auto gc = s::gains_curve(t, sc);
  EXPECT_DOUBLE_EQ(gc.share_captured[3], 2.0 / 3);
  EXPECT_DOUBLE_EQ(gc.lift[1], (1.0 / 3) / (1.0 / 6));
  const auto ks = s::ks_separation(t, sc);
  EXPECT_NEAR(ks.statistic, 1.0 / 3, 1e-12);
  const auto dc = s::decision_curve(t, sc, {0.5});
  EXPECT_DOUBLE_EQ(dc.net_benefit[0], 2.0 / 6 - 1.0 / 6);
  EXPECT_DOUBLE_EQ(dc.treat_all[0], 0.5 - 0.5);
  const auto cc = s::cost_curve(s::roc_curve(t, sc), 101);
  EXPECT_DOUBLE_EQ(cc.envelope.front(), 0.0);  // always-negative classifier at pc = 0
  EXPECT_DOUBLE_EQ(cc.envelope.back(), 0.0);
  EXPECT_LE(*std::max_element(cc.envelope.begin(), cc.envelope.end()), 0.5);
  EXPECT_EQ(s::plot_gains_lift(t, {sc}).panel_count(), 2u);
  EXPECT_EQ(s::plot_det(t, {sc}).series().size(), 2u);
}

TEST(ClassifierPlots, RegionViewsClassifyTheGrid) {
  // Classifier on three features: class 1 when f0 + f2 > 1.
  const s::FeatureClassifier f = [](const std::vector<double>& x) { return x[0] + x[2] > 1 ? std::size_t{1} : std::size_t{0}; };
  const auto slice = s::plot_decision_regions_slice(f, {0, 0, 0.6}, 0, 1, {0, 1, 0, 1}, {"a", "b"}, 50, {"u", "v", "w"});
  EXPECT_EQ(slice.subtitle_text(), "held: w = 0.6");
  // Every region rectangle's colour matches the class at its centre (x > 0.4 gives class 1).
  for (const auto& sr : slice.series()) {
    if (sr.kind != Kind::Polygon) continue;
    const double cx = 0.5 * (sr.x[0] + sr.x[0] + 1.0 / 50);
    const std::size_t want = cx + 0.6 > 1 ? 1 : 0;
    EXPECT_EQ(sr.color.r, g::tint(g::class_color(want), 0.75).r);
  }
  std::vector<std::vector<double>> data;
  std::vector<std::size_t> truth;
  for (int i = 0; i < 40; ++i) {
    const double a = i / 10.0;
    data.push_back({a, 2 * a + 0.01 * (i % 3), 0.5});
    truth.push_back(a > 2 ? 1 : 0);
  }
  const auto pca = s::plot_decision_regions_pca(data, truth, [](const std::vector<double>& x) {
    return x[0] > 2 ? std::size_t{1} : std::size_t{0}; }, {"low", "high"}, 40);
  EXPECT_EQ(pca.x_label_text().substr(0, 4), "PC1 ");
  auto plot = g::RPlot::create();
  EXPECT_EQ(s::add_misclassifications(plot, {0, 1, 2}, {0, 1, 2}, {0, 1, 1}, {0, 0, 1}), 1u);
  const auto surf = s::plot_probability_surface([](double x, double y) {
    const double q = 1 / (1 + std::exp(-(x + y)));
    return std::vector<double>{1 - q, q}; }, {-2, 2, -2, 2}, {.resolution = 21});
  bool boundary = false;
  for (const auto& sr : surf.series())
    if (sr.kind == Kind::Segment && sr.stroke_width == 2.0) {
      boundary = true;
      for (std::size_t k = 0; k < sr.x.size(); ++k) EXPECT_NEAR(sr.x[k] + sr.y[k], 0.0, 0.05);
    }
  EXPECT_TRUE(boundary);
}
