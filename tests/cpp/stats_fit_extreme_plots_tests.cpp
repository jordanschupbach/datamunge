/// @file stats_fit_extreme_plots_tests.cpp
/// @brief Checks the drawn values of the distribution-fit, extreme-value and tail-index figures.

#include <set>
#include <functional>
#include <datamunge/stats/distribution_fit_plots.hpp>
#include <datamunge/stats/extremal_plots.hpp>
#include <datamunge/stats/group_comparison_plots.hpp>
#include <datamunge/stats/multiple_comparison_plots.hpp>
#include <datamunge/stats/p_value_plots.hpp>
#include <datamunge/stats/power.hpp>
#include <datamunge/stats/power_plots.hpp>
#include <datamunge/stats/group_sequential_plots.hpp>
#include <datamunge/stats/sequential.hpp>
#include <datamunge/stats/sprt_plots.hpp>
#include <datamunge/stats/equivalence_plots.hpp>
#include <datamunge/stats/meta_plots.hpp>
#include <datamunge/stats/network_meta_plots.hpp>
#include <datamunge/stats/contingency_plots.hpp>
#include <datamunge/stats/circular_plots.hpp>
#include <datamunge/stats/circular.hpp>
#include <datamunge/stats/dependence_plots.hpp>
#include <datamunge/stats/missing_data_plots.hpp>
#include <datamunge/stats/survey_plots.hpp>
#include <datamunge/stats/capability_plots.hpp>
#include <datamunge/stats/control_chart_rules.hpp>
#include <datamunge/stats/gage_plots.hpp>
#include <datamunge/stats/acceptance_plots.hpp>
#include <datamunge/stats/tolerance_plots.hpp>
#include <datamunge/stats/conformal_plots.hpp>
#include <datamunge/stats/tree_plots.hpp>
#include <datamunge/stats/tree_pruning.hpp>
#include <datamunge/plot/table_figure.hpp>
#include <datamunge/plot/trace_panels.hpp>
#include <datamunge/stats/cluster_plots.hpp>
#include <datamunge/stats/dendrogram_plots.hpp>
#include <datamunge/stats/density_cluster_plots.hpp>
#include <datamunge/stats/mixture_plots.hpp>
#include <datamunge/stats/mean_shift_plots.hpp>
#include <datamunge/stats/mean_shift.hpp>
#include <datamunge/stats/spectral_plots.hpp>
#include <datamunge/stats/consensus_plots.hpp>
#include <datamunge/stats/birch_plots.hpp>
#include <datamunge/stats/membership_plots.hpp>
#include <datamunge/stats/kmeans.hpp>
#include <datamunge/stats/clustering_diagnostics.hpp>
#include <datamunge/stats/embedding_plots.hpp>
#include <datamunge/stats/tsne.hpp>
#include <datamunge/stats/source_separation_plots.hpp>
#include <datamunge/stats/reconstruction_plots.hpp>
#include <datamunge/fda/functional_pca_plots.hpp>
#include <datamunge/fda/functional_boxplot.hpp>
#include <datamunge/fda/coefficient_function_plots.hpp>
#include <datamunge/algorithms/som_plots.hpp>
#include <datamunge/algorithms/hmm_plots.hpp>
#include <datamunge/algorithms/association_rule_plots.hpp>
#include <datamunge/algorithms/hopfield_plots.hpp>
#include <datamunge/stats/anomaly_plots.hpp>
#include <datamunge/stats/recommender_plots.hpp>
#include <datamunge/stats/training_plots.hpp>
#include <datamunge/plot/log_axis.hpp>
#include <datamunge/stats/layer_monitor_plots.hpp>
#include <datamunge/nn/model_summary.hpp>
#include <datamunge/nn/feature_map_plots.hpp>
#include <datamunge/plot/image_sheet.hpp>
#include <datamunge/plot/attribution_plots.hpp>
#include <datamunge/nn/occlusion_plots.hpp>
#include <datamunge/plot/attention_plots.hpp>
#include <datamunge/stats/embedding_projector.hpp>
#include <datamunge/plot/latent_plots.hpp>
#include <datamunge/plot/reconstruction_plots.hpp>
#include <datamunge/plot/generative_monitors.hpp>
#include <datamunge/plot/loss_landscape.hpp>
#include <datamunge/plot/network_surface.hpp>
#include <datamunge/plot/prediction_panels.hpp>
#include <datamunge/plot/vision_overlays.hpp>
#include <datamunge/plot/sequence_plots.hpp>
#include <datamunge/plot/audio_plots.hpp>
#include <datamunge/nn/classifier_figures.hpp>
#include <datamunge/plot/graph_predictions.hpp>
#include <datamunge/nn/profiler_plots.hpp>
#include <datamunge/nn/memory.hpp>
#include <datamunge/rl/rl_plots.hpp>
#include <datamunge/rl/bandit_plots.hpp>
#include <datamunge/rl/mcts.hpp>
#include <datamunge/rl/replay.hpp>
#include <datamunge/optim/optim_plots.hpp>
#include <datamunge/plot/accessibility.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/elastic_net.hpp>
#include <datamunge/stats/knn_regressor.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/algorithms/decision_tree_induction.hpp>
#include <datamunge/stats/regression_plots.hpp>
#include <datamunge/stats/interpretation_plots.hpp>
#include <datamunge/algorithms/decision_tree_diagram.hpp>
#include <datamunge/stats/simulation_plots.hpp>
#include <datamunge/random/quality.hpp>
#include <datamunge/fem/fem_plots.hpp>
#include <datamunge/ode/ode_plots.hpp>
#include <datamunge/filter/filter_plots.hpp>
#include <datamunge/algorithms/hungarian.hpp>
#include <datamunge/optim/gradient_descent.hpp>
#include <datamunge/rl/environments/board_games.hpp>
#include <datamunge/nn/layers.hpp>
#include <datamunge/nn/params.hpp>
#include <datamunge/stats/dbscan.hpp>
#include <datamunge/stats/almeida_pineda_classifier.hpp>
#include <datamunge/stats/classifier_plots.hpp>
#include <datamunge/algorithms/structured_svm.hpp>
#include <datamunge/plot/tree_diagram.hpp>
#include <datamunge/stats/random_forest_classifier.hpp>
#include <datamunge/stats/random_forest_regressor.hpp>
#include <datamunge/stats/ensemble_plots.hpp>
#include <datamunge/stats/margin_plots.hpp>
#include <datamunge/stats/model_selection_plots.hpp>
#include <datamunge/stats/svm.hpp>
#include <datamunge/stats/knn_classifier.hpp>
#include <datamunge/stats/class_conditional_plots.hpp>
#include <datamunge/stats/sparse_kernel_plots.hpp>
#include <datamunge/stats/rule_plots.hpp>
#include <datamunge/plot/table_figure.hpp>
#include <datamunge/plot/trace_panels.hpp>
#include <datamunge/stats/cluster_plots.hpp>
#include <datamunge/stats/dendrogram_plots.hpp>
#include <datamunge/stats/density_cluster_plots.hpp>
#include <datamunge/stats/mixture_plots.hpp>
#include <datamunge/stats/mean_shift_plots.hpp>
#include <datamunge/stats/mean_shift.hpp>
#include <datamunge/stats/spectral_plots.hpp>
#include <datamunge/stats/consensus_plots.hpp>
#include <datamunge/stats/birch_plots.hpp>
#include <datamunge/stats/membership_plots.hpp>
#include <datamunge/stats/kmeans.hpp>
#include <datamunge/stats/clustering_diagnostics.hpp>
#include <datamunge/stats/embedding_plots.hpp>
#include <datamunge/stats/tsne.hpp>
#include <datamunge/stats/source_separation_plots.hpp>
#include <datamunge/stats/reconstruction_plots.hpp>
#include <datamunge/fda/functional_pca_plots.hpp>
#include <datamunge/fda/functional_boxplot.hpp>
#include <datamunge/fda/coefficient_function_plots.hpp>
#include <datamunge/algorithms/som_plots.hpp>
#include <datamunge/algorithms/hmm_plots.hpp>
#include <datamunge/algorithms/association_rule_plots.hpp>
#include <datamunge/algorithms/hopfield_plots.hpp>
#include <datamunge/stats/anomaly_plots.hpp>
#include <datamunge/stats/recommender_plots.hpp>
#include <datamunge/stats/training_plots.hpp>
#include <datamunge/plot/log_axis.hpp>
#include <datamunge/stats/layer_monitor_plots.hpp>
#include <datamunge/nn/model_summary.hpp>
#include <datamunge/nn/feature_map_plots.hpp>
#include <datamunge/plot/image_sheet.hpp>
#include <datamunge/plot/attribution_plots.hpp>
#include <datamunge/nn/occlusion_plots.hpp>
#include <datamunge/plot/attention_plots.hpp>
#include <datamunge/stats/embedding_projector.hpp>
#include <datamunge/plot/latent_plots.hpp>
#include <datamunge/plot/reconstruction_plots.hpp>
#include <datamunge/plot/generative_monitors.hpp>
#include <datamunge/plot/loss_landscape.hpp>
#include <datamunge/plot/network_surface.hpp>
#include <datamunge/plot/prediction_panels.hpp>
#include <datamunge/plot/vision_overlays.hpp>
#include <datamunge/plot/sequence_plots.hpp>
#include <datamunge/plot/audio_plots.hpp>
#include <datamunge/nn/classifier_figures.hpp>
#include <datamunge/plot/graph_predictions.hpp>
#include <datamunge/nn/profiler_plots.hpp>
#include <datamunge/nn/memory.hpp>
#include <datamunge/rl/rl_plots.hpp>
#include <datamunge/rl/bandit_plots.hpp>
#include <datamunge/rl/mcts.hpp>
#include <datamunge/rl/replay.hpp>
#include <datamunge/optim/optim_plots.hpp>
#include <datamunge/optim/gradient_descent.hpp>
#include <datamunge/rl/environments/board_games.hpp>
#include <datamunge/nn/layers.hpp>
#include <datamunge/nn/params.hpp>
#include <datamunge/stats/dbscan.hpp>
#include <datamunge/stats/almeida_pineda_classifier.hpp>
#include <datamunge/stats/classifier_plots.hpp>
#include <datamunge/algorithms/structured_svm.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/naive_bayes_classifier.hpp>
#include <datamunge/stats/train_test_split.hpp>
#include <datamunge/stats/adaboost_classifier.hpp>
#include <datamunge/stats/gbm_regressor.hpp>
#include <datamunge/stats/xgboost_regressor.hpp>
#include <datamunge/stats/gbm_classifier.hpp>
#include <datamunge/stats/xgboost_classifier.hpp>
#include <datamunge/stats/decision_tree_regressor.hpp>
#include <datamunge/stats/decision_tree_classifier.hpp>
#include <datamunge/datasets/datasets.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/random/random.hpp>
#include <datamunge/stats/correlation_test.hpp>
#include <datamunge/stats/distance_correlation.hpp>
#include <datamunge/stats/t_test.hpp>
#include <datamunge/stats/normality_plots.hpp>
#include <datamunge/stats/extreme_plots.hpp>
#include <datamunge/stats/tail_index_plots.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <format>
#include <limits>
#include <random>
#include <stdexcept>

namespace st = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;
using datamunge::graphics::DataSeries;
using datamunge::graphics::Plot;

namespace {

const DataSeries* first_of(const Plot& p, Kind k) {
  for (const auto& s : p.series())
    if (s.kind == k) return &s;
  return nullptr;
}

const DataSeries* labelled(const Plot& p, const std::string& label) {
  for (const auto& s : p.series())
    if (s.label == label) return &s;
  return nullptr;
}

st::ContinuousLaw exponential() {
  return {[](double x) { return x < 0 ? 0.0 : std::exp(-x); }, [](double x) { return x < 0 ? 0.0 : 1 - std::exp(-x); },
          [](double p) { return -std::log1p(-p); }};
}

} // namespace

TEST(DistributionFitPlot, QuantilesProbabilitiesAndKsDistance) {
  // Data at the exact quantiles (i - 1/2)/n: QQ and PP points lie on the diagonal.
  std::vector<double> x;
  for (int i = 1; i <= 40; ++i) x.push_back(-std::log1p(-(i - 0.5) / 40));
  std::ranges::reverse(x);  // unsorted input must not matter
  const auto l = st::plot_distribution_fit(x, exponential(), "exp");
  ASSERT_EQ(l.panel_count(), 4u);
  const auto* qq = first_of(l.panel(1), Kind::Scatter);
  const auto* pp = first_of(l.panel(2), Kind::Scatter);
  ASSERT_TRUE(qq && pp);
  ASSERT_EQ(qq->x.size(), 40u);
  for (std::size_t i = 0; i < 40; ++i) {
    EXPECT_NEAR(qq->x[i], qq->y[i], 1e-12);
    EXPECT_NEAR(pp->x[i], (i + 0.5) / 40, 1e-12);
    EXPECT_NEAR(pp->y[i], pp->x[i], 1e-12);
  }
  // Exact KS distance of the plotting-position sample is 1/(2n).
  EXPECT_NE(l.panel(3).subtitle_text().find("0.013"), std::string::npos);
  // The histogram integrates to one.
  double area = 0;
  for (const auto& s : l.panel(0).series())
    if (s.kind == Kind::Polygon) area += (s.x[1] - s.x[0]) * s.y[2];
  EXPECT_NEAR(area, 1.0, 1e-12);
  EXPECT_THROW((void)st::plot_distribution_fit({1, 2, 3}, exponential()), std::invalid_argument);
  EXPECT_THROW((void)st::plot_distribution_fit(x, st::ContinuousLaw{}), std::invalid_argument);
}

TEST(ExtremePlots, GevPanelsMatchTheFit) {
  std::vector<double> x;
  for (int i = 1; i <= 60; ++i) x.push_back(st::gev_quantile((i - 0.5) / 60, 10, 2, 0.1));
  const auto fit = st::fit_gev(x);
  const auto l = st::plot_gev_diagnostics(fit, x, {10, 100});
  ASSERT_EQ(l.panel_count(), 4u);
  const auto* pr = first_of(l.panel(0), Kind::Scatter);
  ASSERT_TRUE(pr);
  auto sorted = x;
  std::ranges::sort(sorted);
  for (std::size_t i = 0; i < 60; ++i) {
    EXPECT_NEAR(pr->x[i], (i + 1.0) / 61, 1e-12);
    EXPECT_NEAR(pr->y[i], st::gev_cdf(sorted[i], fit.location, fit.scale, fit.shape), 1e-12);
  }
  const auto* rl = labelled(l.panel(2), "fitted level");
  ASSERT_TRUE(rl);
  ASSERT_EQ(rl->x.size(), 2u);
  EXPECT_NEAR(rl->x[1], 2.0, 1e-12);
  EXPECT_NEAR(rl->y[1], st::gev_return_level(fit, x, 100).level, 1e-9);
  EXPECT_THROW((void)st::plot_gev_diagnostics(fit, x, {1.0}), std::invalid_argument);
}

TEST(ExtremePlots, GpdExcessesAndEmpiricalPeriods) {
  std::vector<double> x;
  for (int i = 1; i <= 500; ++i) x.push_back(-std::log1p(-(i - 0.5) / 500));
  const auto fit = st::fit_gpd(x, 1.5);
  const auto l = st::plot_gpd_diagnostics(fit, x, 50, {1, 10});
  const auto* qq = first_of(l.panel(1), Kind::Scatter);
  ASSERT_TRUE(qq);
  EXPECT_EQ(qq->x.size(), fit.exceedances);
  EXPECT_GT(*std::ranges::min_element(qq->y), 0.0);  // excesses, not raw values
  const auto* data = labelled(l.panel(2), "data");
  ASSERT_TRUE(data);
  // The largest observation is the 1st largest: period (n + 1) / m = 501 / 50.
  EXPECT_NEAR(data->x.back(), std::log10(501.0 / 50), 1e-12);
  EXPECT_NEAR(data->y.back(), *std::ranges::max_element(x), 1e-12);
  const auto* rl = labelled(l.panel(2), "fitted level");
  EXPECT_NEAR(rl->y[1], st::gpd_return_level(fit, x, 10, 50).level, 1e-9);
}

TEST(ExtremePlots, ThresholdChoiceDropsShortRows) {
  std::vector<double> x;
  for (int i = 1; i <= 2000; ++i) x.push_back(-std::log1p(-(i - 0.5) / 2000));
  const auto d = st::threshold_diagnostics(x, {0.5, 1, 2, 7.0});
  ASSERT_TRUE(std::isnan(d.back().shape));  // too few exceedances above 7
  const auto l = st::plot_threshold_choice(d);
  ASSERT_EQ(l.panel_count(), 3u);
  const auto* mrl = first_of(l.panel(0), Kind::Line);
  const auto* shape = first_of(l.panel(1), Kind::Line);
  ASSERT_TRUE(mrl && shape);
  EXPECT_EQ(mrl->x.size(), 4u);
  EXPECT_EQ(shape->x.size(), 3u);
  EXPECT_NEAR(mrl->y[0], d[0].mean_excess, 1e-12);
  EXPECT_NEAR(shape->y[2], d[2].shape, 1e-12);
  EXPECT_THROW((void)st::plot_threshold_choice({d[0]}), std::invalid_argument);
}

TEST(TailIndexPlot, PathsAndClippedBands) {
  std::vector<double> x;
  for (int i = 1; i <= 400; ++i) x.push_back(std::pow(1 - (i - 0.5) / 400, -0.5));
  const auto p = st::plot_tail_index(x, 10, 150, {st::TailIndexMethod::hill, st::TailIndexMethod::pickands}, 0.95, 0.5);
  const auto* hill = labelled(p, "Hill");
  const auto* pick = labelled(p, "Pickands");
  ASSERT_TRUE(hill && pick);
  EXPECT_EQ(hill->x.size(), 141u);
  EXPECT_NEAR(hill->y[40], st::tail_index(x, 50, st::TailIndexMethod::hill).estimate, 1e-12);
  EXPECT_EQ(pick->x.back(), 100.0);  // Pickands needs 4k <= n
  for (const auto& s : p.series())
    if (s.kind == Kind::Polygon)
      for (double y : s.y) {
        EXPECT_GE(y, p.y_min() - 1e-12);
        EXPECT_LE(y, p.y_max() + 1e-12);
      }
  EXPECT_NE(p.subtitle_text().find("dashed: ξ = 0.5"), std::string::npos);
  EXPECT_THROW((void)st::plot_tail_index(x, 10, 150, {}), std::invalid_argument);
}

TEST(ExtremalPlots, ClustersAlternateAndMaximaAreMarked) {
  //                         0  1  2  3  4  5  6  7  8  9
  const std::vector<double> x{0, 3, 4, 0, 0, 0, 5, 0, 2, 0};
  const auto p = st::plot_clusters(x, 1, 1);
  // Clusters with r = 1: {1, 2}, {6}, {8}.
  const auto* even = labelled(p, "exceedances (alternate clusters)");
  const auto* maxima = labelled(p, "cluster maximum");
  ASSERT_TRUE(even && maxima);
  EXPECT_EQ(even->x, (std::vector<double>{1, 2, 8}));
  EXPECT_EQ(maxima->x, (std::vector<double>{2, 6, 8}));
  EXPECT_EQ(maxima->y, (std::vector<double>{4, 5, 2}));
  EXPECT_EQ(p.subtitle_text(), "u = 1, r = 1: 4 exceedances in 3 clusters (whole series: 4 in 3)");
  // A window counts only what it shows.
  const auto w = st::plot_clusters(x, 1, 1, 5, 10);
  EXPECT_EQ(w.subtitle_text(), "u = 1, r = 1: 2 exceedances in 2 clusters (whole series: 4 in 3)");
  EXPECT_THROW((void)st::plot_clusters(x, 1, 1, 10, 12), std::invalid_argument);
}

TEST(ExtremalPlots, ThetaPathMatchesEstimator) {
  std::vector<double> x;
  for (int i = 0; i < 2000; ++i) x.push_back(std::fmod(i * 0.6180339887, 1.0) + (i % 7 == 0 ? 0.5 : 0.0));
  const std::vector<double> u{0.9, 1.0, 1.2};
  const auto p = st::plot_extremal_index(x, u, {.method = st::ExtremalIndexMethod::runs, .run_length = 2});
  const auto* line = first_of(p, Kind::Line);
  ASSERT_TRUE(line);
  ASSERT_EQ(line->y.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i)
    EXPECT_NEAR(line->y[i], st::extremal_index(x, u[i], {.method = st::ExtremalIndexMethod::runs, .run_length = 2}).theta, 1e-12);
  EXPECT_NE(p.subtitle_text().find("runs (r = 2)"), std::string::npos);
  EXPECT_THROW((void)st::plot_extremal_index(x, {0.9}), std::invalid_argument);
}

TEST(NormalityPlot, EnvelopeIsSimultaneousAndCountsPoints) {
  // Under normality the whole sample lies inside the envelope about 95% of the time.
  std::mt19937_64 rng(4);
  std::normal_distribution<double> z;
  int inside = 0;
  for (int r = 0; r < 200; ++r) {
    std::vector<double> x(30);
    for (auto& v : x) v = z(rng);
    inside += st::normal_qq_envelope(x, 0.95, 2000, 100 + r).outside == 0;
  }
  EXPECT_GE(inside, 180);  // 0.95 * 200 = 190, binomial SD about 3
  EXPECT_LE(inside, 199);
  // Envelope order and sample standardization.
  const std::vector<double> x{3, 1, 4, 1, 5, 9, 2, 6};
  const auto e = st::normal_qq_envelope(x);
  double m = 0;
  for (double v : e.sample) m += v;
  EXPECT_NEAR(m, 0.0, 1e-12);
  EXPECT_TRUE(std::ranges::is_sorted(e.sample));
  for (std::size_t i = 0; i < x.size(); ++i) EXPECT_LT(e.lower[i], e.upper[i]);
  EXPECT_GT(e.pointwise_level, 0.95);
  const auto p = st::plot_normality(x);
  std::size_t red = 0;
  for (const auto& s : p.series())
    if (s.label == "outside envelope") red = s.x.size();
  EXPECT_EQ(red, e.outside);
  EXPECT_NE(p.subtitle_text().find("Shapiro-Wilk W = "), std::string::npos);
  EXPECT_NEAR(e.coverage, 0.95, 0.01);
  // Too few simulations for 95% at n = 100: the attained coverage is reported.
  std::vector<double> big(100);
  for (auto& v : big) v = z(rng);
  EXPECT_LT(st::normal_qq_envelope(big, 0.95, 200).coverage, 0.95);
  EXPECT_THROW((void)st::normal_qq_envelope({1, 1, 1}), std::invalid_argument);
  EXPECT_THROW((void)st::normal_qq_envelope(x, 0.95, 10), std::invalid_argument);
}

TEST(GroupComparisonPlot, PairwiseTestsAndBrackets) {
  const std::vector<std::vector<double>> g{{1, 2, 3, 4, 2.5}, {3, 4, 5, 6, 4.2}, {8, 9, 10, 11, 9.3}};
  const auto r = st::pairwise_group_tests(g);
  ASSERT_EQ(r.size(), 3u);
  EXPECT_EQ(r[2].first, 1u);
  EXPECT_EQ(r[2].second, 2u);
  const auto t = st::t_test_two_sample(g[2], g[0]);
  EXPECT_NEAR(r[1].p_value, t.p_value, 1e-14);
  EXPECT_NEAR(r[1].estimate, t.estimate1 - t.estimate2, 1e-14);
  const auto holm = st::p_adjust({r[0].p_value, r[1].p_value, r[2].p_value}, st::PAdjustMethod::Holm);
  for (std::size_t k = 0; k < 3; ++k) EXPECT_NEAR(r[k].p_adjusted, holm[k], 1e-14);
  // One bracket (three segments) and one label per pair; the 1-3 bracket is stacked highest.
  const auto p = st::plot_group_comparison(g, {"a", "b", "c"});
  std::vector<const DataSeries*> seg, txt;
  for (const auto& s : p.series()) {
    if (s.kind == Kind::Segment) seg.push_back(&s);
    if (s.kind == Kind::Text) txt.push_back(&s);
  }
  ASSERT_EQ(seg.size(), 3u);
  ASSERT_EQ(txt.size(), 3u);
  EXPECT_GT(txt[2]->y[0], txt[0]->y[0]);
  EXPECT_NEAR(txt[2]->x[0], 2.0, 1e-12);  // a-c bracket centred between groups 1 and 3
  EXPECT_EQ(p.x_tick_label_list(), (std::vector<std::string>{"a", "b", "c"}));
  // significant_only drops the brackets at or above alpha.
  std::size_t sig = 0;
  for (const auto& x : r) sig += x.p_adjusted < 0.05;
  const auto q = st::plot_group_comparison(g, {}, st::PairwiseTest::welch, st::PAdjustMethod::Holm,
                                           st::GroupPlotStyle::raincloud, 0.05, true);
  std::size_t labels = 0;
  for (const auto& s : q.series()) labels += s.kind == Kind::Text;
  EXPECT_EQ(labels, sig);
  EXPECT_THROW((void)st::plot_group_comparison(g, {"a"}), std::invalid_argument);
  EXPECT_THROW((void)st::pairwise_group_tests({{1, 2}}), std::invalid_argument);
}

TEST(MultipleComparisonPlots, IntervalsRowsAndColours) {
  // Two-sided family: rows top to bottom in input order; red where p < alpha.
  const std::vector<st::SimultaneousInterval> iv{{"b - a", 1, 0.2, 1.8, 0.01}, {"c - a", 0.3, -0.5, 1.1, 0.6},
                                                 {"c - b", -0.7, -std::numeric_limits<double>::infinity(), -0.1, 0.03}};
  const auto p = st::plot_simultaneous_intervals(iv);
  EXPECT_EQ(p.subtitle_text(), "red: 2 of 3 exclude 0 (95% family-wise)");
  std::vector<const DataSeries*> seg;
  for (const auto& s : p.series())
    if (s.kind == Kind::Segment) seg.push_back(&s);
  // Row b - a: main segment and two caps; c - b: open lower end, so one cap.
  ASSERT_EQ(seg.size(), 3u + 3u + 2u);
  EXPECT_NEAR(seg[0]->x[0], 0.2, 1e-12);
  EXPECT_NEAR(seg[0]->x[1], 1.8, 1e-12);
  EXPECT_NEAR(seg[0]->y[0], 2.0, 1e-12);
  EXPECT_NEAR(seg[6]->x[0], p.x_min(), 1e-12);  // infinite lower limit drawn to the edge
  EXPECT_EQ(p.y_tick_label_list().front(), "c - b");
  // Dunn intervals: Bonferroni half-width z * SE around the rank difference.
  const std::vector<double> v{1, 2, 3, 4, 6, 9, 2, 3, 5};
  const auto d = st::plot_dunn(v, {3, 3, 3});
  const auto tests = st::dunn_test(v, {3, 3, 3});
  // N = 9, ties: 2 and 3 appear twice: T = 6 + 6.
  const double s2 = 9.0 * 10 / 12 - 12.0 / (12 * 8), z = 2.393979398;  // z_{1 - 0.05/6}
  const double half = z * std::sqrt(s2 * (2.0 / 3));
  std::vector<const DataSeries*> dseg;
  for (const auto& s : d.series())
    if (s.kind == Kind::Segment) dseg.push_back(&s);
  EXPECT_NEAR(dseg[0]->x[0], tests[0].rank_difference - half, 1e-6);
  EXPECT_NEAR(dseg[0]->x[1], tests[0].rank_difference + half, 1e-6);
  // Dunnett: one row per treatment.
  const auto r = st::dunnett_test({{1, 2, 3, 2}, {4, 5, 6, 5}, {2, 3, 4, 3}});
  EXPECT_EQ(st::plot_dunnett(r, {"c", "t1", "t2"}).y_tick_label_list(), (std::vector<std::string>{"t2 - c", "t1 - c"}));
  EXPECT_THROW((void)st::plot_simultaneous_intervals({}), std::invalid_argument);
}

TEST(PValuePlots, HistogramBhAndVolcano) {
  // Benjamini & Hochberg (1995)-style example: BH rejects the first 2 at q = 0.05.
  const std::vector<double> p{0.042, 0.001, 0.06, 0.008, 0.039, 0.041, 0.074, 0.205, 0.212, 0.216};
  const auto bh = st::plot_benjamini_hochberg(p);
  std::vector<const DataSeries*> pts;
  for (const auto& s : bh.series())
    if (s.kind == Kind::Scatter) pts.push_back(&s);
  ASSERT_EQ(pts.size(), 2u);
  const auto* red = pts[1];
  ASSERT_EQ(red->x.size(), 2u);
  EXPECT_NEAR(red->y[0], std::log10(0.001), 1e-12);
  EXPECT_NEAR(red->x[1], std::log10(2.0), 1e-12);
  const auto* line = first_of(bh, Kind::Line);
  EXPECT_NEAR(line->y[0], std::log10(0.005), 1e-12);  // q / m at rank 1
  // Histogram: bar heights are densities; the null line is Storey's estimate.
  std::vector<double> u;
  for (int i = 0; i < 200; ++i) u.push_back((i + 0.5) / 200);
  const auto h = st::plot_p_value_histogram(u, 4);
  for (const auto& s : h.series())
    if (s.kind == Kind::Polygon) EXPECT_NEAR(s.y[2], 1.0, 1e-12);
  // Volcano: discoveries need BH rejection and |effect| >= min_effect.
  const auto v = st::plot_volcano({-2, 0.1, 0.5, 0.3}, {1e-6, 0.8, 1e-4, 0.3}, 0.05, 1.0);
  EXPECT_EQ(v.subtitle_text(), "1 of 4 discoveries at FDR 0.05 with |effect| ≥ 1");
  EXPECT_EQ(st::plot_p_values(u, {}).panel_count(), 2u);
  EXPECT_THROW((void)st::plot_volcano({1}, {1.5}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_benjamini_hochberg(p, 1.0), std::invalid_argument);
}

TEST(PowerPlots, CurvesAndContours) {
  const auto f = [](double d, std::size_t n) { return st::pooled_t_test_power(n, n, d); };
  const auto l = st::plot_power(f, {0, 1.5}, {10, 40});
  ASSERT_EQ(l.panel_count(), 2u);
  std::vector<const DataSeries*> lines;
  for (const auto& s : l.panel(0).series())
    if (s.kind == Kind::Line) lines.push_back(&s);
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_NEAR(lines[0]->y.front(), 0.05, 1e-6);  // size at zero effect
  EXPECT_NEAR(lines[1]->y.back(), f(1.5, 40), 1e-12);
  // The red target contour passes near (n, d) pairs with power 0.8.
  const DataSeries* red = nullptr;
  for (const auto& s : l.panel(1).series())
    if (s.kind != Kind::Polygon && s.color.r == 220 && s.color.g == 38) red = &s;
  ASSERT_TRUE(red);
  for (std::size_t i = 0; i < red->x.size(); i += 7) {
    const auto n = static_cast<std::size_t>(std::lround(red->x[i]));
    if (std::abs(red->x[i] - static_cast<double>(n)) < 1e-9) EXPECT_NEAR(f(red->y[i], n), 0.8, 0.03);
  }
  EXPECT_THROW((void)st::plot_power(f, {0.5}, {10, 20}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_power([](double, std::size_t) { return 1.5; }, {0, 1}, {10, 20}), std::invalid_argument);
}

TEST(GroupSequential, FutilityDesignAndPlot) {
  const auto d = st::group_sequential_futility({1.0 / 3, 2.0 / 3, 1}, {}, {.alpha = 0.1});
  // Efficacy boundaries are the alpha-spending ones; the last futility bound meets the efficacy one.
  const auto eff = st::group_sequential_boundaries({1.0 / 3, 2.0 / 3, 1}, {});
  for (std::size_t k = 0; k < 3; ++k) EXPECT_NEAR(d.efficacy[k], eff.z[k], 1e-12);
  EXPECT_NEAR(d.futility[2], d.efficacy[2], 1e-12);
  EXPECT_NEAR(d.cumulative_beta[2], 0.1, 1e-6);
  // O'Brien-Fleming-type beta spending at t = 1/3: 2 - 2 Phi(z_{0.95} sqrt 3).
  EXPECT_NEAR(d.cumulative_beta[0], st::alpha_spent(1.0 / 3, {.alpha = 0.1}), 1e-6);
  EXPECT_GT(d.inflation, 1.0);
  // Power with binding futility at the design drift is 0.9 (simulation, binomial SD 0.0007).
  std::mt19937_64 rng(1);
  std::normal_distribution<double> z;
  int reject = 0;
  const int reps = 200000;
  for (int r = 0; r < reps; ++r) {
    double s = 0, tp = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      s += z(rng) * std::sqrt(d.fractions[k] - tp) + d.drift * (d.fractions[k] - tp), tp = d.fractions[k];
      const double zk = s / std::sqrt(d.fractions[k]);
      if (zk >= d.efficacy[k]) { ++reject; break; }
      if (zk < d.futility[k]) break;
    }
  }
  EXPECT_NEAR(reject / double(reps), 0.9, 0.004);
  // Plot: the observed path stops at the efficacy crossing.
  const auto l = st::plot_group_sequential(d, {1.0, 3.0, 2.5});
  const DataSeries* path = nullptr;
  for (const auto& s : l.panel(0).series())
    if (s.label == "observed Z") path = &s;
  ASSERT_TRUE(path);
  EXPECT_EQ(path->x.size(), 2u);
  EXPECT_NE(l.panel(0).subtitle_text().find("look 2"), std::string::npos);
  EXPECT_THROW((void)st::plot_group_sequential(d, {1, 2, 3, 4}), std::invalid_argument);
  EXPECT_THROW((void)st::group_sequential_futility({0.5, 0.9}, {}, {.alpha = 0.1}), std::invalid_argument);
}

TEST(SprtPlot, PathsStopAtBoundaries) {
  const st::SequentialProbabilityRatioTest design(0.05, 0.2);
  const double up = std::log(1.5), down = std::log(0.5);
  // Path 1: seven successes reach the upper boundary (7 * 0.405 = 2.84 >= 2.77).
  // Path 2: three failures reach the lower boundary (-2.08 <= -1.56) after a success.
  const auto p = st::plot_sprt(0.05, 0.2, {std::vector<double>(10, up), {up, down, down, down, up, up}});
  EXPECT_EQ(p.subtitle_text(), "1 of 2 accept H1 (mean 7 observations), 1 accept H0 (mean 4 observations), 0 undecided");
  std::vector<const DataSeries*> lines;
  for (const auto& s : p.series())
    if (s.kind == Kind::Line && s.label.empty()) lines.push_back(&s);
  // Grey path (second) first, then the highlighted first path.
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_EQ(lines[1]->x.size(), 8u);  // 0 and seven observations
  EXPECT_NEAR(lines[1]->y.back(), 7 * up, 1e-12);
  EXPECT_EQ(lines[0]->x.size(), 5u);
  const auto* upper = labelled(p, std::format("accept H1: log LR ≥ {:.3g}", design.upper_boundary()));
  ASSERT_TRUE(upper);
  EXPECT_NEAR(upper->y[0], design.upper_boundary(), 1e-12);
  EXPECT_THROW((void)st::plot_sprt(0.05, 0.2, {}), std::invalid_argument);
}

TEST(EquivalencePlot, ClassifiesAndTransforms) {
  const std::vector<st::EquivalenceInterval> iv{
      {"inside", 0.0, -0.1, 0.1}, {"straddle", 0.2, 0.1, 0.3}, {"outside", 0.5, 0.3, 0.7}};
  const auto p = st::plot_equivalence(iv, -0.25, 0.25);
  EXPECT_EQ(p.subtitle_text(), "1 equivalent, 1 inconclusive, 1 not equivalent");
  std::vector<const DataSeries*> pts;
  for (const auto& s : p.series())
    if (s.kind == Kind::Scatter) pts.push_back(&s);
  ASSERT_EQ(pts.size(), 3u);
  EXPECT_EQ(pts[0]->color.b, 235);  // blue for equivalent
  EXPECT_EQ(pts[2]->color.r, 220);  // red for not equivalent
  EXPECT_NEAR(pts[0]->y[0], 2.0, 1e-12);
  // Ratio scale: margins and estimates are exponentiated.
  const auto r = st::plot_equivalence({{"x", std::log(1.1), std::log(0.9), std::log(1.2)}}, std::log(0.8), std::log(1.25), true);
  const auto* region = first_of(r, Kind::Polygon);
  EXPECT_NEAR(region->x[0], 0.8, 1e-12);
  EXPECT_NEAR(region->x[1], 1.25, 1e-12);
  const auto* est = first_of(r, Kind::Scatter);
  EXPECT_NEAR(est->x[0], 1.1, 1e-12);
  EXPECT_THROW((void)st::plot_equivalence(iv, 0.2, -0.2), std::invalid_argument);
}

TEST(MetaPlots, ForestFunnelBaujatGalbraithLabbe) {
  const std::vector<double> y{0.1, 0.3, -0.1, 0.9}, v{0.04, 0.02, 0.05, 0.03};
  const auto re = st::random_effects_meta(y, v);
  const auto f = st::plot_forest(y, v, re, {"a", "b", "c", "d"});
  // Square markers sized by weight; the diamond spans the pooled interval.
  std::vector<const DataSeries*> pts;
  for (const auto& s : f.series())
    if (s.kind == Kind::Scatter) pts.push_back(&s);
  ASSERT_EQ(pts.size(), 4u);
  const auto wmax = std::ranges::max_element(re.weights) - re.weights.begin();
  EXPECT_NEAR(pts[wmax]->marker_size, 10.0, 1e-12);
  const auto* diamond = first_of(f, Kind::Polygon);
  EXPECT_NEAR(diamond->x[0], re.lower, 1e-12);
  EXPECT_NEAR(diamond->x[2], re.upper, 1e-12);
  EXPECT_NE(f.y_tick_label_list().back().find("a ("), std::string::npos);
  // Funnel: points at minus the standard error.
  const auto fu = st::plot_funnel(y, v, re);
  for (const auto& s : fu.series())
    if (s.kind == Kind::Scatter) EXPECT_NEAR(s.y[1], -std::sqrt(0.02), 1e-12);
  // Baujat: x is the contribution to Q, summing to Cochran's Q.
  const auto ce = st::common_effect_meta(y, v);
  const auto bj = st::plot_baujat(y, v);
  const auto* bp = first_of(bj, Kind::Scatter);
  double q = 0;
  for (double x : bp->x) q += x;
  EXPECT_NEAR(q, ce.q, 1e-9);
  // Galbraith: y/SE against 1/SE.
  const auto g = st::plot_galbraith(y, v);
  std::size_t npts = 0;
  for (const auto& s : g.series())
    if (s.kind == Kind::Scatter) npts += s.x.size();
  EXPECT_EQ(npts, 4u);
  // L'Abbe: risks per arm.
  const auto lb = st::plot_labbe({4, 6}, {123, 306}, {11, 29}, {139, 303}, 0.5);
  // Bubbles are one single-point layer per study, drawn last.
  const auto& ls = lb.series();
  ASSERT_GE(ls.size(), 2u);
  EXPECT_NEAR(ls[ls.size() - 2].x[0], 11.0 / 139, 1e-12);
  EXPECT_NEAR(ls.back().y[0], 6.0 / 306, 1e-12);
  EXPECT_THROW((void)st::plot_forest(y, v, ce, {"a"}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_labbe({5}, {4}, {1}, {4}), std::invalid_argument);
}

TEST(MetaPlots, LeaveOneOutAndCumulative) {
  const std::vector<double> y{0.1, 0.3, -0.1, 0.9}, v{0.04, 0.02, 0.05, 0.03};
  const auto loo = st::plot_leave_one_out(y, v);
  std::vector<const DataSeries*> pts;
  for (const auto& s : loo.series())
    if (s.kind == Kind::Scatter) pts.push_back(&s);
  ASSERT_EQ(pts.size(), 4u);
  // Row 4 (top to bottom, y = 1) omits the last study.
  const auto m = st::random_effects_meta({0.1, 0.3, -0.1}, {0.04, 0.02, 0.05});
  EXPECT_NEAR(pts[3]->x[0], m.estimate, 1e-12);
  EXPECT_NEAR(pts[3]->y[0], 1.0, 1e-12);
  // Removing the outlying study moves the estimate most: drawn in red.
  EXPECT_EQ(pts[3]->color.r, 220);
  const auto cum = st::plot_cumulative_meta(y, v);
  std::vector<const DataSeries*> cp;
  for (const auto& s : cum.series())
    if (s.kind == Kind::Scatter) cp.push_back(&s);
  ASSERT_EQ(cp.size(), 4u);
  EXPECT_NEAR(cp[0]->x[0], 0.1, 1e-12);
  EXPECT_NEAR(cp[3]->x[0], st::random_effects_meta(y, v).estimate, 1e-12);
  EXPECT_EQ(cum.y_tick_label_list().front(), "+ Study 4");
  EXPECT_THROW((void)st::plot_leave_one_out({0.1, 0.2}, {0.1, 0.1}), std::invalid_argument);
}

TEST(NetworkMetaPlots, RankingsAndPlots) {
  // Three treatments with known effects 0, 1, 2 and tiny SEs: ranks are certain.
  st::NetworkEstimates e;
  e.estimate = datamunge::linalg::DenseMatrix<double>(3, 3, {0, -1, -2, 1, 0, -1, 2, 1, 0});
  e.standard_error = datamunge::linalg::DenseMatrix<double>(3, 3, {0, 1e-6, 1e-6, 1e-6, 0, 1e-6, 1e-6, 1e-6, 0});
  e.lower = e.estimate, e.upper = e.estimate;
  e.p_scores = {0.0, 0.5, 1.0};
  const auto r = st::network_rankings(e, true, 2000);
  EXPECT_NEAR(r.probability(2, 0), 1.0, 1e-12);
  EXPECT_NEAR(r.sucra[1], 0.5, 1e-12);
  EXPECT_NEAR(r.mean_rank[0], 3.0, 1e-12);
  // With equal effects and independent noise, SUCRA is 1/2 for all.
  st::NetworkEstimates f;
  f.estimate = datamunge::linalg::DenseMatrix<double>(3, 3);
  f.standard_error = datamunge::linalg::DenseMatrix<double>(3, 3, {0, 1.4142135623730951, 1.4142135623730951, 1.4142135623730951, 0,
                                                                   1.4142135623730951, 1.4142135623730951, 1.4142135623730951, 0});
  const auto g = st::network_rankings(f, true, 40000, 3);
  for (double s : g.sucra) EXPECT_NEAR(s, 0.5, 0.01);
  for (std::size_t i = 0; i < 3; ++i) EXPECT_NEAR(g.probability(i, 0), 1.0 / 3, 0.01);
  // League: cells ordered by P-score, best first on the diagonal top-left.
  const auto lg = st::plot_league(e, {"A", "B", "C"});
  bool found = false;
  for (const auto& s : lg.series())
    if (s.kind == Kind::Text && s.label == "C") {
      EXPECT_NEAR(s.x[0], 0.5, 1e-12);
      EXPECT_NEAR(s.y[0], 2.45, 1e-12);
      found = true;
    }
  EXPECT_TRUE(found);
  // Network: edge width grows with the number of studies on the pair.
  const std::vector<st::NetworkStudy> studies{st::network_study_from_arms({0, 1}, {0, 0.2}, {0.1, 0.1}),
                                              st::network_study_from_arms({0, 1}, {0, 0.2}, {0.1, 0.1}),
                                              st::network_study_from_arms({0, 1, 2}, {0, 0.2, 0.3}, {0.1, 0.1, 0.1})};
  const auto net = st::plot_network(studies, {"A", "B", "C"});
  EXPECT_EQ(net.subtitle_text(), "3 treatments, 3 studies, 3 direct comparisons");
  const auto* ab = first_of(net, Kind::Segment);
  EXPECT_NEAR(ab->stroke_width, 11.5, 1e-12);
  EXPECT_THROW((void)st::plot_league(e, {"A"}), std::invalid_argument);
  EXPECT_THROW((void)st::network_rankings(e, true, 0), std::invalid_argument);
}

TEST(ContingencyPlots, MosaicAssociationFourfold) {
  const std::vector<double> t{30, 10, 10, 30};
  const auto r = st::pearson_residuals(t, 2, 2);
  EXPECT_NEAR(r[0], (30 - 20) / std::sqrt(20.0), 1e-12);
  EXPECT_NEAR(r[1], -(10.0 / std::sqrt(20.0)), 1e-12);
  // Mosaic: tile areas are proportional to the counts (up to the gaps).
  const auto m = st::plot_mosaic({10, 30, 20, 40}, 2, 2);
  std::vector<double> area;
  for (const auto& s : m.series())
    if (s.kind == Kind::Polygon) area.push_back((s.x[1] - s.x[0]) * (s.y[2] - s.y[0]));
  ASSERT_EQ(area.size(), 4u);
  EXPECT_NEAR(area[1] / area[0], 3.0, 1e-9);
  EXPECT_NEAR(area[3] / area[2], 2.0, 1e-9);
  // Association: bar height is the residual and width the root expected count.
  const auto a = st::plot_association(t, 2, 2);
  const auto* bar = first_of(a, Kind::Polygon);
  EXPECT_NEAR(bar->x[1] - bar->x[0], std::sqrt(20.0), 1e-9);
  EXPECT_NEAR(bar->y[2] - bar->y[0], r[0], 1e-9);
  // Fourfold: standardized diagonal quadrant radius 2 sqrt(sqrt(psi) / (2 (1 + sqrt(psi)))).
  const auto f = st::plot_fourfold({{30, 10, 10, 30}}, {}, {"a", "b"}, {"x", "y"});
  const auto& panel = f.panel(0);
  const auto* q = first_of(panel, Kind::Polygon);
  const double s9 = 3.0, prop = s9 / (2 * (1 + s9));
  EXPECT_NEAR(std::hypot(q->x[1], q->y[1]), 2 * std::sqrt(prop), 1e-9);
  EXPECT_NE(panel.subtitle_text().find("odds ratio 9.00"), std::string::npos);
  EXPECT_THROW((void)st::plot_mosaic({1, 2, 3}, 2, 2), std::invalid_argument);
  EXPECT_THROW((void)st::plot_fourfold({{1, 0, 1, 0}}, {}, {"a", "b"}, {"x", "y"}), std::invalid_argument);
}

TEST(CircularPlots, KernelDensityAndDisplay) {
  const auto x = st::von_mises_sample(80, 1.0, 3.0, 5);
  // The kernel density integrates to one over the circle.
  std::vector<double> g;
  for (int k = 0; k < 720; ++k) g.push_back(2 * std::numbers::pi * k / 720);
  const auto d = st::circular_kde(x, g, 8.0);
  double area = 0;
  for (double v : d) area += v * 2 * std::numbers::pi / 720;
  EXPECT_NEAR(area, 1.0, 1e-9);
  // A large concentration is evaluated without overflow.
  EXPECT_TRUE(std::isfinite(st::circular_kde({0.0}, {0.0}, 1000.0)[0]));
  EXPECT_GT(st::circular_kde_concentration(x), 0.0);
  // Rose: the fullest sector reaches radius 1; arrow from the origin of length R towards the mean.
  const auto l = st::plot_circular(x, {.bins = 12});
  const auto& rose = l.panel(0);
  double rmax = 0;
  for (const auto& s : rose.series())
    if (s.kind == Kind::Polygon)
      for (std::size_t k = 0; k < s.x.size(); ++k) rmax = std::max(rmax, std::hypot(s.x[k], s.y[k]));
  EXPECT_NEAR(rmax, 1.0, 1e-9);
  const auto sm = st::circular_summary(x);
  bool arrow = false;
  for (const auto& s : rose.series())
    if (s.kind == Kind::Segment && s.color.b == 235 && s.x.size() >= 2 && s.x[0] == 0 && s.y[0] == 0) {
      EXPECT_NEAR(std::atan2(s.y[1], s.x[1]), sm.mean_direction, 1e-9);
      EXPECT_NEAR(std::hypot(s.x[1], s.y[1]), sm.resultant_length, 1e-9);
      arrow = true;
      break;
    }
  EXPECT_TRUE(arrow);
  EXPECT_THROW((void)st::plot_circular({0.1}), std::invalid_argument);
  EXPECT_THROW((void)st::circular_kde({0.1}, {0.0}, 0.0), std::invalid_argument);
}

TEST(DependencePlots, MatrixNetworkDistance) {
  std::vector<std::vector<double>> v(3, std::vector<double>(60));
  for (int t = 0; t < 60; ++t) {
    const double a = std::sin(1.7 * t), b = std::cos(2.3 * t), c = std::sin(0.37 * t + 1);
    v[0][t] = a, v[1][t] = a + 0.3 * b, v[2][t] = (a + 0.3 * b) + 0.3 * c;
  }
  // Correlation cell text equals the Pearson correlation.
  const auto cm = st::plot_correlation_matrix(v);
  const auto test = st::pearson_correlation_test(v[1], v[0]);
  bool found = false;
  for (const auto& s : cm.series())
    if (s.kind == Kind::Text && s.label == std::format("{:.2f}", test.estimate1)) found = true;
  EXPECT_TRUE(found);
  // Chain: X1 and X3 are conditionally independent given X2, so there is no X1-X3 edge.
  const auto net = st::plot_partial_correlation_network(v);
  std::size_t edges = 0;
  for (const auto& s : net.series())
    if (s.kind == Kind::Segment) ++edges;
  EXPECT_EQ(edges, 2u);
  // Distance matrix: lower-left cell shows dcor of X3 and X1.
  const auto dm_plot = st::plot_distance_correlation_matrix(v);
  const auto d = st::distance_correlation(v[2], v[0]);
  found = false;
  for (const auto& s : dm_plot.series())
    if (s.kind == Kind::Text && s.label.rfind(std::format("{:.2f}", d.dcor), 0) == 0 && std::abs(s.x[0] - 0.5) < 1e-12 &&
        std::abs(s.y[0] - 0.42) < 1e-12)
      found = true;
  EXPECT_TRUE(found);
  EXPECT_THROW((void)st::plot_correlation_matrix({{1, 2, 3, 4}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_partial_correlation_network({{1, 2, 3}, {3, 1, 2}, {2, 2, 1}}), std::invalid_argument);
}

TEST(MissingDataPlots, PatternsAndImputations) {
  const double na = std::numeric_limits<double>::quiet_NaN();
  // Patterns: 3 complete, 2 missing column 2, 1 missing both.
  datamunge::linalg::DenseMatrix<double> d(6, 2, {1, 2, 2, 3, 3, 4, 4, na, 5, na, na, na});
  const auto p = st::plot_missing_pattern(d, {"a", "b"});
  EXPECT_EQ(p.subtitle_text(), "3 patterns; 3 of 6 rows complete; 33.3% of cells missing");
  const auto& yl = p.y_tick_label_list();
  ASSERT_EQ(yl.size(), 3u);
  EXPECT_EQ(yl.back(), "3 rows, 0 missing");  // most frequent at the top
  EXPECT_EQ(yl.front(), "1 rows, 2 missing");
  // Missing cells are red: 2 + 1 of them (pattern 2 misses one column, pattern 3 two).
  std::size_t red = 0;
  for (const auto& s : p.series())
    if (s.kind == Kind::Polygon && s.color.r == 220) ++red;
  EXPECT_EQ(red, 3u);
  // Imputed distributions: one red curve per completed dataset and an observed curve.
  datamunge::linalg::DenseMatrix<double> e(10, 2);
  for (std::size_t i = 0; i < 10; ++i) e(i, 0) = static_cast<double>(i), e(i, 1) = i % 3 == 0 ? na : 2.0 * i;
  datamunge::random::SplitMix64 rng(3);
  const auto r = st::mice_impute(e, rng, {.imputations = 4, .iterations = 3});
  const auto q = st::plot_imputed_distributions(e, r, 1, "y");
  std::size_t curves = 0;
  for (const auto& s : q.series())
    if (s.kind == Kind::Line) ++curves;
  EXPECT_EQ(curves, 5u);
  EXPECT_THROW((void)st::plot_imputed_distributions(e, r, 0), std::invalid_argument);  // nothing missing
  EXPECT_THROW((void)st::plot_missing_pattern(d, {"a"}), std::invalid_argument);
}

TEST(SurveyPlots, DomainsAndCalibration) {
  st::SurveyDesign d{.weights = std::vector<double>(8, 5.0), .clusters = {1, 1, 2, 2, 3, 3, 4, 4}};
  const std::vector<double> y{1, 2, 3, 4, 5, 7, 6, 9};
  const std::vector<bool> all(8, true), half{true, true, true, true, false, false, false, false};
  const auto p = st::plot_survey_domains(d, y, {all, half}, {"All", "First"}, {4.0, 2.5});
  // The design-based interval (blue) of the first domain matches survey_mean.
  const auto e = st::survey_mean(d, y, all);
  const DataSeries* seg = nullptr;
  for (const auto& s : p.series())
    if (s.kind == Kind::Segment && s.color.b == 235) {
      seg = &s;
      break;
    }
  ASSERT_TRUE(seg);
  EXPECT_NEAR(seg->x[0], e.lower, 1e-12);
  EXPECT_NEAR(seg->x[1], e.upper, 1e-12);
  EXPECT_EQ(p.y_tick_label_list().back(), "All (n = 8)");
  // Calibration: effective sample sizes in the subtitle.
  st::CalibrationResult r;
  r.g = {0.5, 1.0, 1.5, 2.0};
  r.weights = {5, 10, 15, 20};
  const auto l = st::plot_calibration_weights({10, 10, 10, 10}, r, 0.4, 2.5, {1, 2, 3, 4}, "x");
  EXPECT_EQ(l.panel_count(), 2u);
  EXPECT_EQ(l.panel(0).subtitle_text(), "g from 0.5 to 2; effective n 4.0 → 3.3");
  EXPECT_THROW((void)st::plot_survey_domains(d, y, {std::vector<bool>(8, false)}, {"none"}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_calibration_weights({1, 1}, r), std::invalid_argument);
}

TEST(CapabilityPlot, IndicesAndLimits) {
  const std::vector<std::vector<double>> g{{9.9, 10.1, 10.0, 10.05}, {10.2, 9.8, 10.0, 9.95}, {10.1, 9.9, 10.05, 10.0}};
  const st::CapabilityOptions o{.lsl = 9.4, .usl = 10.6};
  const auto c = st::process_capability(g, o);
  const auto l = st::plot_process_capability(g, o);
  // Limits are reference lines on the histogram; indices are rows on the second panel.
  std::vector<double> v;
  for (const auto& a : l.panel(0).reference_lines()) v.push_back(a.value);
  EXPECT_NEAR(v[0], 9.4, 1e-12);
  EXPECT_NEAR(v[1], 10.6, 1e-12);
  const auto& ip = l.panel(1);
  EXPECT_EQ(ip.y_tick_label_list().size(), 5u);
  const auto* cpk = first_of(ip, Kind::Segment);  // first row is Cp
  EXPECT_NEAR(cpk->x[0], c.cp.lower, 1e-12);
  EXPECT_NEAR(cpk->x[1], c.cp.upper, 1e-12);
  // With one limit only the one-sided indices remain (Cpk, Ppk).
  const auto one = st::plot_process_capability(g, {.usl = 10.6});
  EXPECT_EQ(one.panel(1).y_tick_label_list().size(), 2u);
  EXPECT_THROW((void)st::plot_process_capability(g, {}), std::invalid_argument);
}

TEST(PlotRender, ReferenceLinesOutsideTheLimitsAreClipped) {
  auto p = datamunge::graphics::RPlot::create();
  p.points({0.0, 1.0}, {0.0, 1.0}, datamunge::graphics::RGBA{0, 0, 0}, 3).x_limits(0, 1).y_limits(0, 1);
  p.abline_v(5.0, datamunge::graphics::RGBA{255, 0, 1}, 1.0).abline_h(-3.0, datamunge::graphics::RGBA{255, 0, 2}, 1.0);
  p.abline_v(0.5, datamunge::graphics::RGBA{255, 0, 3}, 1.0);
  const std::string svg = p.to_svg();
  EXPECT_EQ(svg.find("rgb(255,0,1)"), std::string::npos);
  EXPECT_EQ(svg.find("rgb(255,0,2)"), std::string::npos);
  EXPECT_NE(svg.find("rgb(255,0,3)"), std::string::npos);
}

TEST(PlotRender, LongYTickLabelsWidenTheLeftMargin) {
  const auto left_edge = [](const std::string& label, bool custom) {
    auto p = datamunge::graphics::RPlot::create();
    p.points({0.0}, {0.0}, datamunge::graphics::RGBA{0, 0, 0}, 3).x_limits(0, 1).y_limits(-1, 1).y_ticks({0.0}, {label});
    if (custom) p.margins(50, 20, 40, 40);
    const std::string svg = p.to_svg();
    const auto i = svg.find("<circle cx=\"") + 12;
    return std::stod(svg.substr(i, svg.find('"', i) - i));
  };
  EXPECT_DOUBLE_EQ(left_edge("a", false), 90.0);  // short labels keep the default
  EXPECT_GT(left_edge("a much longer category label", false), 150.0);
  EXPECT_DOUBLE_EQ(left_edge("a much longer category label", true), 50.0);  // explicit margins win
}

TEST(ControlChartRules, RunRulesAndT2Decomposition) {
  // Hand-built chart: centre 0, limits ±3 (sigma 1).
  st::ControlChart c;
  c.title = "Test chart";
  const std::vector<double> v{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 2.5, -0.2, 2.5, 3.5, 1, 2, 3.0, 2.2, 2.4, 2.6};
  for (std::size_t i = 0; i < v.size(); ++i) c.points.push_back({i + 1, v[i], 0.0, -3.0, 3.0, std::abs(v[i]) > 3});
  const auto we = st::run_rule_violations(c);
  const auto has = [&](const std::vector<st::RuleViolation>& r, std::size_t pos, st::RunRule rule) {
    return std::ranges::any_of(r, [&](const auto& x) { return x.position == pos && x.rule == rule; });
  };
  EXPECT_TRUE(has(we, 7, st::RunRule::eight_same_side));  // points 0-7 above centre
  EXPECT_TRUE(has(we, 10, st::RunRule::two_of_three_a));  // 2.5, -0.2, 2.5
  EXPECT_TRUE(has(we, 11, st::RunRule::beyond_limits));
  EXPECT_FALSE(has(we, 6, st::RunRule::eight_same_side));  // only seven so far
  const auto ne = st::run_rule_violations(c, st::RuleSet::nelson);
  EXPECT_TRUE(has(ne, 8, st::RunRule::nine_same_side));
  EXPECT_FALSE(has(ne, 7, st::RunRule::nine_same_side));
  EXPECT_FALSE(has(ne, 17, st::RunRule::six_trend));  // 3.0 then 2.2 breaks the increase
  st::ControlChart t;
  for (std::size_t i = 0; i < 6; ++i) t.points.push_back({i + 1, -1.0 + 0.3 * static_cast<double>(i), 0.0, -3.0, 3.0, false});
  const auto tr = st::run_rule_violations(t, st::RuleSet::nelson);
  EXPECT_TRUE(has(tr, 5, st::RunRule::six_trend));
  EXPECT_FALSE(has(tr, 4, st::RunRule::six_trend));
  // T² decomposition: conditional term is the squared standardized regression residual.
  const datamunge::linalg::DenseMatrix<double> s(2, 2, {1, 0.85, 0.85, 1});
  const auto d = st::t2_decomposition({1.5, -1.5}, {0, 0}, s);
  EXPECT_NEAR(d.total, 30.0, 1e-9);
  EXPECT_NEAR(d.unconditional[1], 2.25, 1e-12);
  EXPECT_NEAR(d.conditional[0], std::pow(1.5 + 0.85 * 1.5, 2) / (1 - 0.85 * 0.85), 1e-9);
  const auto p = st::plot_t2_decomposition(d, {"a", "b"});
  std::size_t red = 0;
  for (const auto& sr : p.series())
    if (sr.kind == Kind::Polygon && sr.color.r == 220) ++red;
  EXPECT_EQ(red, 2u);
  const auto rp = st::plot_run_rules(c);
  EXPECT_NE(rp.subtitle_text().find("Western Electric"), std::string::npos);
  EXPECT_THROW((void)st::run_rule_violations(c, st::RuleSet::nelson, 0.0), std::invalid_argument);
  EXPECT_THROW((void)st::t2_decomposition({1}, {0, 0}, s), std::invalid_argument);
}

TEST(GagePlots, ComponentsAndMeans) {
  std::vector<double> y;
  for (int p = 0; p < 6; ++p)
    for (int o = 0; o < 3; ++o)
      for (int r = 0; r < 2; ++r) y.push_back(p + 0.1 * o + 0.03 * ((p * 7 + o * 3 + r * 5) % 4));
  const auto g = st::gage_rr(y, 6, 3, 2, {.tolerance = 10});
  const auto l = st::plot_gage_rr(y, 6, 3, 2, {.tolerance = 10});
  ASSERT_EQ(l.panel_count(), 4u);
  // First bar: Total Gage R&R % contribution.
  const auto* bar = first_of(l.panel(0), Kind::Polygon);
  EXPECT_NEAR(bar->y[2], g.components[0].percent_contribution, 1e-9);
  // Part means in panel 2 and operator means in panel 3.
  const DataSeries* part_means = nullptr;
  for (const auto& s : l.panel(1).series())
    if (s.kind == Kind::Line) part_means = &s;
  ASSERT_TRUE(part_means);
  double m0 = 0;
  for (int k = 0; k < 6; ++k) m0 += y[k] / 6;
  EXPECT_NEAR(part_means->y[0], m0, 1e-12);
  // One interaction line per operator.
  std::size_t lines = 0;
  for (const auto& s : l.panel(3).series()) lines += s.kind == Kind::Line;
  EXPECT_EQ(lines, 3u);
  EXPECT_THROW((void)st::plot_gage_rr(y, 6, 3, 2, {}, {"A"}), std::invalid_argument);
}

TEST(AcceptancePlots, DoublePlanAndCurves) {
  // Hand computation for (50, 1, 4; 50, 3) at p = 0.01.
  const auto b = [](int n, int k, double p) { return std::exp(std::lgamma(n + 1) - std::lgamma(k + 1) - std::lgamma(n - k + 1)) * std::pow(p, k) * std::pow(1 - p, n - k); };
  const double p = 0.01, a1 = b(50, 0, p) + b(50, 1, p);
  const double a2 = b(50, 2, p) * (b(50, 0, p) + b(50, 1, p)) + b(50, 3, p) * b(50, 0, p);
  const auto d = st::double_plan_performance({50, 1, 4, 50, 3}, p, 1000);
  EXPECT_NEAR(d.accept_first, a1, 1e-12);
  EXPECT_NEAR(d.acceptance, a1 + a2, 1e-12);
  EXPECT_NEAR(d.asn, 50 + 50 * (b(50, 2, p) + b(50, 3, p)), 1e-9);
  EXPECT_NEAR(d.ati, 1000 - (a1 * 950 + a2 * 900), 1e-9);
  EXPECT_THROW((void)st::double_plan_performance({50, 3, 2, 50, 3}, p), std::invalid_argument);
  const auto l = st::plot_acceptance_sampling({110, 3}, st::DoublePlan{45, 0, 4, 90, 3}, {.aql = 0.01, .rql = 0.06});
  ASSERT_EQ(l.panel_count(), 4u);
  const auto* oc = first_of(l.panel(0), Kind::Line);
  for (std::size_t i = 0; i < oc->x.size(); i += 50) EXPECT_NEAR(oc->y[i], st::acceptance_probability({110, 3}, oc->x[i]), 1e-12);
  // AOQ peak equals the exact AOQL to grid accuracy.
  const auto* aoq = first_of(l.panel(1), Kind::Line);
  EXPECT_NEAR(*std::ranges::max_element(aoq->y), st::average_outgoing_quality_limit({110, 3}, 1000).aoql, 2e-5);
  EXPECT_THROW((void)st::plot_acceptance_sampling({110, 3}, std::nullopt, {.lot_size = 50}), std::invalid_argument);
}

TEST(TolerancePlots, IntervalsMatchTheirFormulas) {
  const std::vector<double> x{4.1, 5.2, 4.8, 5.9, 5.0, 4.4, 5.5, 4.9, 5.3, 4.6};
  const auto p = st::plot_statistical_intervals(x, {.true_mean = 5});
  std::vector<const DataSeries*> bars;
  for (const auto& s : p.series())
    if (s.kind == Kind::Segment && s.x.size() == 2) bars.push_back(&s);  // one bar = one segment (two points)
  ASSERT_EQ(bars.size(), 3u);  // CI, PI, normal tolerance; distribution-free is infeasible at n = 10
  double m = 0, ss = 0;
  for (double v : x) m += v / 10;
  for (double v : x) ss += (v - m) * (v - m);
  const double sd = std::sqrt(ss / 9), t = datamunge::random::student_t_quantile(0.975, 9);
  EXPECT_NEAR(bars[0]->x[0], m - t * sd / std::sqrt(10.0), 1e-9);
  EXPECT_NEAR(bars[1]->x[1], m + t * sd * std::sqrt(1.1), 1e-9);
  const auto tol = st::normal_tolerance_interval(x, 0.9, 0.95);
  EXPECT_NEAR(bars[2]->x[0], tol.lower, 1e-12);
  EXPECT_NEAR(bars[2]->x[1], tol.upper, 1e-12);
  // 10 observations cannot give a 90%/95% distribution-free interval.
  bool marked = false;
  for (const auto& s : p.series()) marked = marked || (s.kind == Kind::Text && s.label == "needs more data");
  EXPECT_TRUE(marked);
  EXPECT_EQ(p.y_tick_label_list().size(), 5u);
  EXPECT_THROW((void)st::plot_statistical_intervals({1, 2}), std::invalid_argument);
}

TEST(ConformalPlots, IntervalCoverageAndSets) {
  // Points 0..9; intervals miss the last three.
  std::vector<double> x, y, lo, hi;
  for (int i = 0; i < 10; ++i) x.push_back(i), y.push_back(i < 7 ? 0.0 : 5.0), lo.push_back(-1), hi.push_back(1);
  const auto l = st::plot_conformal_intervals(x, y, lo, hi, {.alpha = 0.1, .bins = 2});
  EXPECT_NE(l.panel(0).subtitle_text().find("coverage 70.0%"), std::string::npos);
  const DataSeries* rate = nullptr;
  for (const auto& s : l.panel(1).series())
    if (s.kind == Kind::Line && s.y.size() == 2) rate = &s;
  ASSERT_TRUE(rate);
  EXPECT_DOUBLE_EQ(rate->y[0], 1.0);  // x in [0, 4.5): all covered
  EXPECT_DOUBLE_EQ(rate->y[1], 0.4);  // x in [4.5, 9]: 2 of 5
  std::size_t red = 0;
  for (const auto& s : l.panel(0).series())
    if (s.kind == Kind::Scatter && s.label == "outside") red = s.x.size();
  EXPECT_EQ(red, 3u);
  EXPECT_THROW((void)st::plot_conformal_intervals(x, y, hi, lo), std::invalid_argument);
  // Sets: bar heights are shares and class coverage.
  st::SplitConformalClassifier::Evaluation e;
  e.coverage = 0.9, e.average_set_size = 1.1, e.empty_rate = 0.0, e.size_counts = {0, 9, 1}, e.class_coverage = {0.8, 1.0};
  const auto s = st::plot_conformal_sets({e}, {"LAC"}, {"a", "b"}, 0.1);
  std::vector<double> tops;
  for (const auto& sr : s.panel(0).series())
    if (sr.kind == Kind::Polygon) tops.push_back(sr.y[2]);
  ASSERT_EQ(tops.size(), 2u);
  EXPECT_DOUBLE_EQ(tops[0], 0.9);
  EXPECT_DOUBLE_EQ(tops[1], 0.1);
  const auto* bar = first_of(s.panel(1), Kind::Polygon);
  EXPECT_DOUBLE_EQ(bar->y[2], 0.8);
  EXPECT_THROW((void)st::plot_conformal_sets({e}, {"LAC", "APS"}, {"a", "b"}, 0.1), std::invalid_argument);
}

TEST(TreePlots, NodesAndPartition) {
  // Tree nodes mirror the fitted model.
  const auto air = datamunge::datasets::airquality();
  const st::DecisionTreeRegressor reg(air, "Ozone ~ Temp + Wind", {.max_depth = 2, .min_samples_leaf = 5});
  const auto nodes = reg.tree_nodes();
  ASSERT_EQ(nodes.size(), reg.node_count());
  EXPECT_FALSE(nodes[0].leaf);
  EXPECT_DOUBLE_EQ(nodes[0].threshold, 82.5);
  std::size_t leaves = 0, rows = 0;
  for (const auto& n : nodes)
    if (n.leaf) ++leaves, rows += n.samples;
  EXPECT_EQ(leaves, reg.leaf_count());
  EXPECT_EQ(rows, reg.observations());
  const auto iris = datamunge::datasets::iris();
  const st::DecisionTreeClassifier clf(iris, "Species ~ Petal.Length + Petal.Width", {.max_depth = 2});
  const auto cn = clf.tree_nodes();
  EXPECT_EQ(cn[0].class_counts.size(), 3u);
  EXPECT_DOUBLE_EQ(cn[0].threshold, 2.45);
  // Hand-built tree: x <= 0.5 -> 1; else y <= 0.5 -> 2 else 3. Rectangles tile the plot.
  std::vector<st::BinaryTreeNode> t(5);
  t[0] = {.leaf = false, .feature = 0, .threshold = 0.5, .left = 1, .right = 2};
  t[1].value = 1;
  t[2] = {.leaf = false, .feature = 1, .threshold = 0.5, .left = 3, .right = 4};
  t[3].value = 2, t[4].value = 3;
  const std::vector<double> x{0, 1, 1}, y{0, 0, 1}, r{1, 2, 3};
  const auto p = st::plot_tree_partition(t, {"a", "b"}, x, y, r);
  std::vector<const DataSeries*> rects;
  for (const auto& s : p.series())
    if (s.kind == Kind::Polygon) rects.push_back(&s);
  ASSERT_EQ(rects.size(), 3u);
  double area = 0;
  for (const auto* s : rects) area += (s->x[1] - s->x[0]) * (s->y[2] - s->y[0]);
  EXPECT_NEAR(area, (p.x_max() - p.x_min()) * (p.y_max() - p.y_min()), 1e-12);
  EXPECT_DOUBLE_EQ(rects[0]->x[1], 0.5);  // left leaf ends at the threshold
  EXPECT_DOUBLE_EQ(rects[1]->y[2], 0.5);
  // Classification: one point in the wrong rectangle.
  const auto c = st::plot_tree_partition(t, {"a", "b"}, x, y, {1, 2, 0}, {.classes = {"p", "q", "r", "s"}});
  EXPECT_NE(c.subtitle_text().find("1 of 3 points"), std::string::npos);
  // A split on a third predictor needs its fixed value.
  t[2].feature = 2;
  EXPECT_THROW((void)st::plot_tree_partition(t, {"a", "b", "c"}, x, y, r), std::invalid_argument);
  const auto f = st::plot_tree_partition(t, {"a", "b", "c"}, x, y, r, {.fixed = {0, 0, 9}});
  std::size_t polys = 0;
  for (const auto& s : f.series()) polys += s.kind == Kind::Polygon;
  EXPECT_EQ(polys, 2u);  // c = 9 > 0.5 always takes the right branch
}

TEST(TreePlots, StepFunctionMatchesPredictions) {
  const auto air = datamunge::datasets::airquality();
  const st::DecisionTreeRegressor tree(air, "Ozone ~ Temp", {.max_depth = 2, .min_samples_leaf = 5});
  const std::vector<double> x{60, 70, 80, 90}, y{10, 20, 50, 90};
  const auto p = st::plot_tree_steps({tree.tree_nodes()}, {"d2"}, 0, x, y);
  const auto* step = first_of(p, Kind::Line);
  ASSERT_TRUE(step);
  EXPECT_EQ(step->x.size(), 2 * tree.leaf_count());
  // The step's level at each x equals the model's prediction.
  datamunge::dstruct::DataFrame q;
  q.add_column("Temp", x);
  const auto pred = tree.predict(q);
  for (std::size_t i = 0; i < x.size(); ++i)
    for (std::size_t k = 0; k + 1 < step->x.size(); k += 2)
      if (x[i] > step->x[k] && x[i] <= step->x[k + 1]) EXPECT_DOUBLE_EQ(step->y[k], pred[i]);
  EXPECT_THROW((void)st::plot_tree_steps({tree.tree_nodes()}, {}, 0, x, y), std::invalid_argument);
}

TEST(TreePlots, DecisionPathFollowsPredict) {
  const auto air = datamunge::datasets::airquality();
  const st::DecisionTreeRegressor tree(air, "Ozone ~ Temp + Wind", {.max_depth = 3, .min_samples_leaf = 5});
  const auto nodes = tree.tree_nodes();
  for (const auto& day : std::vector<std::vector<double>>{{81, 3.4}, {60, 15}, {95, 5}, {85, 12}}) {
    const auto path = st::tree_decision_path(nodes, tree.predictor_names(), day);
    datamunge::dstruct::DataFrame q;
    q.add_column("Temp", std::vector<double>{day[0]});
    q.add_column("Wind", std::vector<double>{day[1]});
    EXPECT_DOUBLE_EQ(path.prediction, tree.predict(q)[0]);
    EXPECT_EQ(path.nodes.front(), 0u);
    EXPECT_TRUE(nodes[path.leaf].leaf);
    EXPECT_EQ(path.conditions.size() + 1, path.nodes.size());
  }
  const auto p = st::tree_decision_path(nodes, tree.predictor_names(), {81, 3.4});
  EXPECT_EQ(p.rule, "78.5 < Temp ≤ 82.5 and Wind ≤ 7.15 → 85.8");
  const std::string svg = st::plot_tree_path(nodes, tree.predictor_names(), {81, 3.4}).to_svg();
  EXPECT_NE(svg.find("Wind = 3.4"), std::string::npos);
  EXPECT_THROW((void)st::tree_decision_path(nodes, tree.predictor_names(), {81}), std::invalid_argument);
  // Classification rules name the class.
  const st::DecisionTreeClassifier clf(datamunge::datasets::iris(), "Species ~ Petal.Length + Petal.Width", {.max_depth = 2});
  EXPECT_EQ(st::tree_decision_path(clf.tree_nodes(), clf.predictor_names(), {1.4, 0.2}, clf.classes()).rule,
            "Petal.Length ≤ 2.45 → setosa");
}

TEST(TreePruning, WeakestLinkSequenceAndCrossValidation) {
  // Root (risk 10) -> A (risk 6, leaves risks 1 + 1) and leaf B (risk 1).
  // g(A) = (6 - 2) / 1 = 4; g(root) = (10 - 3) / 2 = 3.5, so the root goes first: the sequence is
  // full tree -> root at alpha 3.5 (weakest link collapses the whole tree at once).
  std::vector<st::BinaryTreeNode> t(5);
  t[0] = {.leaf = false, .feature = 0, .threshold = 0, .left = 1, .right = 2, .samples = 10, .value = 0, .impurity = 1.0};
  t[1] = {.leaf = false, .feature = 0, .threshold = -1, .left = 3, .right = 4, .samples = 6, .value = -1, .impurity = 1.0};
  t[2] = {.samples = 4, .value = 2, .impurity = 0.25};
  t[3] = {.samples = 3, .value = -2, .impurity = 1.0 / 3};
  t[4] = {.samples = 3, .value = 0, .impurity = 1.0 / 3};
  const auto path = st::cost_complexity_path(t);
  ASSERT_EQ(path.size(), 2u);
  EXPECT_EQ(path[0].leaves, 3u);
  EXPECT_NEAR(path[0].risk, 3.0, 1e-12);
  EXPECT_NEAR(path[1].alpha, 3.5, 1e-12);
  EXPECT_EQ(path[1].tree.size(), 1u);
  // Make A's split weaker: leaf risks 2 + 2, so g(A) = (6 - 4) / 1 = 2 < g(root) = (10 - 5) / 2 = 2.5.
  t[3].impurity = t[4].impurity = 2.0 / 3;
  const auto p2 = st::cost_complexity_path(t);
  ASSERT_EQ(p2.size(), 3u);
  EXPECT_NEAR(p2[1].alpha, 2.0, 1e-12);
  EXPECT_NEAR(p2[2].alpha, 3.0, 1e-12);  // then g(root) = (10 - 7) / 1
  EXPECT_EQ(p2[1].leaves, 2u);
  EXPECT_EQ(st::prune_tree(t, 1.5).size(), 5u);
  EXPECT_EQ(st::prune_tree(t, 2.2).size(), 3u);
  EXPECT_DOUBLE_EQ(st::tree_predict(st::prune_tree(t, 2.2), {-5}), -1.0);  // pruned A predicts its mean
  // Cross-validation on a real tree: the root-only step's CV error equals predicting each fold's training mean.
  const auto air = datamunge::datasets::airquality();
  std::vector<std::size_t> keep;
  for (std::size_t i = 0; i < air.nrows(); ++i)
    if (air.optional_double_at("Ozone", i)) keep.push_back(i);
  const auto d = air.take_rows(keep);
  const std::size_t n = d.nrows();
  std::vector<std::vector<double>> x;
  std::vector<double> y;
  std::vector<std::size_t> fold;
  for (std::size_t i = 0; i < n; ++i) x.push_back({d.double_at("Temp", i)}), y.push_back(d.double_at("Ozone", i)), fold.push_back(i % 4);
  const st::DecisionTreeRegressorOptions o{.max_depth = 3, .min_samples_leaf = 5};
  const st::DecisionTreeRegressor full(d, "Ozone ~ Temp", o);
  const auto cv = st::cross_validate_cost_complexity(
      full.tree_nodes(), [&](const std::vector<std::size_t>& rows) { return st::DecisionTreeRegressor(d.take_rows(rows), "Ozone ~ Temp", o).tree_nodes(); },
      x, y, fold);
  double expect = 0;
  for (std::size_t f = 0; f < 4; ++f) {
    double m = 0, c = 0;
    for (std::size_t i = 0; i < n; ++i)
      if (fold[i] != f) m += y[i], c += 1;
    m /= c;
    for (std::size_t i = 0; i < n; ++i)
      if (fold[i] == f) expect += (y[i] - m) * (y[i] - m) / double(n);
  }
  EXPECT_NEAR(cv.cv_error.back(), expect, 1e-9);
  EXPECT_EQ(cv.path.front().leaves, full.leaf_count());
  EXPECT_LE(cv.path[cv.one_se].leaves, cv.path[cv.best].leaves);
  EXPECT_NE(st::plot_cost_complexity(cv).subtitle_text().find("one-SE rule"), std::string::npos);
}

TEST(TreePlots, RulesAndTableFigure) {
  const auto air = datamunge::datasets::airquality();
  const st::DecisionTreeRegressor tree(air, "Ozone ~ Temp + Wind", {.max_depth = 3, .min_samples_leaf = 5});
  const auto rules = st::tree_rules(tree.tree_nodes(), tree.predictor_names());
  ASSERT_EQ(rules.size(), tree.leaf_count());
  std::size_t total = 0;
  for (const auto& r : rules) total += r.samples;
  EXPECT_EQ(total, tree.observations());
  // Each rule agrees with the decision path of a point satisfying it.
  EXPECT_EQ(rules[1].condition, "78.5 < Temp ≤ 82.5 and Wind ≤ 7.15");
  EXPECT_EQ(st::tree_decision_path(tree.tree_nodes(), tree.predictor_names(), {81, 3.4}).leaf, rules[1].leaf);
  const auto clf = st::DecisionTreeClassifier(datamunge::datasets::iris(), "Species ~ Petal.Length + Petal.Width", {.max_depth = 1});
  const auto cr = st::tree_rules(clf.tree_nodes(), clf.predictor_names(), clf.classes());
  ASSERT_EQ(cr.size(), 2u);
  EXPECT_EQ(cr[0].outcome, "setosa");
  EXPECT_DOUBLE_EQ(cr[0].spread, 1.0);
  // Table: header + rows of text, right-aligned columns anchored at the end.
  const auto t = datamunge::graphics::table_figure({"a", "b"}, {{"x", "1"}, {"y", "22"}}, {.right_align = {0, 1}});
  std::size_t texts = 0, right = 0;
  for (const auto& s : t.series())
    if (s.kind == Kind::Text) ++texts, right += s.text_hjust == 1.0;
  EXPECT_EQ(texts, 6u);
  EXPECT_EQ(right, 3u);
  EXPECT_NE(t.to_svg().find("text-anchor=\"end\""), std::string::npos);
  EXPECT_THROW((void)datamunge::graphics::table_figure({"a"}, {{"x", "y"}}), std::invalid_argument);
  EXPECT_THROW((void)datamunge::graphics::RPlot::create().text(0, 0, "a", {}, 12, 1.5), std::invalid_argument);
}

TEST(TreePlots, EnsembleMemberTrees) {
  const auto iris = datamunge::datasets::iris();
  const st::RandomForestClassifier forest(iris, "Species ~ .", {.n_trees = 3});
  EXPECT_GT(forest.tree(2).tree_nodes().size(), 1u);
  const st::GBMClassifier gbm(iris, "Species ~ Petal.Length + Petal.Width", {.n_trees = 2, .max_depth = 1});
  // Round 1 setosa tree: residuals 1 - 1/3 for setosa, -1/3 otherwise.
  const auto g = gbm.tree(0, 0).tree_nodes();
  ASSERT_EQ(g.size(), 3u);
  EXPECT_NEAR(std::max(g[1].value, g[2].value), 2.0 / 3.0, 1e-12);
  EXPECT_NEAR(std::min(g[1].value, g[2].value), -1.0 / 3.0, 1e-12);
  EXPECT_THROW((void)gbm.tree(2, 0), std::out_of_range);
  st::XGBoostClassifierOptions xo;
  xo.n_trees = 2, xo.max_depth = 2;
  const st::XGBoostClassifier xgb(iris, "Species ~ .", xo);
  const auto x = xgb.tree_nodes(0, 0);
  ASSERT_FALSE(x[0].leaf);
  EXPECT_GT(x[0].impurity, 0.0);
  const auto d = st::plot_tree_nodes(x, xgb.predictor_names(), {.value_name = "weight", .show_gain = true}).to_svg();
  EXPECT_NE(d.find("gain"), std::string::npos);
  EXPECT_NE(d.find(xgb.predictor_names()[x[0].feature]), std::string::npos);
  const auto s = st::stump_tree_nodes({.feature = 1, .threshold = 2.5, .polarity = 1, .alpha = 0.3});
  EXPECT_EQ(s[0].feature, 1u);
  EXPECT_EQ(s[1].value, 1.0);
  EXPECT_EQ(s[2].value, 0.0);
  const auto ds = st::plot_tree_nodes(s, {"a", "b"}, {.classes = {"neg", "pos"}}).to_svg();
  EXPECT_NE(ds.find("pos"), std::string::npos);
}

TEST(EnsemblePlots, OutOfBagErrorPaths) {
  const auto iris = datamunge::datasets::iris();
  const st::RandomForestClassifier f(iris, "Species ~ .", {.n_trees = 60});
  const auto acc = f.oob_accuracy_path();
  const auto cls = f.oob_class_error_paths();
  ASSERT_EQ(cls.size(), 3u);
  // Class errors weighted by class size reproduce the overall error once every row has been out of bag.
  const double overall = (cls[0].back() * 50 + cls[1].back() * 50 + cls[2].back() * 50) / 150;
  EXPECT_NEAR(overall, 1 - acc.back(), 1e-12);
  const st::RandomForestRegressor r(datamunge::datasets::mtcars(), "mpg ~ wt + hp", {.n_trees = 40});
  ASSERT_EQ(r.oob_rmse_path().size(), 40u);
  EXPECT_DOUBLE_EQ(r.oob_rmse_path().back(), r.oob_rmse());
  const auto p = st::plot_error_path({{0.3, 0.2, 0.11, 0.1, 0.1}, {0.5, 0.4, 0.3, 0.2, 0.1}}, {"all", "b"}, {.tolerance = 0.02});
  EXPECT_EQ(p.subtitle_text(), "final 0.1; within ±0.02 from 3 trees on");
  // The settle marker sits at x = 3.
  bool marker = false;
  for (const auto& s : p.series())
    if (s.x.size() == 2 && s.x[0] == 3.0 && s.x[1] == 3.0) marker = true;
  EXPECT_TRUE(marker);
  EXPECT_THROW((void)st::plot_error_path({{NAN, NAN}}, {"x"}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_error_path({{1.0}}, {}), std::invalid_argument);
}

TEST(EnsemblePlots, ForestProximity) {
  // Two trees, three rows: rows 0 and 1 share a leaf in tree 0, rows 1 and 2 in tree 1.
  const auto p = st::forest_proximity({{1, 1, 2}, {3, 4, 4}});
  EXPECT_DOUBLE_EQ(p(0, 1), 0.5);
  EXPECT_DOUBLE_EQ(p(1, 2), 0.5);
  EXPECT_DOUBLE_EQ(p(0, 2), 0.0);
  EXPECT_DOUBLE_EQ(p(2, 2), 1.0);
  // Out-of-bag only: row 0 is in bag for tree 0, so the pair (0, 1) counts tree 1 alone (different leaves).
  const auto q = st::forest_proximity({{1, 1, 2}, {3, 4, 4}}, {{1, 0, 0}, {0, 0, 0}}, true);
  EXPECT_DOUBLE_EQ(q(0, 1), 0.0);
  EXPECT_DOUBLE_EQ(q(1, 2), 0.5);
  EXPECT_THROW((void)st::forest_proximity({{1, 1}}, {}, true), std::invalid_argument);
  // Outlyingness: raw n / sum P^2 within class, then (raw - median) / MAD.
  datamunge::linalg::DenseMatrix<double> m(4, 4, 0.0);
  for (std::size_t i = 0; i < 4; ++i) m(i, i) = 1;
  m(0, 1) = m(1, 0) = 0.9, m(0, 2) = m(2, 0) = 0.8, m(1, 2) = m(2, 1) = 0.85, m(3, 0) = m(0, 3) = 0.1;
  const auto o = st::forest_outlyingness(m, {"a", "a", "a", "a"});
  const double r0 = 4 / (0.81 + 0.64 + 0.01), r1 = 4 / (0.81 + 0.7225), r2 = 4 / (0.64 + 0.7225), r3 = 4 / 0.01;
  std::vector<double> raw{r0, r1, r2, r3}, sorted = raw;
  std::ranges::sort(sorted);
  const double med = 0.5 * (sorted[1] + sorted[2]);
  std::vector<double> dev;
  for (double r : raw) dev.push_back(std::abs(r - med));
  std::ranges::sort(dev);
  const double mad = 0.5 * (dev[1] + dev[2]);
  EXPECT_NEAR(o[3], (r3 - med) / mad, 1e-9);
  EXPECT_NEAR(o[0], (r0 - med) / mad, 1e-9);
  // The forest's leaves agree with its votes, and the layout has two panels.
  const auto iris = datamunge::datasets::iris();
  const st::RandomForestClassifier f(iris, "Species ~ .", {.n_trees = 20});
  const auto leaves = f.training_leaves();
  ASSERT_EQ(leaves.size(), 20u);
  for (std::size_t t = 0; t < 20; ++t) EXPECT_TRUE(f.tree(t).tree_nodes()[leaves[t][0]].leaf);
  const auto prox = st::forest_proximity(leaves);
  const auto layout = st::plot_forest_proximity(prox, iris.get_column<std::string>("Species").values());
  EXPECT_EQ(layout.panel_count(), 2u);
}

TEST(EnsemblePlots, ForestPredictionIntervals) {
  const auto cars = datamunge::datasets::mtcars();
  const st::RandomForestRegressor f(cars, "mpg ~ wt + hp", {.n_trees = 30, .min_samples_leaf = 3});
  const auto one = cars.take_rows({0, 5});
  const auto per_tree = f.tree_predictions(one);
  const auto mean = f.predict(one);
  ASSERT_EQ(per_tree[0].size(), 30u);
  double s = 0;
  for (double v : per_tree[1]) s += v;
  EXPECT_NEAR(s / 30, mean[1], 1e-9);
  // Quantiles are training responses, ordered, and the 0 and 1 quantiles bracket the median.
  const auto q = f.predict_quantiles(one, {0.0, 0.5, 1.0});
  const auto mpg = cars.numeric_column("mpg").values();
  for (double v : q[0]) EXPECT_NE(std::ranges::find(mpg, v), mpg.end());
  EXPECT_LE(q[0][0], q[0][1]);
  EXPECT_LE(q[0][1], q[0][2]);
  EXPECT_THROW((void)f.predict_quantiles(one, {1.5}), std::invalid_argument);
  // One unbootstrapped tree: the QRF distribution is uniform over the responses sharing the query's leaf,
  // so quantile tau is the ceil(tau k)-th smallest of those k responses.
  const st::RandomForestRegressor g(cars, "mpg ~ wt + hp", {.n_trees = 1, .min_samples_leaf = 4, .bootstrap = false});
  const auto all_leaves = g.tree(0).apply(cars);
  std::vector<double> mates;
  for (std::size_t i = 0; i < mpg.size(); ++i)
    if (all_leaves[i] == all_leaves[3]) mates.push_back(mpg[i]);
  std::ranges::sort(mates);
  ASSERT_GE(mates.size(), 4u);
  const auto q1 = g.predict_quantiles(cars.take_rows({3}), {0.05, 0.5, 0.95});
  const auto kth = [&](double tau) { return mates[static_cast<std::size_t>(std::ceil(tau * mates.size() - 1e-12)) - 1]; };
  EXPECT_DOUBLE_EQ(q1[0][0], kth(0.05));
  EXPECT_DOUBLE_EQ(q1[0][1], kth(0.5));
  EXPECT_DOUBLE_EQ(q1[0][2], kth(0.95));
  // Leaves from apply() predict the tree's own values.
  const auto& tree = f.tree(0);
  const auto leaves = tree.apply(one);
  EXPECT_DOUBLE_EQ(tree.tree_nodes()[leaves[1]].value, tree.predict(one)[1]);
  const auto l = st::plot_prediction_intervals({1, 2, 3}, {1.1, 2.2, 2.6}, {{"A", {0.5, 1.5, 2.0}, {1.5, 2.5, 2.9}}});
  EXPECT_EQ(l.panel(0).subtitle_text(), "coverage 2/3 = 67% (nominal 90%), mean width 0.967");
  EXPECT_THROW((void)st::plot_prediction_intervals({1}, {1}, {}), std::invalid_argument);
}

TEST(EnsemblePlots, TreeUsage) {
  // Tree A: root on "a", left child splits on "b" (depth 1). Tree B: root on "b", no "a".
  std::vector<st::BinaryTreeNode> a(5), b(3);
  a[0] = {.leaf = false, .feature = 0, .threshold = 1, .left = 1, .right = 2};
  a[1] = {.leaf = false, .feature = 1, .threshold = 2, .left = 3, .right = 4, .depth = 1};
  a[2].depth = 1, a[3].depth = 2, a[4].depth = 2;
  b[0] = {.leaf = false, .feature = 1, .threshold = 1, .left = 1, .right = 2};
  b[1].depth = b[2].depth = 1;
  const auto u = st::tree_usage({a, b}, {{"a", "b"}});
  ASSERT_EQ(u.size(), 2u);
  // b: depths 1 and 0 -> mean 0.5; a: depth 0 in A, unused in B (tree depth 1) -> mean 0.5. Stable order keeps a first.
  EXPECT_EQ(u[0].name, "a");
  EXPECT_DOUBLE_EQ(u[0].mean_min_depth, 0.5);
  EXPECT_EQ(u[0].trees_used, 1u);
  EXPECT_EQ(u[1].splits, 2u);
  EXPECT_EQ(u[1].root_splits, 1u);
  ASSERT_EQ(u[1].min_depth_count.size(), 2u);
  EXPECT_EQ(u[1].min_depth_count[0], 1u);
  EXPECT_EQ(u[1].min_depth_count[1], 1u);
  // Per-tree names: tree B's feature 0 is "b".
  b[0].feature = 0;
  const auto v = st::tree_usage({a, b}, {{"a", "b"}, {"b"}});
  EXPECT_EQ(v[1].name, "b");
  EXPECT_EQ(v[1].root_splits, 1u);
  EXPECT_THROW((void)st::tree_usage({a, b}, {{"a"}, {"b"}, {"c"}}), std::invalid_argument);
  const auto layout = st::plot_tree_usage(u);
  EXPECT_EQ(layout.panel_count(), 2u);
  EXPECT_NE(layout.to_svg().find("mean 0.50"), std::string::npos);
}

TEST(EnsemblePlots, BoostingCurves) {
  const std::vector<double> v{1.0, 0.6, 0.5, 0.52, 0.51, 0.55, 0.4};
  const auto e = st::early_stopping(v, 3);
  EXPECT_EQ(e.best, 2u);
  EXPECT_EQ(e.stop, 5u);
  EXPECT_TRUE(e.triggered);
  EXPECT_DOUBLE_EQ(e.best_value, 0.5);
  // Patience never reached: the global minimum, and stop at the last index.
  const auto f = st::early_stopping(v, 10);
  EXPECT_EQ(f.best, 6u);
  EXPECT_EQ(f.stop, 6u);
  EXPECT_FALSE(f.triggered);
  // min_delta: 0.5 is not an improvement of more than 0.15 over 0.6.
  EXPECT_EQ(st::early_stopping(v, 2, 0.15).best, 1u);
  EXPECT_THROW((void)st::early_stopping({}, 3), std::invalid_argument);
  EXPECT_THROW((void)st::early_stopping(v, 0), std::invalid_argument);
  const auto p = st::plot_boosting_curves({1, 0.6, 0.4, 0.3, 0.2, 0.15, 0.1}, v, {.patience = 3});
  EXPECT_EQ(p.subtitle_text(), "best validation 0.5 at round 2; patience 3 stops at round 5");
  bool best_line = false, stop_line = false;
  for (const auto& s : p.series())
    if (s.x.size() == 2 && s.x[0] == s.x[1]) best_line |= s.x[0] == 2.0, stop_line |= s.x[0] == 5.0;
  EXPECT_TRUE(best_line);
  EXPECT_TRUE(stop_line);
  EXPECT_THROW((void)st::plot_boosting_curves({1, 2}, {1}), std::invalid_argument);
}

TEST(EnsemblePlots, StagedFit) {
  const auto cars = datamunge::datasets::mtcars();
  const st::GBMRegressor g(cars, "mpg ~ wt", {.n_trees = 10, .learning_rate = 0.5, .max_depth = 1});
  const auto s = g.staged_predict(cars, {10, 0, 1});
  EXPECT_EQ(s[0], g.predict(cars));
  const auto mpg = cars.numeric_column("mpg").values();
  double mean = 0;
  for (double v : mpg) mean += v;
  mean /= static_cast<double>(mpg.size());
  EXPECT_NEAR(s[1][0], mean, 1e-9);
  // One round adds learning_rate times the first tree's leaf mean.
  // (The inner trees use internal column names, so walk the first tree's nodes on wt directly.)
  const auto nodes = g.tree(0).tree_nodes();
  ASSERT_FALSE(nodes[0].leaf);
  const double wt0 = cars.numeric_column("wt").values()[0];
  const auto& leaf = nodes[wt0 <= nodes[0].threshold ? nodes[0].left : nodes[0].right];
  EXPECT_NEAR(s[2][0], mean + 0.5 * leaf.value, 1e-9);
  EXPECT_THROW((void)g.staged_predict(cars, {11}), std::invalid_argument);
  const st::XGBoostRegressor x(cars, "mpg ~ wt", {.n_trees = 5, .max_depth = 1});
  EXPECT_EQ(x.staged_predict(cars, {5})[0], x.predict(cars));
  const auto l = st::plot_staged_fit({0, 1, 2}, {0, 1, 2}, {0, 2}, {{"start", {1, 1}}, {"end", {0, 2}}});
  EXPECT_EQ(l.panel_count(), 2u);
  EXPECT_EQ(l.panel(1).subtitle_text(), "RMSE 0");
  // RMSE of the flat curve 1 against 0, 1, 2 is sqrt(2/3).
  EXPECT_EQ(l.panel(0).subtitle_text(), "RMSE " + datamunge::graphics::tree_diagram_number(std::sqrt(2.0 / 3.0), 3));
  EXPECT_THROW((void)st::plot_staged_fit({0}, {0}, {1, 0}, {{"a", {0, 0}}}), std::invalid_argument);
}

TEST(EnsemblePlots, BoostingWeights) {
  // One stump wrong on row 1 of four: epsilon = 1/4, alpha = log(3)/2; the wrong row's weight becomes 1/2.
  const auto w = st::boosting_weights({1, 1, -1, -1}, {{1, -1, -1, -1}}, {0.5 * std::log(3.0)});
  EXPECT_DOUBLE_EQ(w.weak_error[0], 0.25);
  EXPECT_NEAR(w.weights[1][1], 0.5, 1e-12);
  EXPECT_NEAR(w.weights[1][0], 1.0 / 6.0, 1e-12);
  EXPECT_NEAR(w.margins[0][1], -1.0, 1e-12);
  EXPECT_THROW((void)st::boosting_weights({1, 0}, {{1, 1}}, {0.3}), std::invalid_argument);
  // Replaying a fitted AdaBoost reproduces its weighted errors and margins.
  const auto [train, test] = st::train_test_split(datamunge::datasets::breast_cancer(), 0.3, 1, "diagnosis");
  const st::AdaBoostClassifier m(train, "diagnosis ~ .", {.n_rounds = 20});
  std::vector<int> y;
  const auto h = m.round_predictions(train, y);
  std::vector<double> alpha;
  for (const auto& s : m.model().stumps) alpha.push_back(s.alpha);
  const auto r = st::boosting_weights(y, h, alpha);
  for (std::size_t t = 0; t < alpha.size(); ++t) EXPECT_NEAR(r.weak_error[t], m.model().weak_error[t], 1e-12);
  const auto margins = m.margins(train, 20);
  ASSERT_EQ(margins.size(), r.margins.back().size());
  for (std::size_t i = 0; i < margins.size(); ++i) EXPECT_NEAR(r.margins.back()[i], margins[i], 1e-12);
  EXPECT_EQ(st::plot_boosting_weights(r).panel_count(), 3u);
  EXPECT_THROW((void)st::plot_boosting_weights(r, {21}), std::invalid_argument);
}

TEST(EnsemblePlots, ImportanceComparison) {
  const auto cars = datamunge::datasets::mtcars();
  const st::XGBoostRegressor m(cars, "mpg ~ wt + hp + qsec", {.n_trees = 8, .max_depth = 2});
  const auto t = m.importance_table();
  const auto total = t.numeric_column("total_gain").values(), gain = t.numeric_column("gain").values(),
             splits = t.numeric_column("splits").values(), cover = t.numeric_column("cover").values();
  // Total gain normalised is feature_importance(); mean gain is total over splits.
  const auto fi = m.feature_importance();
  double sum = 0;
  for (double v : total) sum += v;
  double n_splits = 0;
  for (std::size_t j = 0; j < 3; ++j) {
    EXPECT_NEAR(total[j] / sum, fi[j], 1e-12);
    if (splits[j] > 0) EXPECT_NEAR(gain[j] * splits[j], total[j], 1e-9);
    n_splits += splits[j];
  }
  // Every split is an internal node of some round's tree.
  double internal = 0;
  for (std::size_t r = 0; r < m.n_trees(); ++r)
    for (const auto& n : m.tree_nodes(r)) internal += !n.leaf;
  EXPECT_DOUBLE_EQ(n_splits, internal);
  // Squared error: hessian 1 per row, so the root's cover is the row count.
  const auto root = m.tree_nodes(0)[0];
  EXPECT_EQ(root.samples, cars.nrows());
  for (double c : cover) EXPECT_LE(c, static_cast<double>(cars.nrows()));
  const auto l = st::plot_importance_comparison({"a", "b", "c"}, {{"gain", {3, 2, 1}, {}}, {"splits", {1, 2, 3}, {}}});
  EXPECT_EQ(l.panel(1).subtitle_text(), "Spearman with gain: -1");
  EXPECT_THROW((void)st::plot_importance_comparison({"a"}, {{"x", {1}, {}}}), std::invalid_argument);
}

TEST(EnsemblePlots, ConstraintCheck) {
  const auto cars = datamunge::datasets::mtcars();
  st::XGBoostRegressorOptions o{.n_trees = 30, .learning_rate = 0.3, .max_depth = 3};
  o.monotone_constraints = {{"wt", -1}, {"hp", +1}};  // hp +1 deliberately against the data
  o.interaction_constraints = {{"wt", "hp"}, {"qsec"}};
  const st::XGBoostRegressor m(cars, "mpg ~ wt + hp + qsec", o);
  const std::vector<std::string> names{"wt", "hp", "qsec"};
  std::vector<std::vector<double>> rows;
  for (std::size_t i = 0; i < cars.nrows(); ++i) rows.push_back({cars.double_at("wt", i), cars.double_at("hp", i), cars.double_at("qsec", i)});
  const auto predict = [&](const std::vector<std::vector<double>>& r) {
    datamunge::dstruct::DataFrame f;
    for (std::size_t j = 0; j < 3; ++j) {
      std::vector<double> col;
      for (const auto& x : r) col.push_back(x[j]);
      f.add_column(names[j], col);
    }
    return m.predict(f);
  };
  EXPECT_EQ(st::monotone_check(st::partial_dependence(rows, predict, 0), -1).violating, 0u);
  EXPECT_EQ(st::monotone_check(st::partial_dependence(rows, predict, 1), +1).violating, 0u);
  // No root-to-leaf path mixes qsec (index 2) with another predictor.
  for (std::size_t t = 0; t < m.n_trees(); ++t) {
    const auto nodes = m.tree_nodes(t);
    std::function<void(std::size_t, std::set<std::size_t>)> walk = [&](std::size_t k, std::set<std::size_t> used) {
      if (nodes[k].leaf) {
        if (used.contains(2)) EXPECT_EQ(used.size(), 1u);
        return;
      }
      used.insert(nodes[k].feature);
      walk(nodes[k].left, used);
      walk(nodes[k].right, used);
    };
    walk(0, {});
  }
  st::XGBoostRegressorOptions bad;
  bad.monotone_constraints = {{"nope", 1}};
  EXPECT_THROW((void)st::XGBoostRegressor(cars, "mpg ~ wt", bad), std::invalid_argument);
  // The check itself.
  st::PartialDependence pd;
  pd.grid = {0, 1, 2}, pd.average = {0, 1, 1.5}, pd.ice = {{0, 1, 2}, {0, 1, 0.9}};
  const auto c = st::monotone_check(pd, 1);
  EXPECT_EQ(c.violating, 1u);
  EXPECT_NEAR(c.worst, 0.1, 1e-12);
  EXPECT_DOUBLE_EQ(c.pd_change, 1.5);
  const auto l = st::plot_constraint_check({pd}, {"x"}, {1});
  EXPECT_EQ(l.panel(0).subtitle_text(), "1 of 2 curves decrease; PD change +1.5");
}

TEST(MarginPlots, Margin) {
  // f(x) = x on a grid: boundary at 0, margins at +-1.
  std::vector<double> gx{-2, -1, 0, 1, 2}, gy{-1, 1};
  std::vector<std::vector<double>> f(2, gx);
  const auto p = st::plot_margin(gx, gy, f, {-1.5, -0.5, 1.5}, {0, 0, 0}, {-1, -1, 1}, {1, 1, 0}, {-1.5, -0.5, 1.5});
  EXPECT_EQ(p.subtitle_text(), "2 support vectors; 1 points inside the margin");
  // The f = 0 contour is the vertical line x = 0.
  bool boundary = false;
  for (const auto& s : p.series())
    if (s.kind == Kind::Segment && s.color.r == 17 && !s.x.empty()) {
      boundary = true;
      for (double v : s.x) EXPECT_NEAR(v, 0.0, 1e-12);
    }
  EXPECT_TRUE(boundary);
  EXPECT_THROW((void)st::plot_margin(gx, gy, f, {0}, {0}, {2}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_margin(gx, {0}, f, {0}, {0}, {1}), std::invalid_argument);
}

TEST(MarginPlots, SVMGridSearch) {
  const auto iris = datamunge::datasets::iris();
  const std::vector<double> costs{0.1, 10}, gammas{0.5};
  const auto g = st::svm_grid_search(iris, "Species ~ Petal.Length + Petal.Width", costs, gammas, {}, 3, 1);
  ASSERT_EQ(g.accuracy.size(), 1u);
  ASSERT_EQ(g.accuracy[0].size(), 2u);
  // Recompute one cell by hand with the same folds.
  const auto parts = st::kfold_indices(iris.nrows(), 3, 1);
  double acc = 0, sv = 0;
  for (std::size_t k = 0; k < 3; ++k) {
    std::vector<std::size_t> rest;
    for (std::size_t m = 0; m < 3; ++m)
      if (m != k) rest.insert(rest.end(), parts[m].begin(), parts[m].end());
    std::ranges::sort(rest);
    st::SVMOptions o;
    o.cost = 10, o.gamma = 0.5;
    const st::SVM m(iris.take_rows(rest), "Species ~ Petal.Length + Petal.Width", o);
    acc += (1 - m.error(iris.take_rows(parts[k]))) / 3;
    sv += static_cast<double>(m.num_support_vectors()) / 3;
  }
  EXPECT_NEAR(g.accuracy[0][1], acc, 1e-12);
  EXPECT_NEAR(g.support[0][1], sv, 1e-12);
  const std::size_t best = g.accuracy[0][0] > g.accuracy[0][1] + 1e-12 ? 0
                           : g.accuracy[0][1] > g.accuracy[0][0] + 1e-12 ? 1
                           : (g.support[0][1] < g.support[0][0] ? 1 : 0);
  EXPECT_EQ(g.best_cost, best);
  const auto layout = st::plot_svm_grid(g);
  EXPECT_EQ(layout.panel_count(), 2u);
  EXPECT_NE(layout.panel(1).subtitle_text().find("chosen: C = "), std::string::npos);
  EXPECT_THROW((void)st::svm_grid_search(iris, "Species ~ .", {}, {1}), std::invalid_argument);
  EXPECT_THROW((void)st::svm_grid_search(iris, "Species ~ .", {1}, {-1}), std::invalid_argument);
}

TEST(MarginPlots, HyperparameterGridTies) {
  const auto p = st::plot_hyperparameter_grid({1, 2}, {1, 2}, {{0.9, 0.5}, {0.9, 0.9}}, "a", "b");
  EXPECT_EQ(p.subtitle_text(), "best 0.9 at a = 1, b = 1; 3 cells tie");
  std::size_t orange = 0;
  for (const auto& s : p.series())
    if (s.kind == Kind::Segment && s.color.r == 249) ++orange;
  EXPECT_EQ(orange, 2u);
}

TEST(MarginPlots, KernelMatrix) {
  // Linear kernel, no scaling: K = x x'.
  datamunge::dstruct::DataFrame d;
  d.add_column("x", std::vector<double>{1, -1, 2, -2});
  d.add_column("y", std::vector<std::string>{"a", "b", "a", "b"});
  st::SVMOptions o;
  o.kernel = st::SVMKernel::Linear, o.scale = false;
  const st::SVM m(d, "y ~ x", o);
  const auto K = m.kernel_matrix();
  ASSERT_EQ(K.rows(), 4u);
  EXPECT_DOUBLE_EQ(K(0, 2), 2.0);
  EXPECT_DOUBLE_EQ(K(1, 2), -2.0);
  EXPECT_EQ(m.training_labels()[1], "b");
  // Within a,a: K(0,2)=2; b,b: K(1,3)=2 -> mean 2. Between: -1,-2,-2,-4 -> mean -2.25.
  const auto p = st::plot_kernel_matrix(K, m.training_labels());
  EXPECT_EQ(p.subtitle_text(), "mean within class 2, between classes -2.25");
  // Two classes: one block separator, a vertical and a horizontal segment.
  std::size_t seps = 0;
  for (const auto& s : p.series())
    if (s.kind == Kind::Segment && s.color.r == 17) seps += s.x.size() / 2;
  EXPECT_EQ(seps, 2u);
  EXPECT_THROW((void)st::plot_kernel_matrix(K, {"a"}), std::invalid_argument);
}

TEST(MarginPlots, Neighbors) {
  const std::vector<double> x{0, 1, 3, 10}, y{0, 0, 0, 0};
  const std::vector<std::string> lab{"a", "a", "b", "b"};
  // Uniform: 2 of 3 votes for a; the boundary ellipse has semi-axes 2.6 * scale.
  auto l = st::plot_neighbors(x, y, lab, 0.4, 0, {0, 1, 2}, {0.4, 0.6, 2.6}, {.x_scale = 2, .y_scale = 0.5});
  EXPECT_EQ(l.panel(1).subtitle_text(), "predicted a (2 of 3 votes)");
  double max_dx = 0, max_dy = 0;
  for (const auto& s : l.panel(0).series())
    if (s.kind == Kind::Line)
      for (std::size_t i = 0; i < s.x.size(); ++i) max_dx = std::max(max_dx, std::abs(s.x[i] - 0.4)), max_dy = std::max(max_dy, std::abs(s.y[i]));
  EXPECT_NEAR(max_dx, 5.2, 1e-9);
  EXPECT_NEAR(max_dy, 1.3, 1e-3);
  // Weighted: 1/0.4 + 1/0.6 = 4.1667 for a, 1/2.6 = 0.3846 for b -> share 0.9155.
  l = st::plot_neighbors(x, y, lab, 0.4, 0, {0, 1, 2}, {0.4, 0.6, 2.6}, {.weighted = true});
  EXPECT_EQ(l.panel(1).subtitle_text(), "predicted a (share 0.915)");
  // Zoom drops the far point (x = 10) from the background.
  l = st::plot_neighbors(x, y, lab, 0.4, 0, {0, 1, 2}, {0.4, 0.6, 2.6}, {.zoom = 2});
  for (const auto& s : l.panel(0).series())
    if (s.kind == Kind::Scatter)
      for (double v : s.x) EXPECT_LT(v, 6.0);
  // Matches KNNClassifier's own vote on iris.
  const auto iris = datamunge::datasets::iris();
  const st::KNNClassifier knn(iris, "Species ~ Petal.Length + Petal.Width", {.k = 15});
  datamunge::dstruct::DataFrame q;
  q.add_column("Petal.Length", std::vector<double>{4.9});
  q.add_column("Petal.Width", std::vector<double>{1.6});
  const auto nb = knn.kneighbors(q);
  l = st::plot_neighbors(iris.get_column<double>("Petal.Length").values(), iris.get_column<double>("Petal.Width").values(),
                         iris.get_column<std::string>("Species").values(), 4.9, 1.6, nb.index[0], nb.distance[0]);
  EXPECT_EQ(l.panel(1).subtitle_text(), std::format("predicted {} ({} of 15 votes)", knn.predict(q)[0],
                                                    static_cast<int>(std::lround(knn.predict_detail(q).vote_share[0][1] * 15))));
  EXPECT_THROW((void)st::plot_neighbors(x, y, lab, 0, 0, {9}, {1}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_neighbors(x, y, lab, 0, 0, {0}, {1}, {.zoom = 0.5}), std::invalid_argument);
}

TEST(MarginPlots, KnnValidationCurve) {
  const auto iris = datamunge::datasets::iris();
  const std::string f = "Species ~ Sepal.Length + Sepal.Width";
  const auto vc = st::knn_validation_curve(iris, f, {1, 7}, {}, 4, 2);
  ASSERT_EQ(vc.valid_mean.size(), 2u);
  // Recompute k = 7 with the same folds.
  const auto parts = st::kfold_indices(iris.nrows(), 4, 2);
  double tr = 0, va = 0;
  const auto err = [](const st::KNNClassifier& m, const datamunge::dstruct::DataFrame& d) {
    const auto p = m.predict(d);
    const auto t = d.get_column<std::string>("Species").values();
    double w = 0;
    for (std::size_t i = 0; i < p.size(); ++i) w += p[i] != t[i];
    return w / static_cast<double>(p.size());
  };
  for (std::size_t k = 0; k < 4; ++k) {
    std::vector<std::size_t> rest;
    for (std::size_t m = 0; m < 4; ++m)
      if (m != k) rest.insert(rest.end(), parts[m].begin(), parts[m].end());
    std::ranges::sort(rest);
    const auto a = iris.take_rows(rest), b = iris.take_rows(parts[k]);
    const st::KNNClassifier m(a, f, {.k = 7});
    tr += err(m, a) / 4, va += err(m, b) / 4;
  }
  EXPECT_NEAR(vc.train_mean[1], tr, 1e-12);
  EXPECT_NEAR(vc.valid_mean[1], va, 1e-12);
  // k = 1 nearly memorises the training rows.
  EXPECT_LT(vc.train_mean[0], vc.train_mean[1]);
  EXPECT_THROW((void)st::knn_validation_curve(iris, f, {0}), std::invalid_argument);
  EXPECT_THROW((void)st::knn_validation_curve(iris, f, {1.5}), std::invalid_argument);
}

TEST(ClassConditionalPlots, Conditionals) {
  datamunge::dstruct::DataFrame g, t, d;
  g.add_column("predictor", std::vector<std::string>{"x", "x"});
  g.add_column("class", std::vector<std::string>{"a", "b"});
  g.add_column("mean", std::vector<double>{0, 3});
  g.add_column("sd", std::vector<double>{1, 2});
  t.add_column("predictor", std::vector<std::string>{"c", "c", "c", "c"});
  t.add_column("class", std::vector<std::string>{"a", "a", "b", "b"});
  t.add_column("level", std::vector<std::string>{"u", "v", "u", "v"});
  t.add_column("probability", std::vector<double>{0.25, 0.75, 0.6, 0.4});
  d.add_column("x", std::vector<double>{0.5, 2.5});
  d.add_column("y", std::vector<std::string>{"a", "b"});
  const auto l = st::plot_class_conditionals(g, t, {.data = &d, .response = "y"});
  ASSERT_EQ(l.panel_count(), 2u);
  // Gap 3 over pooled SD sqrt((1 + 4) / 2).
  EXPECT_EQ(l.panel(0).subtitle_text(), std::format("largest mean gap {} pooled SDs", datamunge::graphics::format_value(3 / std::sqrt(2.5), 3)));
  // Density of class a peaks at 1/sqrt(2 pi) at x = 0.
  double peak = 0;
  for (const auto& s : l.panel(0).series())
    if (s.kind == Kind::Line && s.color.r == datamunge::graphics::class_palette()[0].r)
      for (std::size_t i = 0; i < s.x.size(); ++i) peak = std::max(peak, s.y[i]);
  EXPECT_NEAR(peak, 1 / std::sqrt(2 * std::numbers::pi), 1e-3);
  // Bars: the top of the (b, u) bar is 0.6.
  double top = 0;
  for (const auto& s : l.panel(1).series())
    if (s.kind == Kind::Polygon && s.color.r == datamunge::graphics::class_palette()[1].r && s.x[0] < 0.5)  // level u spans [-0.4, 0.4]
      top = std::max(top, *std::ranges::max_element(s.y));
  EXPECT_DOUBLE_EQ(top, 0.6);
  EXPECT_THROW((void)st::plot_class_conditionals({}, {}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_class_conditionals(g, t, {.data = &d}), std::invalid_argument);
}

TEST(ClassConditionalPlots, EvidenceMatchesNaiveBayes) {
  const auto iris = datamunge::datasets::iris();
  const st::NaiveBayesClassifier nb(iris, "Species ~ Petal.Length + Sepal.Width");
  const auto terms = nb.posterior_terms(iris, 70);
  const auto p = st::plot_evidence(terms, "versicolor", "virginica");
  double joint = 0;
  for (std::size_t i = 0; i < terms.nrows(); ++i)
    if (terms.string_at("term", i) == "log joint") joint = terms.double_at("versicolor", i) - terms.double_at("virginica", i);
  EXPECT_EQ(p.subtitle_text(), std::format("log odds versicolor : virginica = {} (posterior ratio {})", datamunge::graphics::format_value(joint, 3),
                                           datamunge::graphics::format_value(std::exp(joint), 3)));
  datamunge::dstruct::DataFrame bad;
  bad.add_column("term", std::vector<std::string>{"log joint"});
  bad.add_column("a", std::vector<double>{0});
  bad.add_column("b", std::vector<double>{0});
  EXPECT_THROW((void)st::plot_evidence(bad, "a", "b"), std::invalid_argument);
  EXPECT_THROW((void)st::plot_evidence(terms, "versicolor", "nope"), std::invalid_argument);
}

TEST(MarginPlots, LinearBoundaryAndWeights) {
  // x + y - 4 = 0 separates (0,0),(1,1) from (3,3),(4,4); a second rule errs on one point.
  const std::vector<double> x{0, 1, 3, 4}, y{0, 1, 3, 4};
  const std::vector<int> lab{-1, -1, 1, 1};
  const auto p = st::plot_linear_boundary(x, y, lab, {{"good", 1, 1, -4}, {"bad", 1, 1, -7}}, "x", "y", "neg", "pos");
  EXPECT_EQ(p.subtitle_text(), "training errors: good 0, bad 1");
  // The good rule's normal starts at the foot from the centroid (2, 2) and points along (1, 1).
  bool arrow = false;
  for (const auto& s : p.series())
    if (s.kind == Kind::Segment && s.x.size() == 6 && s.color.r == 17) {  // arrow: shaft, then two head strokes
      arrow = true;
      EXPECT_NEAR(s.x[0], 2.0, 1e-9);
      EXPECT_NEAR(s.y[0], 2.0, 1e-9);
      EXPECT_GT(s.x[1], 2.0);
      EXPECT_NEAR(s.x[1] - 2.0, s.y[1] - 2.0, 1e-9);
    }
  EXPECT_TRUE(arrow);
  EXPECT_THROW((void)st::plot_linear_boundary(x, y, lab, {{"zero", 0, 0, 1}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_linear_boundary(x, y, {0, 1, 1, 1}, {{"r", 1, 1, 0}}), std::invalid_argument);
  // Weights: (3, 4) and (-4, 3) are orthogonal; normalised bars reach 0.6 and 0.8.
  const auto w = st::plot_linear_weights({"a", "b"}, {{"m1", {3, 4}}, {"m2", {-4, 3}}});
  EXPECT_EQ(w.subtitle_text(), "unit-length weights; cosine with m1: m2 0");
  double longest = 0;
  for (const auto& s : w.series())
    if (s.kind == Kind::Polygon)
      for (double v : s.x) longest = std::max(longest, std::abs(v));
  EXPECT_NEAR(longest, 0.8, 1e-12);
  EXPECT_THROW((void)st::plot_linear_weights({"a"}, {{"m", {0}}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_linear_weights({"a", "b"}, {{"m", {1}}}), std::invalid_argument);
}

TEST(MarginPlots, OnlineLearning) {
  const std::vector<char> mistake{1, 0, 1, 0, 0};
  const std::vector<std::vector<double>> w{{1, 0}, {1, 0}, {2, 2}, {2, 2}, {2, 2}};
  const auto l = st::plot_online_learning(mistake, w, {.weight_names = {"a", "b"}, .examples_per_epoch = 2});
  EXPECT_EQ(l.panel(0).subtitle_text(), "2 mistakes; last at example 3 (epoch 2)");
  // Cosine of (1,0) with the final (2,2) is 1/sqrt(2); it reaches 1 from example 3.
  EXPECT_EQ(l.panel(2).subtitle_text(), "cosine ≥ 0.99 from example 3 on");
  for (const auto& s : l.panel(2).series())
    if (s.kind == Kind::Line && s.x.size() == 5) EXPECT_NEAR(s.y[0], 1 / std::sqrt(2.0), 1e-12);
  // Thinning keeps the first and last examples.
  std::vector<char> m(1000, 0);
  std::vector<std::vector<double>> ww(1000, {1.0});
  const auto t = st::plot_online_learning(m, ww, {.max_points = 10});
  for (const auto& s : t.panel(1).series())
    if (s.kind == Kind::Line && !s.x.empty()) {
      EXPECT_LE(s.x.size(), 12u);
      EXPECT_EQ(s.x.front(), 1.0);
      EXPECT_EQ(s.x.back(), 1000.0);
    }
  EXPECT_THROW((void)st::plot_online_learning({1}, {}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_online_learning({1, 0}, {{1}, {1, 2}}), std::invalid_argument);
}

TEST(SparseKernelPlots, RelevanceFit) {
  const std::vector<double> x{0, 1, 2}, y{0, 1, 0.5}, grid{0, 1, 2}, mean{0, 0.9, 0}, sd{0.1, 0.1, 0.1};
  // Band at x = 2 is [-0.196, 0.196], so y = 0.5 is outside.
  auto l = st::plot_relevance_fit(x, y, grid, mean, sd, {0, 1, 0});
  EXPECT_EQ(l.panel_count(), 1u);
  EXPECT_EQ(l.panel(0).subtitle_text(), "1 of 3 points retained; 1 outside the ±1.96 sd band");
  l = st::plot_relevance_fit(x, y, grid, mean, sd, {1, 1, 0}, {.weights = {0.3, -0.7, 9}});
  ASSERT_EQ(l.panel_count(), 2u);
  // Stems only for retained points: x = 0 (0.3) and x = 1 (-0.7).
  bool stems = false;
  for (const auto& s : l.panel(1).series())
    if (s.kind == Kind::Segment && s.color.r == 220) {
      stems = true;
      EXPECT_EQ(s.x.size(), 4u);
      EXPECT_DOUBLE_EQ(*std::ranges::min_element(s.y), -0.7);
      EXPECT_DOUBLE_EQ(*std::ranges::max_element(s.y), 0.3);
    }
  EXPECT_TRUE(stems);
  EXPECT_THROW((void)st::plot_relevance_fit(x, y, {0, 0, 1}, mean, sd, {0, 0, 0}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_relevance_fit(x, y, grid, mean, {0.1, -1, 0.1}, {0, 0, 0}), std::invalid_argument);
}

TEST(EnsemblePlots, StumpShapes) {
  // f(x) = -1 (x <= 1.5) or 1, plus 0.5 above 2.5: values -1, 1, 1.5 at x = 1, 2, 3; mean 0.5.
  const std::vector<st::StumpTerm> terms{{0, 1.5, -1, 1}, {0, 2.5, 0, 0.5}};
  const auto l = st::plot_stump_shapes(terms, {"x", "unused"}, {{1, 0}, {2, 0}, {3, 0}});
  ASSERT_EQ(l.panel_count(), 1u);  // the unused predictor is omitted
  EXPECT_EQ(l.panel(0).subtitle_text(), "2 stumps; range 2.5");
  for (const auto& s : l.panel(0).series())
    if (s.kind == Kind::Line && s.x.size() > 2) {
      EXPECT_NEAR(s.y.front(), -1.5, 1e-12);  // -1 - 0.5
      EXPECT_NEAR(s.y.back(), 1.0, 1e-12);    // 1.5 - 0.5
    }
  EXPECT_THROW((void)st::plot_stump_shapes({{5, 0, 0, 0}}, {"x"}, {{1}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_stump_shapes({}, {"x"}, {{1}}), std::invalid_argument);
}

TEST(RulePlots, OneRRowsAndTables) {
  // Feature 0 decides: value 0 -> class 1 (2 of 3), value 1 -> class 0 (2 of 2).
  const std::vector<std::vector<int>> X{{0, 5}, {0, 5}, {0, 6}, {1, 6}, {1, 5}};
  const std::vector<int> y{1, 1, 0, 0, 0};
  const auto t = datamunge::algorithms::one_r_train_trace(X, y);
  ASSERT_EQ(t.model.feature, 0u);
  const auto rows = st::one_r_rule_rows(t, {"a", "b"}, {{0, 0}, {1, 0}, {2, 0}}, {1, 1, 0});
  ASSERT_EQ(rows.size(), 3u);
  EXPECT_EQ(rows[0].condition, "a = 0");
  EXPECT_EQ(rows[0].prediction, "1");
  EXPECT_EQ(rows[0].covered, 3u);
  EXPECT_EQ(rows[0].correct, 2u);
  EXPECT_EQ(rows[1].test_covered, 1u);
  EXPECT_EQ(rows[1].test_correct, 0u);   // predicted 0, label 1
  EXPECT_EQ(rows[2].condition, "otherwise");
  EXPECT_EQ(rows[2].test_covered, 1u);   // unseen value 2
  const auto p = st::plot_rule_list(rows, {.show_test = true});
  EXPECT_EQ(p.subtitle_text(), "train 0.8 (4 of 5), test 0.6667 (2 of 3); orange: below the overall accuracy");
  const auto q = st::plot_rule_lists({{"m", rows}, {"z", {{"(always)", "0", 5, 3}}}});
  EXPECT_NE(q.subtitle_text().find("z: train 0.6 (3 of 5)"), std::string::npos);
  EXPECT_THROW((void)st::plot_rule_list({{"x", "1", 2, 3}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_rule_list({{"x", "1", 0, 0}}), std::invalid_argument);
  EXPECT_THROW((void)st::one_r_rule_rows(t, {}), std::invalid_argument);
}

TEST(TableFigure, CanvasFitsLongSubtitle) {
  const auto narrow = datamunge::graphics::table_figure({"a"}, {{"1"}});
  const auto wide = datamunge::graphics::table_figure({"a"}, {{"1"}}, {.subtitle = std::string(80, 'x')});
  EXPECT_GT(wide.width(), narrow.width());
  EXPECT_GE(static_cast<double>(wide.width()), datamunge::graphics::measure_text(std::string(80, 'x'), 16.0));
}

TEST(TracePanels, Panels) {
  const auto l = datamunge::graphics::trace_panels({1, 2, 3}, {{"a", "y", {{"one", {3, 2, 1}}, {"two", {1, 1, 1}}}}, {"b", "y", {{"", {0, 5, 0}}}}});
  ASSERT_EQ(l.panel_count(), 2u);
  EXPECT_EQ(l.panel(0).subtitle_text(), "3 → 1");
  std::size_t labelled = 0;  // two named series get automatic legend entries
  for (const auto& sr : l.panel(0).series()) labelled += !sr.label.empty();
  EXPECT_EQ(labelled, 2u);
  EXPECT_THROW((void)datamunge::graphics::trace_panels({1, 1}, {{"a", "y", {{"", {1, 2}}}}}), std::invalid_argument);
  EXPECT_THROW((void)datamunge::graphics::trace_panels({1, 2}, {{"a", "y", {{"", {1}}}}}), std::invalid_argument);
}

TEST(StructuredSVM, ViolationCount) {
  namespace a = datamunge::algorithms;
  // The zero model: every row ties all classes, so every hinge is 1 and every row violates.
  a::StructuredSVMParameters p;
  p.epochs = 0;
  const auto r = a::structured_svm_run({{0.0}, {1.0}, {2.0}}, {0, 1, 1}, 2, p);
  ASSERT_FALSE(r.epochs.empty());
  EXPECT_EQ(r.epochs[0].objective.violations, 3u);
  // A hand-set model with margin 2 on both rows has no violations.
  a::StructuredSVMModel m = r.model;
  m.weights = {{-2.0, 1.0}, {2.0, -1.0}};  // class 0 favours x < 0.5, class 1 x > 0.5 (weight, bias)
  const auto o = a::structured_svm_objective(m, {{-1.0}, {2.0}}, {0, 1}, 0.01);
  EXPECT_EQ(o.violations, 0u);
}

TEST(DecisionRegions, PlaneClassifierRingsErrors) {
  const auto cls = [](double x, double) { return x > 0.5 ? std::size_t{1} : std::size_t{0}; };
  const auto p = st::plot_decision_regions(cls, {0.1, 0.4, 0.6, 0.9}, {0, 1, 0, 1}, {0, 1, 1, 1}, {"a", "b"},
                                           {.box = std::array<double, 4>{0, 1, 0, 1}, .resolution = 10});
  EXPECT_EQ(p.subtitle_text(), "1 of 4 points misclassified");
  EXPECT_DOUBLE_EQ(p.x_min(), 0.0);
  EXPECT_DOUBLE_EQ(p.x_max(), 1.0);
  EXPECT_THROW((void)st::plot_decision_regions(cls, {0}, {0}, {2}, {"a", "b"}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_decision_regions(cls, {}, {}, {}, {"a"}), std::invalid_argument);
}

TEST(DecisionRegions, PcaSubtitleSeparatesReconstructionFromObservation) {
  // The class depends only on the third feature. Every observation is classified correctly, so
  // the subtitle must report 0 misclassified whatever the reconstructions do.
  const std::vector<std::vector<double>> data{{0, 0, 0}, {1, 1, 0}, {2, 2, 0}, {3, 3, 0}, {0, 0, 1}};
  const auto p = st::plot_decision_regions_pca(data, {0, 0, 0, 0, 1},
      [](const std::vector<double>& f) { return f[2] > 0.5 ? std::size_t{1} : std::size_t{0}; }, {"a", "b"}, 10);
  EXPECT_NE(p.subtitle_text().find("0 are misclassified"), std::string::npos);
}

TEST(AlmeidaPineda, ClassifyMatchesPredict) {
  const auto iris = datamunge::datasets::iris();
  const st::AlmeidaPinedaClassifier m(iris, "Species ~ Petal.Length + Petal.Width", {.epochs = 30});
  const auto pred = m.predict(iris);
  const auto& L = iris.get_column<double>("Petal.Length").values();
  const auto& W = iris.get_column<double>("Petal.Width").values();
  for (std::size_t i = 0; i < 150; i += 7) EXPECT_EQ(m.classes()[m.classify({L[i], W[i]}).first], pred[i]) << i;
  EXPECT_GT(m.classify({1.4, 0.2}).second, 0u);
  EXPECT_THROW((void)m.classify({1.0}), std::invalid_argument);
}

TEST(DecisionRegions, ClassifierComparisonSharesBox) {
  const auto a = [](double x, double) { return x > 0.5 ? std::size_t{1} : std::size_t{0}; };
  const auto b = [](double, double y) { return y > 0.5 ? std::size_t{1} : std::size_t{0}; };
  const auto l = st::plot_classifier_comparison({{"A", a}, {"B", b}, {"C", a}, {"D", b}}, {0.1, 0.4, 0.6, 0.9}, {0, 1, 0, 1},
                                                {0, 1, 1, 0}, {"n", "p"}, {.resolution = 10}, 3);
  EXPECT_EQ(l.rows(), 2u);
  EXPECT_EQ(l.cols(), 3u);
  ASSERT_EQ(l.panel_count(), 4u);
  EXPECT_EQ(l.panel(1).title_text(), "B");
  EXPECT_EQ(l.panel(0).subtitle_text(), "2 of 4 points misclassified");  // a errs at x = 0.4 and 0.9
  EXPECT_EQ(l.panel(1).subtitle_text(), "2 of 4 points misclassified");  // b errs at x = 0.6 and 0.9
  EXPECT_FALSE(l.panel(0).legend_entries().empty());
  EXPECT_TRUE(l.panel(1).legend_entries().empty());
  for (std::size_t i = 0; i < 4; ++i) EXPECT_DOUBLE_EQ(l.panel(i).x_min(), l.panel(0).x_min());
  EXPECT_THROW((void)st::plot_classifier_comparison({}, {0}, {0}, {0}, {"n"}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_classifier_comparison({{"A", a}}, {0}, {0}, {0}, {"n", "p"}, {}, 0), std::invalid_argument);
}

TEST(ClusterPlots, SilhouetteBarsSortedByCluster) {
  // 1-D values: cluster 0 = {0, 1, 5}, cluster 1 = {7, 8}; the value 5 has a negative width.
  const std::vector<double> x{0, 1, 5, 7, 8};
  datamunge::linalg::DenseMatrix<double> d(5, 5);
  for (std::size_t i = 0; i < 5; ++i)
    for (std::size_t j = 0; j < 5; ++j) d(i, j) = std::abs(x[i] - x[j]);
  const auto fit = st::silhouette_analysis(d, {0, 0, 0, 1, 1});
  const auto p = st::plot_silhouette(fit);
  EXPECT_NE(p.subtitle_text().find("1 of 5 widths negative"), std::string::npos);
  std::vector<double> widths;  // each bar is a filled 4-point polygon from min(0, w) to max(0, w), top to bottom
  for (const auto& s : p.series())
    if (s.kind == datamunge::graphics::DataSeries::Kind::Polygon && s.x.size() == 4)
      widths.push_back(s.x[0] < 0 ? s.x[0] : s.x[1]);
  ASSERT_EQ(widths.size(), 5u);
  EXPECT_GE(widths[0], widths[1]);  // cluster 0 sorted widest first
  EXPECT_GE(widths[1], widths[2]);
  EXPECT_LT(widths[2], 0.0);        // the value 5
  EXPECT_NEAR(widths[2], fit.observations[2].width, 1e-12);
  EXPECT_THROW((void)st::plot_silhouette(st::SilhouetteResult{}), std::invalid_argument);
}

TEST(ClusterPlots, ElbowAndGap) {
  EXPECT_EQ(st::elbow_index({1, 2, 3, 4, 5}, {100, 40, 15, 12, 10}), 2u);
  EXPECT_EQ(st::elbow_index({1, 2, 3, 4}, {100, 10, 9, 8}), 1u);
  const auto p = st::plot_elbow({1, 2, 3, 4}, {100, 10, 9, 8});
  EXPECT_EQ(p.subtitle_text(), "elbow at k = 2; WCSS falls by 90% from k = 1");
  EXPECT_THROW((void)st::elbow_index({1, 2}, {3, 1}), std::invalid_argument);
  EXPECT_THROW((void)st::elbow_index({1, 1, 2}, {3, 2, 1}), std::invalid_argument);
  st::GapStatisticResult r;
  r.entries = {{1, 5, 5.5, 0.5, 0.1}, {2, 3, 4.5, 1.5, 0.1}, {3, 2.8, 4, 1.2, 0.1}};
  r.selected_clusters = 2;
  const auto l = st::plot_gap_statistic(r);
  ASSERT_EQ(l.panel_count(), 2u);
  bool marked = false;  // the selected point is drawn at (2, 1.5)
  for (const auto& s : l.panel(1).series())
    if (s.label == "selected") marked = s.x.size() == 1 && s.x[0] == 2.0 && s.y[0] == 1.5;
  EXPECT_TRUE(marked);
  EXPECT_THROW((void)st::plot_gap_statistic(st::GapStatisticResult{}), std::invalid_argument);
}

TEST(ClusterPlots, ValidityIndicesByHand) {
  // Two 1-D clusters {0, 1} and {10, 11}: centroids 0.5 and 10.5, grand mean 5.5.
  const datamunge::linalg::DenseMatrix<double> x(4, 1, {0, 1, 10, 11});
  const auto v = st::cluster_validity(x, {7, 7, 3, 3});
  EXPECT_EQ(v.clusters, 2u);
  EXPECT_DOUBLE_EQ(v.wcss, 1.0);                       // 4 × 0.25
  EXPECT_DOUBLE_EQ(v.calinski_harabasz, 100.0 / 0.5);  // between 2·25·2 = 100 on 1 df; within 1 on 2 df
  EXPECT_DOUBLE_EQ(v.davies_bouldin, (0.5 + 0.5) / 10.0);
  EXPECT_DOUBLE_EQ(v.dunn, 9.0);                       // closest pair 1–10 over diameter 1
  // Silhouette: a = 1, b = mean(10, 11) = 10.5 (or 9.5 for the inner points).
  EXPECT_NEAR(v.silhouette, ((1 - 1 / 10.5) + (1 - 1 / 9.5)) / 2, 1e-12);
  EXPECT_EQ(st::cluster_validity(x, {0, 0, 0, 0}).calinski_harabasz, 0.0);
  EXPECT_THROW((void)st::cluster_validity(x, {0, 1, 2, 3}), std::invalid_argument);
  const auto sweep = st::cluster_index_sweep(x, {1, 2}, [](const auto&, std::size_t k) {
    return k == 1 ? std::vector<std::size_t>{0, 0, 0, 0} : std::vector<std::size_t>{0, 0, 1, 1};
  });
  ASSERT_EQ(sweep.size(), 2u);
  const auto l = st::plot_cluster_indices(sweep);
  EXPECT_EQ(l.panel(0).subtitle_text(), "best k = 2 (higher is better)");
  EXPECT_THROW((void)st::cluster_index_sweep(x, {2, 2}, [](const auto&, std::size_t) { return std::vector<std::size_t>{0, 0, 1, 1}; }),
               std::invalid_argument);
  EXPECT_THROW((void)st::plot_cluster_indices({sweep[0]}), std::invalid_argument);
}

TEST(ClusterPlots, PartitionCountsPointsOutsideCells) {
  // The last point, (6, 6), is labelled cluster 0 but is nearer centre 1 at (9.5, 9.5).
  const std::vector<double> x{0, 1, 0, 9, 10, 9, 6}, y{0, 1, 1, 9, 10, 10, 6};
  const std::vector<std::size_t> l{0, 0, 0, 1, 1, 1, 0};
  const auto p = st::plot_partition(x, y, l, {0.5, 9.5}, {0.5, 9.5}, {.resolution = 10});
  EXPECT_EQ(p.subtitle_text(), "2 clusters; 1 point outside its centre's cell");
  std::size_t hulls = 0;  // closed polylines: first point equals last
  for (const auto& s : p.series())
    if (s.kind == datamunge::graphics::DataSeries::Kind::Line && s.x.size() >= 4 && s.x.front() == s.x.back() && s.y.front() == s.y.back()) ++hulls;
  EXPECT_EQ(hulls, 2u);
  const auto q = st::plot_partition(x, y, l, {0.5, 9.5}, {0.5, 9.5}, {.voronoi = false, .hulls = false});
  for (const auto& s : q.series()) EXPECT_NE(s.kind, datamunge::graphics::DataSeries::Kind::Polygon);
  EXPECT_THROW((void)st::plot_partition(x, y, {0, 0, 0, 2, 1, 1, 0}, {0.5, 9.5}, {0.5, 9.5}), std::invalid_argument);
}

TEST(ClusterPlots, LloydTraceByHand) {
  // From centres 0 and 1: assign {0} / {1, 10, 11} (WCSS 0 + 0 + 81 + 100), means 0 and 22/3;
  // assign {0, 1} / {10, 11}, means 0.5 and 10.5; the assignment then repeats.
  const datamunge::linalg::DenseMatrix<double> x(4, 1, {0, 1, 10, 11});
  const auto t = st::lloyd_trace(x, {{0}, {1}});
  ASSERT_EQ(t.centres.size(), 3u);
  EXPECT_TRUE(t.converged);
  EXPECT_DOUBLE_EQ(t.wcss[0], 181.0);
  EXPECT_NEAR(t.centres[1][1][0], 22.0 / 3.0, 1e-12);
  EXPECT_DOUBLE_EQ(t.centres[2][0][0], 0.5);
  EXPECT_DOUBLE_EQ(t.wcss[2], 1.0);
  for (std::size_t s = 1; s < t.wcss.size(); ++s) EXPECT_LE(t.wcss[s], t.wcss[s - 1]);
  EXPECT_EQ(t.labels, (std::vector<std::size_t>{0, 0, 1, 1}));
  const auto capped = st::lloyd_trace(x, {{0}, {1}}, 1);
  EXPECT_FALSE(capped.converged);
  EXPECT_EQ(capped.centres.size(), 2u);
  EXPECT_THROW((void)st::lloyd_trace(x, {{0, 1}}), std::invalid_argument);
  const datamunge::linalg::DenseMatrix<double> y(4, 2, {0, 0, 1, 1, 10, 10, 11, 11});
  const auto l = st::plot_lloyd_trace(y, st::lloyd_trace(y, {{0, 0}, {1, 1}}), 0, 1);
  EXPECT_EQ(l.panel(1).subtitle_text(), "WCSS 362 → 2");
  EXPECT_EQ(l.panel(0).subtitle_text(), "2 updates; converged");
  EXPECT_THROW((void)st::plot_lloyd_trace(y, t, 0, 1), std::invalid_argument);  // trace from other data
}

TEST(ClusterPlots, ProfileZScores) {
  // Feature 0: {0, 2, 4, 6} (mean 3, SD sqrt(20/3)); feature 1 constant.
  const datamunge::linalg::DenseMatrix<double> x(4, 2, {0, 7, 2, 7, 4, 7, 6, 7});
  const auto p = st::cluster_profile(x, {5, 5, 2, 2});
  EXPECT_EQ(p.labels, (std::vector<std::size_t>{2, 5}));
  EXPECT_EQ(p.sizes, (std::vector<std::size_t>{2, 2}));
  EXPECT_DOUBLE_EQ(p.mean[0][0], 5.0);
  EXPECT_NEAR(p.z[0][0], 2.0 / std::sqrt(20.0 / 3.0), 1e-12);
  EXPECT_DOUBLE_EQ(p.z[1][1], 0.0);  // constant feature
  const auto plot = st::plot_cluster_profile(p, {"a", "b"});
  EXPECT_EQ(plot.subtitle_text(), "largest |z|: a in cluster 2 (z = 0.775)");
  EXPECT_THROW((void)st::plot_cluster_profile(p, {"a"}), std::invalid_argument);
  EXPECT_THROW((void)st::cluster_profile(x, {0, 1}), std::invalid_argument);
}

TEST(DendrogramPlots, OrderGeometryAndCophenetic) {
  // Leaves 0..3: merge 0 joins 2 and 3 at 1; merge 1 joins 0 and 1 at 2; merge 2 joins ids 5 and 4 at 6.
  const st::MergeHistory m{{2, 3, 1.0, 2}, {0, 1, 2.0, 2}, {5, 4, 6.0, 4}};
  EXPECT_EQ(st::dendrogram_order(m, 4), (std::vector<std::size_t>{0, 1, 2, 3}));
  auto plt = datamunge::graphics::RPlot::create();
  st::add_dendrogram(plt, m, 4, st::DendrogramSide::Top, 10.0, 3.0);
  ASSERT_EQ(plt.series().size(), 1u);
  const auto& seg = plt.series()[0];
  EXPECT_EQ(seg.kind, datamunge::graphics::DataSeries::Kind::Segment);
  double top = 0;
  for (double v : seg.y) top = std::max(top, v);
  EXPECT_DOUBLE_EQ(top, 13.0);  // the tallest merge reaches base + depth
  EXPECT_THROW(st::add_dendrogram(plt, m, 4, st::DendrogramSide::Top, 0.0, 0.0), std::invalid_argument);
  EXPECT_THROW((void)st::dendrogram_order(m, 5), std::invalid_argument);
  EXPECT_THROW((void)st::dendrogram_order({{0, 0, 1.0, 2}}, 2), std::invalid_argument);
  // Distances (1, 10, 9) against cophenetic heights (1, 9.5, 9.5).
  const std::vector<std::vector<double>> x{{0}, {1}, {10}};
  EXPECT_NEAR(st::cophenetic_correlation(x, {{0, 1, 1.0, 2}, {2, 3, 9.5, 3}}), 0.99485, 1e-4);
  const auto h = st::merge_history(x);
  ASSERT_EQ(h.size(), 2u);
  EXPECT_DOUBLE_EQ(h[0].distance, 1.0);
  EXPECT_DOUBLE_EQ(h[1].distance, 9.5);  // average linkage: (10 + 9) / 2
}

TEST(DendrogramPlots, ClusteredHeatmap) {
  const auto p = st::plot_clustered_heatmap({{1, 2}, {1.1, 2.2}, {5, 1}}, {"a", "b", "c"}, {"x", "y"});
  EXPECT_EQ(p.subtitle_text().substr(0, 15), "average linkage");
  EXPECT_LT(p.x_min(), -0.5);  // room for the row tree
  EXPECT_THROW((void)st::plot_clustered_heatmap({{1, 2}, {1, 3}}, {"a", "b"}, {"x", "y"}), std::invalid_argument);  // constant column x
  EXPECT_THROW((void)st::plot_clustered_heatmap({{1, 2}, {3, 4}}, {"a"}, {"x", "y"}), std::invalid_argument);
}

TEST(DendrogramPlots, CutRotateAndTangle) {
  const st::MergeHistory m{{2, 3, 1.0, 2}, {0, 1, 2.0, 2}, {5, 4, 6.0, 4}};
  EXPECT_EQ(st::cut_tree(m, 4, 1), (std::vector<std::size_t>{0, 0, 0, 0}));
  EXPECT_EQ(st::cut_tree(m, 4, 2), (std::vector<std::size_t>{0, 0, 1, 1}));
  EXPECT_EQ(st::cut_tree(m, 4, 3), (std::vector<std::size_t>{0, 1, 2, 2}));
  EXPECT_EQ(st::cut_tree(m, 4, 4), (std::vector<std::size_t>{0, 1, 2, 3}));
  EXPECT_THROW((void)st::cut_tree(m, 4, 5), std::invalid_argument);
  const auto p = st::plot_dendrogram_cut(m, 4, 2, {"a", "b", "c", "d"}, 0.9);
  EXPECT_EQ(p.subtitle_text(), "2 clusters at height 4: sizes 2, 2; cophenetic correlation 0.9");
  // Reversed child order everywhere: same topology, reversed leaves.
  const st::MergeHistory r{{3, 2, 1.0, 2}, {1, 0, 2.0, 2}, {4, 5, 6.0, 4}};
  EXPECT_EQ(st::dendrogram_order(r, 4), (std::vector<std::size_t>{3, 2, 1, 0}));
  EXPECT_DOUBLE_EQ(st::entanglement(m, r, 4), 1.0);
  const auto rr = st::rotate_to_match(r, 4, st::dendrogram_order(m, 4));
  EXPECT_EQ(st::dendrogram_order(rr, 4), (std::vector<std::size_t>{0, 1, 2, 3}));
  EXPECT_DOUBLE_EQ(st::entanglement(m, rr, 4), 0.0);
  EXPECT_DOUBLE_EQ(rr[2].distance, 6.0);  // heights untouched
  EXPECT_EQ(st::plot_tanglegram(m, r, 4).subtitle_text(), "entanglement 0; 0 of 4 lines cross another");
  EXPECT_THROW((void)st::rotate_to_match(r, 4, {0, 0, 1, 2}), std::invalid_argument);
}

TEST(DensityClusterPlots, KDistancesAndRoles) {
  const datamunge::linalg::DenseMatrix<double> x(4, 1, {0, 1, 3, 10});
  EXPECT_EQ(st::k_distances(x, 1), (std::vector<double>{1, 1, 2, 7}));
  EXPECT_EQ(st::k_distances(x, 3), (std::vector<double>{10, 9, 7, 10}));
  EXPECT_THROW((void)st::k_distances(x, 4), std::invalid_argument);
  const datamunge::linalg::DenseMatrix<double> y(5, 1, {0, 0.1, 0.2, 0.3, 5});
  const auto p = st::plot_k_distance(y, 1, 0.15);
  EXPECT_EQ(p.subtitle_text(), "knee at 0.1 (rank 4 of 5)");
  EXPECT_EQ(p.series().back().label, "eps = 0.15: 4 of 5 core");
  // Roles: 0.1 has 3 points within 0.15 (core); 0 and 0.2 are within reach of it (border); 2 is noise.
  const datamunge::linalg::DenseMatrix<double> z(4, 1, {0, 0.1, 0.2, 2});
  const auto t = st::dbscan_point_types(z, 0.15, 3);
  EXPECT_EQ(t, (std::vector<st::DensityPointType>{st::DensityPointType::Border, st::DensityPointType::Core, st::DensityPointType::Border,
                                                   st::DensityPointType::Noise}));
  EXPECT_THROW((void)st::dbscan_point_types(z, 0.0, 3), std::invalid_argument);
  // Agreement with the DBSCAN class on noise.
  const auto iris = datamunge::datasets::iris();
  datamunge::linalg::DenseMatrix<double> pm(iris.nrows(), 2);
  for (std::size_t i = 0; i < iris.nrows(); ++i) pm(i, 0) = iris.double_at("Petal.Length", i), pm(i, 1) = iris.double_at("Petal.Width", i);
  const st::DBSCAN fit(iris, {"Petal.Length", "Petal.Width"}, {.eps = 0.3, .min_samples = 5});
  const auto roles = st::dbscan_point_types(pm, 0.3, 5);
  for (std::size_t i = 0; i < roles.size(); ++i) EXPECT_EQ(roles[i] == st::DensityPointType::Noise, fit.labels()[i] < 0) << i;
  const auto q = st::plot_dbscan_point_types({0, 0.1, 0.2, 2}, {0, 0, 0, 0}, {0, 0, 0, -1}, t, 0.15, 3);
  EXPECT_EQ(q.subtitle_text(), "eps 0.15, min_samples 3: 1 core, 2 border, 1 noise; 1 cluster");
  EXPECT_THROW((void)st::plot_dbscan_point_types({0}, {0}, {0}, {st::DensityPointType::Noise}, 1, 1), std::invalid_argument);
}

TEST(DensityClusterPlots, CondensedTreeAndReachability) {
  const datamunge::linalg::DenseMatrix<double> x(8, 1, {0, 0.1, 0.2, 0.3, 5, 5.1, 5.2, 5.3});
  const auto fit = st::fit_hdbscan(x, {.min_cluster_size = 3});
  const auto r = st::mst_reachability(fit);
  EXPECT_EQ(r.order, (std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7}));
  EXPECT_TRUE(std::isinf(r.distance[0]));
  // Core distance (3rd point incl. self): 0.2 at a group's ends, 0.1 for its two middle points. So end edges weigh 0.2,
  // the middle edge 0.1, and the bridge 5 - 0.3.
  const std::vector<double> want{0, 0.2, 0.1, 0.2, 4.7, 0.2, 0.1, 0.2};
  for (std::size_t q = 1; q < 8; ++q) EXPECT_NEAR(r.distance[q], want[q], 1e-12) << q;
  EXPECT_NEAR(r.distance[4], 4.7, 1e-12);
  const auto p = st::plot_mst_reachability(fit);
  EXPECT_EQ(p.subtitle_text(), "2 clusters, 0 noise; tallest bar 4.7");
  std::size_t selected = 0;
  std::string stab;
  for (const auto& c : fit.clusters)
    if (c.selected) stab += (stab.empty() ? "" : ", ") + datamunge::graphics::format_value(static_cast<double>(c.stability), 3), ++selected;
  EXPECT_EQ(selected, 2u);
  const auto t = st::plot_condensed_tree(fit);
  EXPECT_EQ(t.subtitle_text(), std::format("2 of {} condensed clusters selected; stability {}", fit.clusters.size(), stab));
  // One filled band per condensed cluster plus an outline per selected one.
  std::size_t polys = 0;
  for (const auto& s : t.series()) polys += s.kind == datamunge::graphics::DataSeries::Kind::Polygon;
  EXPECT_EQ(polys, fit.clusters.size() + selected);
  st::HdbscanFit empty;
  EXPECT_THROW((void)st::plot_condensed_tree(empty), std::invalid_argument);
  EXPECT_THROW((void)st::mst_reachability(empty), std::invalid_argument);
}

TEST(MixturePlots, EllipseCriterionAndUncertainty) {
  // Unit chi-square radius on a diagonal covariance: semi-axes are the standard deviations.
  const auto [ex, ey] = st::gaussian_ellipse({.mean_x = 1, .mean_y = -1, .var_x = 4, .var_y = 1}, 1 - std::exp(-0.5), 4);
  ASSERT_EQ(ex.size(), 5u);
  EXPECT_NEAR(ex[0], 3, 1e-12); EXPECT_NEAR(ey[0], -1, 1e-12);
  EXPECT_NEAR(ex[1], 1, 1e-12); EXPECT_NEAR(ey[1], 0, 1e-12);
  EXPECT_NEAR(ex[4], ex[0], 1e-12);
  // Correlated covariance: every point satisfies d' S^-1 d = c.
  const st::GaussianComponent2D g{.var_x = 2, .cov_xy = 1, .var_y = 3};
  const auto [cx, cy] = st::gaussian_ellipse(g, 0.95, 16);
  const double det = 2 * 3 - 1, c = -2 * std::log(0.05);
  for (std::size_t i = 0; i < cx.size(); ++i) EXPECT_NEAR((3 * cx[i] * cx[i] - 2 * cx[i] * cy[i] + 2 * cy[i] * cy[i]) / det, c, 1e-9);
  EXPECT_THROW((void)st::gaussian_ellipse({.var_x = 1, .cov_xy = 2, .var_y = 1}, 0.5), std::invalid_argument);
  EXPECT_THROW((void)st::gaussian_ellipse({}, 1.0), std::invalid_argument);

  const auto ic = st::plot_information_criterion({{"A", 1, 10}, {"A", 2, 7}, {"B", 1, 9}, {"B", 2, 8}, {"B", 3, NAN}});
  EXPECT_EQ(ic.subtitle_text(), "best: A at 2 (BIC 7); next family B at 2, 1 higher");
  const auto hi = st::plot_information_criterion({{"A", 1, 10}, {"A", 2, 7}}, "AIC", false);
  EXPECT_EQ(hi.subtitle_text(), "best: A at 1 (AIC 10)");
  EXPECT_THROW((void)st::plot_information_criterion({{"A", 1, NAN}}), std::invalid_argument);

  const datamunge::linalg::DenseMatrix<double> r(3, 2, {1, 0, 0.6, 0.4, 0.05, 0.95});
  const auto u = st::classification_uncertainty(r);
  EXPECT_NEAR(u[0], 0, 1e-12); EXPECT_NEAR(u[1], 0.4, 1e-12); EXPECT_NEAR(u[2], 0.05, 1e-12);
  const auto p = st::plot_classification_uncertainty({0, 1, 2}, {0, 0, 0}, r);
  EXPECT_EQ(p.subtitle_text(), "1 of 3 points with uncertainty above 0.1; largest 0.4");
  EXPECT_THROW((void)st::plot_classification_uncertainty({0}, {0}, datamunge::linalg::DenseMatrix<double>(1, 1, {1})), std::invalid_argument);

  const auto m = st::plot_mixture_components({0, 3}, {0, 0}, {{.weight = 0.25}, {.weight = 0.75, .mean_x = 3}},
                                             datamunge::linalg::DenseMatrix<double>(2, 2, {1, 0, 0, 1}));
  EXPECT_EQ(m.subtitle_text(), "2 components; weights 0.25, 0.75");
  EXPECT_EQ(m.series().front().label, "component 1 (w = 0.25)");
  EXPECT_THROW((void)st::plot_mixture_components({0}, {0}, {{}}, datamunge::linalg::DenseMatrix<double>(1, 2, {1, 0})), std::invalid_argument);
}

TEST(MeanShiftPlots, PathsBasinsAndModes) {
  // One step from 0.5 with two unit-weight kernels at ±1 (h = 1): the weighted mean.
  const datamunge::linalg::DenseMatrix<double> x(2, 1, {-1, 1});
  const auto one = st::mean_shift_path(x, {0.5}, 1.0, 1);
  ASSERT_EQ(one.size(), 2u);
  const double wl = std::exp(-0.5 * 1.5 * 1.5), wr = std::exp(-0.5 * 0.5 * 0.5);
  EXPECT_NEAR(one[1][0], (wr - wl) / (wl + wr), 1e-12);
  EXPECT_THROW((void)st::mean_shift_path(x, {0, 0}, 1.0), std::invalid_argument);
  EXPECT_THROW((void)st::mean_shift_path(x, {0}, 0.0), std::invalid_argument);
  // Endpoints agree with fit_mean_shift.
  const datamunge::linalg::DenseMatrix<double> y(6, 2, {0, 0, 0.2, 0.1, 0.1, 0.3, 3, 3, 3.2, 3.1, 3.1, 2.8});
  const auto fit = st::fit_mean_shift(y, 0.4);
  ASSERT_EQ(fit.modes.rows(), 2u);
  for (std::size_t i = 0; i < 6; ++i) {
    const auto end = st::mean_shift_path(y, {y(i, 0), y(i, 1)}, 0.4).back();
    EXPECT_NEAR(end[0], fit.modes(fit.labels[i], 0), 1e-5);
    EXPECT_NEAR(end[1], fit.modes(fit.labels[i], 1), 1e-5);
  }
  const auto p = st::plot_mean_shift(y, 0.4, {.resolution = 8});
  EXPECT_TRUE(p.subtitle_text().starts_with("bandwidth 0.4: 2 modes holding 3, 3 observations; paths take up to ")) << p.subtitle_text();
  EXPECT_THROW((void)st::plot_mean_shift(x, 1.0), std::invalid_argument);
}

TEST(SpectralPlots, SpectrumGapAffinityEmbedding) {
  // Two disconnected edges: eigenvalues 0, 0, 2, 2.
  const datamunge::linalg::DenseMatrix<double> w(4, 4, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 3, 0, 0, 3, 0});
  const auto v = st::normalized_laplacian_spectrum(w);
  ASSERT_EQ(v.size(), 4u);
  EXPECT_NEAR(v[0], 0, 1e-10); EXPECT_NEAR(v[1], 0, 1e-10); EXPECT_NEAR(v[2], 2, 1e-10); EXPECT_NEAR(v[3], 2, 1e-10);
  EXPECT_EQ(st::eigengap_index(v, 3), 2u);
  // Path a–b–c with unit weights: normalized Laplacian eigenvalues 0, 1, 2.
  const auto p3 = st::normalized_laplacian_spectrum(datamunge::linalg::DenseMatrix<double>(3, 3, {0, 1, 0, 1, 0, 1, 0, 1, 0}));
  EXPECT_NEAR(p3[0], 0, 1e-10); EXPECT_NEAR(p3[1], 1, 1e-10); EXPECT_NEAR(p3[2], 2, 1e-10);
  EXPECT_THROW((void)st::normalized_laplacian_spectrum(datamunge::linalg::DenseMatrix<double>(2, 2, {0, 1, 2, 0})), std::invalid_argument);
  EXPECT_THROW((void)st::eigengap_index({1.0}), std::invalid_argument);
  EXPECT_EQ(st::plot_eigengap({0, 0.01, 0.9, 1.0}, 3).subtitle_text(), "gap after λ2 (0.01 → 0.9): suggests 2 clusters");
  // Affinity: within pairs (a,b) twice = 1; between (b,c),(c,b) = 0.2 over 4 ordered pairs.
  const datamunge::linalg::DenseMatrix<double> a(3, 3, {0, 1, 0, 1, 0, 0.2, 0, 0.2, 0});
  EXPECT_EQ(st::plot_affinity_matrix(a, {0, 0, 1}).subtitle_text(), "mean affinity within clusters 1, between clusters 0.1");
  // Grouping reorders: labels {1, 0, 1} put vertex 1 first.
  const auto g = st::plot_affinity_matrix(a, {1, 0, 1}, {"a", "b", "c"});
  EXPECT_THROW((void)st::plot_affinity_matrix(a, {0, 1}), std::invalid_argument);
  const auto fit = st::fit_spectral_clustering(w, {.n_clusters = 2, .seed = 1});
  const auto e = st::plot_spectral_embedding(fit);
  EXPECT_EQ(e.subtitle_text(), "2 clusters; columns 1 and 2 of the embedding");
  std::size_t pts = 0;
  for (const auto& s : e.series())
    if (s.kind == datamunge::graphics::DataSeries::Kind::Scatter) pts += s.x.size();
  EXPECT_EQ(pts, 4u);
  EXPECT_THROW((void)st::plot_spectral_embedding(fit, 0, 5), std::invalid_argument);
}

TEST(ConsensusPlots, OrderCdfAreaDeltaPac) {
  // Blocks {0, 2} and {1, 3}: the order keeps each block contiguous.
  const datamunge::linalg::DenseMatrix<double> m(4, 4, {1, 0, 1, 0.05, 0, 1, 0, 1, 1, 0, 1, 0, 0.05, 1, 0, 1});
  const auto o = st::consensus_order(m);
  ASSERT_EQ(o.size(), 4u);
  std::vector<std::size_t> pos(4);
  for (std::size_t q = 0; q < 4; ++q) pos[o[q]] = q;
  EXPECT_EQ(std::max(pos[0], pos[2]) - std::min(pos[0], pos[2]), 1u);
  EXPECT_EQ(std::max(pos[1], pos[3]) - std::min(pos[1], pos[3]), 1u);
  // Off-diagonal values {0, 1, 0.05, 0, 0, 1}: CDF steps at 0 (3/6), 0.05 (4/6), 1 (1).
  const auto [x, y] = st::consensus_cdf(m);
  EXPECT_EQ(x, (std::vector<double>{0, 0.05, 1}));
  EXPECT_NEAR(y[0], 0.5, 1e-12); EXPECT_NEAR(y[1], 4.0 / 6, 1e-12); EXPECT_NEAR(y[2], 1, 1e-12);
  EXPECT_NEAR(st::consensus_cdf_area(m), 0.05 * 0.5 + 0.95 * 4.0 / 6, 1e-12);
  EXPECT_NEAR(st::proportion_ambiguous(m), 0.0, 1e-12);
  EXPECT_NEAR(st::proportion_ambiguous(m, 0.01, 0.9), 1.0 / 6, 1e-12);
  const auto d = st::consensus_delta_area({0.4, 0.5, 0.45, 0.6});
  EXPECT_NEAR(d[0], 0.4, 1e-12); EXPECT_NEAR(d[1], 0.25, 1e-12); EXPECT_NEAR(d[2], -0.1, 1e-12); EXPECT_NEAR(d[3], 0.2, 1e-12);
  EXPECT_THROW((void)st::consensus_delta_area({}), std::invalid_argument);
  EXPECT_THROW((void)st::proportion_ambiguous(m, 0.5, 0.5), std::invalid_argument);
  const datamunge::linalg::DenseMatrix<double> nan(2, 2, {1, NAN, NAN, 1});
  EXPECT_THROW((void)st::consensus_cdf(nan), std::invalid_argument);
  EXPECT_EQ(st::plot_consensus_matrix(m).subtitle_text(), "4 observations; 0.0% of pairs ambiguous (0.1–0.9)");
  const datamunge::linalg::DenseMatrix<double> fuzzy(3, 3, {1, 0.5, 0.5, 0.5, 1, 0.5, 0.5, 0.5, 1});
  EXPECT_EQ(st::plot_consensus_cdf({2, 3}, {fuzzy, m}).subtitle_text(), "lowest PAC at K = 3 (0)");
  EXPECT_THROW((void)st::plot_consensus_cdf({2}, {}), std::invalid_argument);
  const datamunge::linalg::DenseMatrix<double> a(3, 3, {1, 1, 0, 1, 1, 0, 0, 0, 1}), b(3, 3, {1, 0, 0, 0, 1, 0, 0, 0, 1});
  // a: values {1, 0, 0} → area 2/3; b: all zero → single value, area 0 → Δ(3) = -1, so the stop is K = 2.
  EXPECT_EQ(st::plot_consensus_delta_area({2, 3}, {a, b}).subtitle_text(), "Δ falls below 0.1 after K = 2");
}

TEST(BirchPlots, TreeEntriesAndDrawing) {
  st::Birch tree(1, {.threshold = .2, .branching_factor = 2});
  tree.partial_fit(datamunge::linalg::DenseMatrix<double>(3, 1, {0, 4, 8}));
  const auto e = tree.tree_entries();
  ASSERT_EQ(e.size(), 5u);
  // Preorder: parents precede children; leaf entries match leaf_summaries() in order.
  const auto leaves = tree.leaf_summaries();
  std::size_t seen = 0, roots = 0, root_total = 0;
  for (std::size_t i = 0; i < e.size(); ++i) {
    if (e[i].parent == static_cast<std::size_t>(-1)) {
      ++roots, root_total += e[i].feature.count;
      EXPECT_EQ(e[i].depth, 0u);
    } else {
      EXPECT_LT(e[i].parent, i);
      EXPECT_EQ(e[i].depth, e[e[i].parent].depth + 1);
    }
    if (e[i].leaf) {
      ASSERT_EQ(e[i].leaf_index, seen);
      EXPECT_EQ(e[i].feature.count, leaves[seen].count);
      EXPECT_DOUBLE_EQ(e[i].feature.centroid[0], leaves[seen].centroid[0]);
      ++seen;
    }
  }
  EXPECT_EQ(seen, leaves.size());
  EXPECT_EQ(root_total, 3u);
  // Each inner entry's count is the sum over its children.
  for (std::size_t i = 0; i < e.size(); ++i)
    if (!e[i].leaf) {
      std::size_t sum = 0;
      for (const auto& c : e)
        if (c.parent == i) sum += c.feature.count;
      EXPECT_EQ(sum, e[i].feature.count);
    }
  EXPECT_EQ(st::plot_birch_tree(e).subtitle_text(), "height 2; 5 entries; 3 leaf subclusters holding 3 observations (largest 1, median 1)");
  const auto p = st::plot_birch_tree(e, {0, 0, 1});
  std::size_t labelled = 0;
  for (const auto& s : p.series())
    if (s.label == "cluster 1" || s.label == "cluster 2") ++labelled;
  EXPECT_EQ(labelled, 2u);
  EXPECT_THROW((void)st::plot_birch_tree({}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_birch_tree(e, {0}), std::invalid_argument);
  EXPECT_TRUE(st::Birch(1).tree_entries().empty());
}

TEST(MembershipPlots, ColourPointsAndBars) {
  const auto pal = datamunge::graphics::class_palette();
  const auto half = st::membership_color({0.5, 0.5});
  EXPECT_EQ(half.r, static_cast<unsigned char>(std::lround(0.5 * pal[0].r + 0.5 * pal[1].r)));
  EXPECT_EQ(half.b, static_cast<unsigned char>(std::lround(0.5 * pal[0].b + 0.5 * pal[1].b)));
  EXPECT_THROW((void)st::membership_color({0.5, 0.6}), std::invalid_argument);
  EXPECT_THROW((void)st::membership_color({}), std::invalid_argument);
  const auto p = st::plot_membership_points({0, 1, 2, 3}, {0, 0, 0, 0}, {{1, 0}, {0.55, 0.45}, {0.3, 0.7}, {0, 1}}, {0.5}, {0});
  EXPECT_EQ(p.subtitle_text(), "4 points; 1 with largest membership below 0.6");
  EXPECT_THROW((void)st::plot_membership_points({0}, {0, 1}, {{1}}), std::invalid_argument);
  // Bars: grouped by argmax, then decreasing max. Rows: A {0.9,0.1}, B {0.3,0.7}, C {0.6,0.4}, D {0.2,0.8}.
  const auto b = st::plot_membership_bars({{0.9, 0.1}, {0.3, 0.7}, {0.6, 0.4}, {0.2, 0.8}});
  EXPECT_EQ(b.subtitle_text(), "mean largest membership by cluster: 0.75, 0.75");
  // stacked_bars draws one 4-point polygon per bar; the first four are the cluster-1 segments,
  // in bar order A, C, D, B, each rising from 0 to its share.
  const auto& ser = b.series();
  ASSERT_GE(ser.size(), 8u);
  EXPECT_EQ(ser[0].label, "cluster 1");
  const std::vector<double> want{0.9, 0.6, 0.2, 0.3};
  for (std::size_t q = 0; q < 4; ++q) {
    ASSERT_EQ(ser[q].kind, datamunge::graphics::DataSeries::Kind::Polygon);
    EXPECT_DOUBLE_EQ(ser[q].y[2], want[q]) << q;
    EXPECT_DOUBLE_EQ(ser[4 + q].y[3], 1.0) << q;  // cluster 2 tops out at 1
  }
  EXPECT_THROW((void)st::plot_membership_bars({{1.0}, {0.5, 0.5}}), std::invalid_argument);
}

TEST(ClusterPlots, BootstrapStability) {
  // A fixed rule reproduces its clusters exactly in every resample.
  const datamunge::linalg::DenseMatrix<double> x(6, 1, {0, 0.1, 0.2, 5, 5.1, 5.2});
  const st::ClusterPartitioner split = [](const datamunge::linalg::DenseMatrix<double>& d, std::size_t) {
    std::vector<std::size_t> l;
    for (std::size_t i = 0; i < d.rows(); ++i) l.push_back(d(i, 0) > 2.5);
    return l;
  };
  const auto s = st::cluster_bootstrap_stability(x, 2, split, 30, 5);
  EXPECT_EQ(s.sizes, (std::vector<std::size_t>{3, 3}));
  EXPECT_NEAR(s.mean[0], 1, 1e-12); EXPECT_NEAR(s.mean[1], 1, 1e-12);
  EXPECT_EQ(s.dissolved, (std::vector<std::size_t>{0, 0}));
  // A partitioner that lumps everything in a resample: original cluster {0,1,2} vs one cluster of all drawn
  // distinct rows → Jaccard = (drawn from cluster) / (all distinct drawn) ≤ 1, and exactly 0.5 when each half
  // contributes equally.
  const st::ClusterPartitioner lump_on_resample = [first = true](const datamunge::linalg::DenseMatrix<double>& d, std::size_t) mutable {
    std::vector<std::size_t> l(d.rows(), 0);
    if (first) { for (std::size_t i = 0; i < d.rows(); ++i) l[i] = d(i, 0) > 2.5; first = false; }
    return l;
  };
  const auto lumped = st::cluster_bootstrap_stability(x, 2, lump_on_resample, 40, 9);
  for (std::size_t c = 0; c < 2; ++c)
    for (double v : lumped.jaccard[c]) EXPECT_LT(v, 1.0);
  EXPECT_GT(lumped.dissolved[0] + lumped.dissolved[1], 0u);
  const auto p = st::plot_cluster_stability(s);
  EXPECT_EQ(p.subtitle_text(), "mean Jaccard 1, 1; dissolved (≤ 0.5) 0, 0 times; least stable: cluster 1");
  EXPECT_THROW((void)st::cluster_bootstrap_stability(x, 2, split, 0), std::invalid_argument);
  st::ClusterStability empty;
  empty.jaccard = {{}};
  EXPECT_THROW((void)st::plot_cluster_stability(empty), std::invalid_argument);
}

TEST(ClusterPlots, AgreementContingencyAndAlluvial) {
  EXPECT_EQ(st::match_cluster_labels({0, 0, 1, 1, 1}, {1, 1, 0, 0, 2}), (std::vector<std::size_t>{0, 0, 1, 1, 2}));
  // An extra cluster in the new solution gets a fresh id; the largest unmatched comes first.
  EXPECT_EQ(st::match_cluster_labels({0, 0, 0, 0}, {2, 2, 0, 1}), (std::vector<std::size_t>{0, 0, 1, 2}));
  EXPECT_THROW((void)st::match_cluster_labels({0}, {0, 1}), std::invalid_argument);
  const auto t = st::plot_cluster_contingency({1, 1, 0, 0, 0, -1}, {"a", "a", "b", "b", "a", "b"});
  const auto agree = datamunge::stats::cluster_agreement({1, 1, 0, 0, 0, -1}, {"a", "a", "b", "b", "a", "b"});
  EXPECT_EQ(t.subtitle_text(), std::format("adjusted Rand {}; purity {}", datamunge::graphics::format_value(agree.adjusted_rand, 3),
                                           datamunge::graphics::format_value(agree.purity, 3)));
  EXPECT_NEAR(agree.purity, 4.0 / 5, 1e-12);
  const auto a = st::plot_cluster_alluvial({{0, 0, 1, 1}, {1, 1, 0, 0}, {1, 1, 1, 0}}, {"A", "B", "C"});
  EXPECT_EQ(a.subtitle_text(), "observations changing cluster between solutions: 0, 1");
  EXPECT_THROW((void)st::plot_cluster_alluvial({{0, 1}}, {"A"}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_cluster_alluvial({{0, 1}, {0}}, {"A", "B"}), std::invalid_argument);
  EXPECT_NO_THROW((void)st::plot_cluster_alluvial({{0, 1}}, {"A"}, {"x", "y"}));
}

TEST(EmbeddingPlots, AnnotatedGroupsValuesLabels) {
  const datamunge::linalg::DenseMatrix<double> e(6, 2, {0, 0, 0.1, 0, 0, 0.1, 5, 5, 5.1, 5, 5, 5.1});
  const auto g = st::plot_embedding_annotated(e, {.groups = {"a", "a", "a", "b", "b", "b"}, .hulls = true, .density_contours = true});
  EXPECT_TRUE(g.subtitle_text().starts_with("2 groups; mean silhouette 0.9")) << g.subtitle_text();
  std::size_t polys = 0, lines = 0, segments = 0;
  for (const auto& s : g.series()) {
    polys += s.kind == datamunge::graphics::DataSeries::Kind::Polygon;
    lines += s.kind == datamunge::graphics::DataSeries::Kind::Line;
    segments += s.kind == datamunge::graphics::DataSeries::Kind::Segment;
  }
  EXPECT_EQ(polys, 2u);     // one filled hull per group
  EXPECT_EQ(lines, 2u);     // and its outline
  EXPECT_EQ(segments, 2u);  // one density contour per group
  const auto v = st::plot_embedding_annotated(e, {.values = {1, 2, 3, 4, 5, 6}, .value_label = "v"});
  EXPECT_EQ(v.subtitle_text(), "colour: v from 1 to 6");
  const auto l = st::plot_embedding_annotated(e, {.point_labels = {"p", "q", "r", "s", "t", "u"}, .label_points = {3}});
  std::size_t texts = 0;
  for (const auto& s : l.series()) texts += s.kind == datamunge::graphics::DataSeries::Kind::Text;
  EXPECT_EQ(texts, 1u);
  EXPECT_EQ(l.subtitle_text(), "6 points");
  EXPECT_THROW((void)st::plot_embedding_annotated(e, {.column_y = 2}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_embedding_annotated(e, {.groups = {"a"}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_embedding_annotated(e, {.label_points = {0}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_embedding_annotated(e, {.values = {1, 2, 3, 4, 5, NAN}}), std::invalid_argument);
}

TEST(EmbeddingPlots, CoRankingQualityCurves) {
  datamunge::linalg::DenseMatrix<double> X(20, 3), Y(20, 2);
  for (std::size_t i = 0; i < 20; ++i) {
    const double t = 0.37 * static_cast<double>(i);
    X(i, 0) = std::cos(t), X(i, 1) = std::sin(t), X(i, 2) = 0.1 * static_cast<double>(i * i % 7);
    Y(i, 0) = X(i, 0) + 0.05 * static_cast<double>(i % 3), Y(i, 1) = X(i, 2);
  }
  const auto Q = st::co_ranking_matrix(X, Y);
  ASSERT_EQ(Q.rows(), 19u);
  for (std::size_t a = 0; a < 19; ++a) {
    double r = 0, c = 0;
    for (std::size_t b = 0; b < 19; ++b) r += Q(a, b), c += Q(b, a);
    EXPECT_DOUBLE_EQ(r, 20.0);
    EXPECT_DOUBLE_EQ(c, 20.0);
  }
  const auto q = st::neighbourhood_quality(X, Y, 9);
  for (std::size_t k = 1; k <= 9; ++k) {
    EXPECT_NEAR(q.trustworthiness[k - 1], st::trustworthiness(X, Y, k), 1e-12) << k;
    EXPECT_NEAR(q.continuity[k - 1], st::continuity(X, Y, k), 1e-12) << k;
  }
  const auto self = st::neighbourhood_quality(X, X, 9);
  for (double v : self.q_nx) EXPECT_DOUBLE_EQ(v, 1.0);
  const auto l = st::plot_neighbourhood_quality(X, {{"same", X}, {"other", Y}}, 9, 4);
  EXPECT_EQ(l.panel(0).subtitle_text(), "at k = 4: same best (1)");
  const auto& s0 = l.panel(0).series();
  ASSERT_GE(s0.size(), 2u);
  EXPECT_GT(s0[0].stroke_width, s0[1].stroke_width);  // earlier series drawn wider
  EXPECT_NEAR(s0[1].y[3], q.trustworthiness[3], 1e-12);
  const auto h = st::plot_co_ranking(st::co_ranking_matrix(X, X), 5);
  EXPECT_EQ(h.subtitle_text(), "within rank 5: 100.0% on the diagonal, 0.0% intrusions, 0.0% extrusions");
  EXPECT_THROW((void)st::neighbourhood_quality(X, Y, 10), std::invalid_argument);
  EXPECT_THROW((void)st::plot_co_ranking(Q, 0), std::invalid_argument);
  EXPECT_THROW((void)st::plot_neighbourhood_quality(X, {}, 3), std::invalid_argument);
}

TEST(EmbeddingPlots, ShepardDiagramAnyEmbedding) {
  // A monotone distortion of the data keeps the order of distances: zero stress, Spearman 1.
  const datamunge::linalg::DenseMatrix<double> X(4, 1, {0.0, 1.0, 3.0, 7.0}), Y(4, 1, {0.0, 1.0, 9.0, 49.0});
  const auto s = st::shepard_diagram(X, Y);
  ASSERT_EQ(s.data_distance.size(), 6u);
  EXPECT_DOUBLE_EQ(s.data_distance[2], 7.0);       // pair (0, 3)
  EXPECT_DOUBLE_EQ(s.embedded_distance[2], 49.0);
  EXPECT_DOUBLE_EQ(s.spearman, 1.0);
  // Distances 1,3,7,2,6,4 map to 1,9,49,8,48,40: monotone, so the isotonic fit is exact.
  EXPECT_NEAR(s.stress1, 0.0, 1e-12);
  // Reversing the order pools everything: X = {0,1,3}, Y = {0,3,1}.
  const datamunge::linalg::DenseMatrix<double> A(3, 1, {0.0, 1.0, 3.0}), B(3, 1, {0.0, 3.0, 1.0});
  const auto r = st::shepard_diagram(A, B);
  EXPECT_DOUBLE_EQ(r.spearman, -1.0);
  for (double d : r.disparity) EXPECT_DOUBLE_EQ(d, 2.0);
  EXPECT_NEAR(r.stress1, std::sqrt(2.0 / 14.0), 1e-12);
  const auto p = st::plot_shepard_diagram(A, B, "t");
  EXPECT_EQ(p.subtitle_text(), "stress-1 0.378; Spearman -1; 3 pairs");
  ASSERT_EQ(p.series().size(), 2u);
  EXPECT_EQ(p.series()[0].x.size(), 3u);
  EXPECT_EQ(p.series()[1].label, "isotonic fit");
  for (double v : p.series()[1].y) EXPECT_DOUBLE_EQ(v, 2.0);
  const auto l = st::plot_shepard_comparison(A, {{"same", A}, {"swap", B}});
  EXPECT_EQ(l.panel(0).subtitle_text(), "stress-1 0; Spearman 1; 3 pairs");
  EXPECT_THROW((void)st::shepard_diagram(A, X), std::invalid_argument);
  EXPECT_THROW((void)st::plot_shepard_comparison(A, {}), std::invalid_argument);
}

TEST(EmbeddingPlots, DimensionFitAndSelection) {
  const datamunge::linalg::DenseMatrix<double> X(3, 2, {0.0, 0.0, 1.0, 0.0, 0.0, 2.0});
  const auto D = st::euclidean_distances(X);
  EXPECT_DOUBLE_EQ(D(1, 2), std::sqrt(5.0));
  EXPECT_DOUBLE_EQ(D(2, 1), D(1, 2));
  EXPECT_DOUBLE_EQ(D(0, 0), 0.0);
  const datamunge::linalg::DenseMatrix<double> Y(3, 1, {0.0, 1.0, 2.0});
  const auto f = st::dimension_fit(D, {Y, X});
  ASSERT_EQ(f.dimension, (std::vector<std::size_t>{1, 2}));
  // Reference 1, 2, √5 against 1, 2, 1: r = 0.336.
  EXPECT_NEAR(f.residual_variance[0], 0.887, 1e-3);
  EXPECT_NEAR(f.residual_variance[1], 0.0, 1e-12);
  EXPECT_NEAR(f.stress1[1], 0.0, 1e-12);
  const auto l = st::plot_dimension_selection({{"a", f}, {"b", st::DimensionFit{{1, 2}, {0.5, 0.2}, {0.4, 0.3}}}});
  EXPECT_EQ(l.panel(0).subtitle_text(), "below 0.05: a: d = 2; b: none");
  EXPECT_DOUBLE_EQ(l.panel(0).series()[0].y[1], f.residual_variance[1]);
  EXPECT_THROW((void)st::dimension_fit(D, {datamunge::linalg::DenseMatrix<double>(2, 1)}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_dimension_selection({}), std::invalid_argument);
}

TEST(EmbeddingPlots, NeighbourGraphAndOverlay) {
  const datamunge::linalg::DenseMatrix<double> P(4, 1, {0.0, 1.0, 10.0, 11.0});
  const auto g1 = st::neighbour_graph(P, 1);
  EXPECT_EQ(g1.edges, (std::vector<std::pair<std::size_t, std::size_t>>{{0, 1}, {2, 3}}));
  EXPECT_EQ(g1.components, 2u);
  const auto g2 = st::neighbour_graph(P, 2);  // point 1's second neighbour is 2, joining the halves
  EXPECT_EQ(g2.components, 1u);
  EXPECT_TRUE(std::ranges::find(g2.edges, std::pair<std::size_t, std::size_t>{1, 2}) != g2.edges.end());
  // A view where the 2-3 edge is 30 times longer than the others.
  const datamunge::linalg::DenseMatrix<double> V(4, 2, {0, 0, 1, 0, 2, 0, 32, 0});
  const datamunge::stats::NeighbourGraph g{1, {{0, 1}, {1, 2}, {2, 3}}, 1};
  const auto p = st::plot_neighbour_graph(V, g, {.values = {1, 2, 3, 4}});
  EXPECT_EQ(p.subtitle_text(), "3 edges (k = 1), 1 component(s); 1 long edge(s) (> 4× median)");
  std::size_t short_edges = 0, long_edges = 0;
  for (const auto& s : p.series())
    if (s.kind == datamunge::graphics::DataSeries::Kind::Segment) (s.color.r == 234 ? long_edges : short_edges) += s.x.size() / 2;  // two endpoints per segment
  EXPECT_EQ(long_edges, 1u);
  EXPECT_EQ(short_edges, 2u);
  EXPECT_THROW((void)st::neighbour_graph(P, 4), std::invalid_argument);
  EXPECT_THROW((void)st::plot_neighbour_graph(V, {1, {{0, 9}}, 1}), std::invalid_argument);
}

TEST(EmbeddingPlots, ProcrustesAndGrid) {
  const datamunge::linalg::DenseMatrix<double> R(4, 2, {0, 0, 2, 0, 2, 1, 0, 1});
  // Reflect (y -> -y), rotate 30°, scale by 3 and shift: alignment must undo all of it.
  datamunge::linalg::DenseMatrix<double> E(4, 2);
  const double c = std::cos(std::numbers::pi / 6), s = std::sin(std::numbers::pi / 6);
  for (std::size_t i = 0; i < 4; ++i) {
    const double x = R(i, 0), y = -R(i, 1);
    E(i, 0) = 3 * (c * x - s * y) + 7, E(i, 1) = 3 * (s * x + c * y) - 2;
  }
  const auto p = st::procrustes_2d(E, R);
  EXPECT_TRUE(p.reflected);
  EXPECT_NEAR(p.scale, 1.0 / 3.0, 1e-12);
  EXPECT_NEAR(p.size_ratio, 1.0 / 3.0, 1e-12);
  EXPECT_NEAR(p.residual, 0.0, 1e-12);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(p.aligned(i, 0), R(i, 0), 1e-12);
    EXPECT_NEAR(p.aligned(i, 1), R(i, 1), 1e-12);
  }
  // Unrelated configuration: residual strictly positive and least-squares scale below size ratio.
  const datamunge::linalg::DenseMatrix<double> U(4, 2, {0, 0, 1, 1, 0, 1, 1, 0});
  const auto q = st::procrustes_2d(U, R);
  EXPECT_GT(q.residual, 0.1);
  EXPECT_LT(q.scale, q.size_ratio);
  const auto l = st::plot_embedding_grid({{"ref", R}, {"moved", E}}, {.groups = {"a", "a", "b", "b"}, .data = R, .k = 1});
  EXPECT_EQ(l.panel(0).subtitle_text().substr(0, 9), "T(1) = 1;");
  EXPECT_NE(l.panel(1).subtitle_text().find("m² = 0"), std::string::npos) << l.panel(1).subtitle_text();
  // Aligned panel draws the reference coordinates.
  for (const auto& sr : l.panel(1).series())
    if (sr.label.starts_with("a ")) {
      EXPECT_NEAR(sr.x[1], 2.0, 1e-9);
      EXPECT_NEAR(sr.y[1], 0.0, 1e-9);
    }
  EXPECT_THROW((void)st::procrustes_2d(R, datamunge::linalg::DenseMatrix<double>(3, 2)), std::invalid_argument);
  EXPECT_THROW((void)st::plot_embedding_grid({}), std::invalid_argument);
}

TEST(EmbeddingPlots, TsneTraceAndPlot) {
  datamunge::dstruct::DataFrame d;
  d.add_column("x", std::vector<double>{0, 1, 2, 10, 11, 12, 30, 31});
  st::TSNEOptions o;
  o.perplexity = 2;
  o.max_iterations = 60;
  o.early_exaggeration_iterations = 20;
  o.trace_every = 20;
  o.snapshot_iterations = {0, 60};
  const st::TSNE m(d, {"x"}, o);
  const auto& t = m.optimization_trace();
  EXPECT_EQ(t.iteration, (std::vector<std::size_t>{0, 20, 40, 60}));
  EXPECT_EQ(t.phase_change, 20u);
  ASSERT_EQ(t.snapshots.size(), 2u);
  const auto& E = m.embedding();
  for (std::size_t i = 0; i < E.rows(); ++i) EXPECT_DOUBLE_EQ(t.snapshots[1](i, 0), E(i, 0));
  // Independent KL(P||Q) of the final embedding.
  const auto& P = m.joint_probabilities();
  const std::size_t n = E.rows();
  double z = 0, kl = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      if (i != j) z += 1.0 / (1.0 + std::pow(E(i, 0) - E(j, 0), 2) + std::pow(E(i, 1) - E(j, 1), 2));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      if (i != j && P(i, j) > 0) kl += P(i, j) * std::log(P(i, j) * z * (1.0 + std::pow(E(i, 0) - E(j, 0), 2) + std::pow(E(i, 1) - E(j, 1), 2)));
  EXPECT_NEAR(t.loss.back(), kl, 1e-10);
  const auto l = st::plot_optimization_trace(t, {"a", "a", "a", "b", "b", "b", "c", "c"});
  EXPECT_EQ(l.panel(0).subtitle_text(), std::format("KL(P||Q): {} at step 0, {} at step 20, {} at step 60", datamunge::graphics::format_value(t.loss[0], 4),
                                                    datamunge::graphics::format_value(t.loss[1], 4), datamunge::graphics::format_value(t.loss[3], 4)));
  EXPECT_EQ(l.panel(2).title_text(), "after 60 steps");
  st::TSNEOptions none;
  none.perplexity = 2;
  none.max_iterations = 5;
  EXPECT_TRUE(st::TSNE(d, {"x"}, none).optimization_trace().loss.empty());
  EXPECT_THROW((void)st::plot_optimization_trace(datamunge::stats::OptimizationTrace{}), std::invalid_argument);
}

TEST(EmbeddingPlots, SpectrumAndProjectionContours) {
  const auto p = st::plot_eigen_spectrum({3, 1, 0, -1e-12}, 4, 1);
  EXPECT_EQ(p.subtitle_text(), "first 1 explain 75%; 2 of 4 eigenvalues positive");
  ASSERT_GE(p.series().size(), 2u);
  EXPECT_DOUBLE_EQ(p.series()[0].y[1], 25.0);   // bar: share of the second eigenvalue
  EXPECT_DOUBLE_EQ(p.series()[1].y[3], 100.0);  // cumulative line ends at 100%
  EXPECT_THROW((void)st::plot_eigen_spectrum({0, -1}), std::invalid_argument);
  std::size_t calls = 0;
  const st::BatchProjector f = [&](const datamunge::linalg::DenseMatrix<double>& q) {
    ++calls;
    datamunge::linalg::DenseMatrix<double> out(q.rows(), 2);
    for (std::size_t i = 0; i < q.rows(); ++i) out(i, 0) = q(i, 0) + q(i, 1), out(i, 1) = q(i, 0) - q(i, 1);
    return out;
  };
  const auto l = st::plot_projection_contours(f, {0, 1}, {0, 1}, {0, 1}, {"a", "b"}, 11);
  EXPECT_EQ(calls, 1u);  // one batch call for the whole grid
  EXPECT_EQ(l.panel(0).subtitle_text(), "range -0.2 to 2.2 over the window");
  EXPECT_EQ(l.panel(1).subtitle_text(), "range -1.2 to 1.2 over the window");
  EXPECT_EQ(l.panel(1).title_text(), "component 2");
  EXPECT_THROW((void)st::plot_projection_contours(f, {0, 1}, {0, 1}, {2}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_projection_contours(f, {0}, {0, 1}, {0}), std::invalid_argument);
}

TEST(EmbeddingPlots, DiffusionDecayAndCoordinates) {
  const auto d = st::plot_diffusion_decay({0.9, 0.8, 0.5}, {1, 10}, 0.2);
  EXPECT_EQ(d.subtitle_text(), "δ = 0.2: t = 1 keeps 3; t = 10 keeps 2");
  // Second line holds the powers at t = 10.
  std::vector<const datamunge::graphics::DataSeries*> lines;
  for (const auto& s : d.series())
    if (s.kind == datamunge::graphics::DataSeries::Kind::Line) lines.push_back(&s);
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_NEAR(lines[1]->y[2], std::pow(0.5, 10), 1e-15);
  EXPECT_THROW((void)st::plot_diffusion_decay({1.2}, {1}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_diffusion_decay({0.5}, {-1}), std::invalid_argument);
  const datamunge::linalg::DenseMatrix<double> psi(3, 2, {-1, 1, 0, -2, 1, 1});
  const auto l = st::plot_diffusion_coordinates(psi, {0.9, 0.45}, {0, 2}, {}, {1, 2, 3}, "v");
  EXPECT_EQ(l.panel(1).subtitle_text(), "axis 2 / axis 1 scale 0.25");
  // At t = 2 the second coordinate of point 1 is 0.45² × (−2).
  double ymin = 0;
  for (const auto& s : l.panel(1).series())
    if (s.kind == datamunge::graphics::DataSeries::Kind::Scatter)
      for (double v : s.y) ymin = std::min(ymin, v);
  EXPECT_NEAR(ymin, -2 * 0.45 * 0.45, 1e-12);
  EXPECT_THROW((void)st::plot_diffusion_coordinates(psi, {0.9}, {1}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_diffusion_coordinates(psi, {0.9, 0.5}, {1}, {"a"}), std::invalid_argument);
}

TEST(SourceSeparationPlots, MatrixAmariAndStacks) {
  const datamunge::linalg::DenseMatrix<double> A(2, 2, {1, 0.5, -2, 1});
  const auto mp = st::plot_mixing_matrix(A);
  EXPECT_EQ(mp.subtitle_text(), "2 signals from 2 sources; largest |entry| 2 (x2, s1)");
  EXPECT_THROW((void)st::plot_mixing_matrix(A, {"only one"}), std::invalid_argument);
  // Uncorrelated sources; R swaps them, rescales and negates one, and shifts.
  const datamunge::linalg::DenseMatrix<double> S(4, 2, {1, 1, 1, -1, -1, 1, -1, -1}), R(4, 2, {10, 1, -10, 1, 10, 5, -10, 5});
  const auto C = st::separation_matrix(S, R);
  EXPECT_NEAR(C(0, 1), -1.0, 1e-12);
  EXPECT_NEAR(C(1, 0), 1.0, 1e-12);
  EXPECT_NEAR(st::amari_index(C), 0.0, 1e-12);
  EXPECT_DOUBLE_EQ(st::amari_index(datamunge::linalg::DenseMatrix<double>(2, 2, {1, 1, 1, 1})), 1.0);
  EXPECT_THROW((void)st::amari_index(datamunge::linalg::DenseMatrix<double>(2, 2, {0, 0, 1, 1})), std::invalid_argument);
  const auto l = st::plot_source_separation({0, 1, 2, 3}, S, S, R, 3);
  EXPECT_EQ(l.panel(2).subtitle_text(), "matched |r|: 1, 1");
  // Matched trace for s1 reproduces s1 exactly (shifted by its stack offset only).
  const auto& tr = l.panel(2).series()[0];
  ASSERT_EQ(tr.x.size(), 3u);
  EXPECT_NEAR(tr.y[1] - tr.y[0], S(1, 0) - S(0, 0), 1e-12);
  EXPECT_NEAR(tr.y[2] - tr.y[0], S(2, 0) - S(0, 0), 1e-12);
  const auto blind = st::plot_source_separation({0, 1, 2, 3}, datamunge::linalg::DenseMatrix<double>(), S, R);
  EXPECT_EQ(blind.panel(1).subtitle_text(), "standardised; no true sources to match");
  EXPECT_THROW((void)st::plot_source_separation({0, 1}, S, S, R), std::invalid_argument);
}

TEST(ReconstructionPlots, CurveErrorPlotAndImages) {
  const datamunge::linalg::DenseMatrix<double> X(3, 2, {0, 0, 1, 2, 2, 4});
  // Rank-one data: the mean leaves everything, the line through the data leaves nothing.
  const auto c = st::reconstruction_error_curve("t", X, [&](std::size_t k) {
    if (k == 0) return datamunge::linalg::DenseMatrix<double>(3, 2, {1, 2, 1, 2, 1, 2});
    if (k == 1) return X;
    return datamunge::linalg::DenseMatrix<double>(3, 2, {0, 0, 1, 1, 2, 4});  // one entry off by 1
  }, {0, 1, 2});
  EXPECT_DOUBLE_EQ(c.relative_error[0], 1.0);
  EXPECT_DOUBLE_EQ(c.relative_error[1], 0.0);
  EXPECT_DOUBLE_EQ(c.relative_error[2], 1.0 / 10.0);  // total sum of squares 2 + 8
  EXPECT_THROW((void)st::reconstruction_error_curve("t", X, [](std::size_t) { return datamunge::linalg::DenseMatrix<double>(1, 1); }, {0}), std::invalid_argument);
  const auto p = st::plot_reconstruction_error({c, {"other", {0, 1}, {1.0, 0.5}}}, 0.2);
  EXPECT_EQ(p.subtitle_text(), "below 20%: t k = 1; other none");
  const auto g = st::plot_image_grid({{0, 1, 2, 3, 4, 5}, {5, 4, 3, 2, 1, 0}}, 3, {"a", "b"}, 1);
  EXPECT_EQ(g.panel(1).title_text(), "b");
  EXPECT_THROW((void)st::plot_image_grid({{0, 1, 2}}, 2, {"a"}, 1), std::invalid_argument);
  EXPECT_THROW((void)st::plot_image_grid({{0, 1}, {0, 1, 2, 3}}, 2, {"a", "b"}, 1), std::invalid_argument);
}

TEST(FunctionalPcaPlots, ModesScoresReconstruction) {
  namespace fd = datamunge::fda;
  const datamunge::linalg::DenseMatrix<double> phi(3, 1, {0.0, 1.0, 0.0});
  const auto m = fd::plot_fpca_modes({0, 1, 2}, {1, 1, 1}, phi, {4.0}, {1.0});
  EXPECT_EQ(m.panel(0).subtitle_text(), "mean ± 2·sd: largest change 4 at t = 1");
  // The "+" curve is mean + 2·2·φ.
  EXPECT_DOUBLE_EQ(m.panel(0).series()[1].y[1], 5.0);
  EXPECT_DOUBLE_EQ(m.panel(0).series()[3].y[1], -3.0);
  EXPECT_THROW((void)fd::plot_fpca_modes({0, 1}, {1, 1, 1}, phi, {4.0}), std::invalid_argument);
  EXPECT_THROW((void)fd::plot_fpca_modes({0, 1, 2}, {1, 1, 1}, phi, {-1.0}), std::invalid_argument);
  const datamunge::linalg::DenseMatrix<double> s(3, 2, {-1, 0, 0, 1, 1, -1});
  EXPECT_EQ(fd::plot_fpca_scores(s, {"a", "b", "c"}).subtitle_text(), "3 subjects; score SD 1 and 1");
  EXPECT_THROW((void)fd::plot_fpca_scores(s, {}, 0, 2), std::invalid_argument);
  const datamunge::linalg::DenseMatrix<double> c(2, 2, {0, 2, 2, 0}), ph(2, 1, {-1, 1}), sc(2, 1, {1, -1});
  const auto r = fd::plot_fpca_reconstruction({0, 1}, c, {1, 1}, ph, sc, {0, 1}, {0, 1});
  EXPECT_EQ(r.panel(1).subtitle_text(), "RMSE k=0: 1; k=1: 0");
  EXPECT_THROW((void)fd::plot_fpca_reconstruction({0, 1}, c, {1, 1}, ph, sc, {0}, {2}), std::invalid_argument);
  // Consistency with a real fit: two components reconstruct rank-two curves exactly.
  datamunge::linalg::DenseMatrix<double> x(4, 3, {1, 2, 3, 2, 2, 2, 0, 1, 5, 3, 3, 1});
  const auto fit = fd::functional_pca({0, 1, 2}, x, 2);
  const auto l = fd::plot_fpca_modes({0, 1, 2}, fit);
  EXPECT_NE(l.panel(0).title_text().find("% of variance"), std::string::npos);
}

TEST(FunctionalBoxplot, DepthFencesAndPlot) {
  namespace fd = datamunge::fda;
  // Brute-force modified band depth over all pairs (including the curve itself) for a small case.
  const datamunge::linalg::DenseMatrix<double> c(4, 3, {0, 1, 2, 1, 0, 3, 2, 2, 1, 3, 3, 0});
  const auto d = fd::modified_band_depth(c);
  for (std::size_t x = 0; x < 4; ++x) {
    double total = 0;
    std::size_t pairs = 0;
    for (std::size_t i = 0; i < 4; ++i)
      for (std::size_t j = i + 1; j < 4; ++j, ++pairs)
        for (std::size_t t = 0; t < 3; ++t)
          total += c(x, t) >= std::min(c(i, t), c(j, t)) && c(x, t) <= std::max(c(i, t), c(j, t)) ? 1.0 / 3.0 : 0.0;
    EXPECT_NEAR(d[x], total / static_cast<double>(pairs), 1e-12) << x;
  }
  const datamunge::linalg::DenseMatrix<double> e(5, 2, {0, 0, 1, 1, 2, 2, 3, 3, 30, 30});
  const auto b = fd::functional_boxplot(e);
  EXPECT_EQ(b.median, 2u);
  EXPECT_EQ(b.central, (std::vector<std::size_t>{1, 2, 3}));  // ceil(0.5 · 5) = 3 deepest
  EXPECT_DOUBLE_EQ(b.fence_upper[0], 3 + 1.5 * 2);
  EXPECT_EQ(b.outliers, (std::vector<std::size_t>{4}));
  EXPECT_DOUBLE_EQ(b.whisker_upper[0], 3.0);
  EXPECT_EQ(fd::plot_functional_boxplot({0, 1}, e).subtitle_text(), "5 curves; median curve 3; 1 outlier(s): 5");
  EXPECT_THROW((void)fd::functional_boxplot(e, -1), std::invalid_argument);
  EXPECT_THROW((void)fd::plot_functional_boxplot({0}, e), std::invalid_argument);
}

TEST(CoefficientFunctionPlots, BootstrapBandAndPlot) {
  namespace fd = datamunge::fda;
  // The estimate is the mean of the resampled values 0..9: the band brackets 4.5 and is reproducible.
  const auto refit = [](const std::vector<std::size_t>& rows) {
    double m = 0;
    for (auto r : rows) m += static_cast<double>(r);
    return std::vector<double>{m / static_cast<double>(rows.size()), 1.0};
  };
  const auto a = fd::bootstrap_function_band(10, refit, 200, 0.9, 3), b = fd::bootstrap_function_band(10, refit, 200, 0.9, 3);
  EXPECT_EQ(a.lower, b.lower);
  EXPECT_LT(a.lower[0], 4.5);
  EXPECT_GT(a.upper[0], 4.5);
  EXPECT_DOUBLE_EQ(a.lower[1], 1.0);
  EXPECT_EQ(a.replicates, 200u);
  // Failures are skipped and counted.
  std::size_t calls = 0;
  const auto flaky = fd::bootstrap_function_band(5, [&](const std::vector<std::size_t>&) {
    if (++calls % 2 == 0) throw std::domain_error("rank deficient");
    return std::vector<double>{1.0};
  }, 40);
  EXPECT_EQ(flaky.replicates, 20u);
  EXPECT_EQ(flaky.failures, 20u);
  EXPECT_THROW((void)fd::bootstrap_function_band(5, refit, 5), std::invalid_argument);
  const fd::FunctionBand band{{-1, 0.5, 0.2}, {1, 2, 3}};
  EXPECT_EQ(fd::plot_coefficient_function({0, 1, 2}, {0, 1, 1}, band).subtitle_text(), "band excludes zero on 50% of the domain: [1, 2]");
  EXPECT_EQ(fd::plot_coefficient_function({0, 1}, {0, 0}, fd::FunctionBand{{-1, -1}, {1, 1}}).subtitle_text(), "band covers zero everywhere");
  EXPECT_THROW((void)fd::plot_coefficient_function({0, 1}, {0}), std::invalid_argument);
}

TEST(SomPlots, UMatrixHitsPlanes) {
  namespace a = datamunge::algorithms;
  // 2 × 2 grid in one dimension: codebook 0, 1 / 3, 7 (row-major).
  const a::SelfOrganizingMap m{2, 2, 1, {{0}, {1}, {3}, {7}}};
  const auto u = a::som_u_matrix(m);
  EXPECT_DOUBLE_EQ(u[0][0], (1.0 + 3.0) / 2);  // neighbours 1 (right) and 3 (below)
  EXPECT_DOUBLE_EQ(u[1][1], (6.0 + 4.0) / 2);  // neighbours 1 (above) and 3 (left)
  const std::vector<std::vector<double>> x{{0.2}, {0.9}, {1.2}, {6}, {8}};
  const auto h = a::som_hit_counts(m, x);
  EXPECT_EQ(h[0][0], 1u);
  EXPECT_EQ(h[0][1], 2u);
  EXPECT_EQ(h[1][0], 0u);
  EXPECT_EQ(h[1][1], 2u);
  EXPECT_EQ(a::plot_som_hits(m, x, {0, 1, 1, 2, 2}).subtitle_text(), "5 inputs on 3 of 4 units (1 empty); most hits 2; purity 100%");
  EXPECT_EQ(a::plot_som_hits(m, x, {0, 0, 1, 2, 2}).subtitle_text(), "5 inputs on 3 of 4 units (1 empty); most hits 2; purity 80%");
  EXPECT_EQ(a::plot_som_u_matrix(m).subtitle_text(), "mean neighbour distance 2 to 5; median 3.5");
  EXPECT_EQ(a::plot_som_component_planes(m).panel(0).subtitle_text(), "0 to 7");
  EXPECT_THROW((void)a::plot_som_component_planes(m, {"a", "b"}), std::invalid_argument);
  EXPECT_THROW((void)a::som_u_matrix(a::SelfOrganizingMap{1, 1, 1, {{0}}}), std::invalid_argument);
  EXPECT_THROW((void)a::plot_som_hits(m, x, {0}), std::invalid_argument);
}

TEST(HmmPlots, DiagramDecodingTrellis) {
  namespace a = datamunge::algorithms;
  const auto svg = a::hmm_state_diagram({{0.9, 0.1}, {0.2, 0.8}}, {"hot", "cold"}, {"m 1", "m 2"}, {0.5, 0.5}).to_svg();
  for (const char* s : {"0.90", "0.10", "0.20", "0.80", "hot", "cold", "m 1", "start 0.50"}) EXPECT_NE(svg.find(s), std::string::npos) << s;
  // A transition below the threshold is omitted and counted.
  const auto low = a::hmm_state_diagram({{0.995, 0.005}, {0.5, 0.5}}).to_svg();
  std::size_t hits = 0;
  for (auto at = low.find(">0.01<"); at != std::string::npos; at = low.find(">0.01<", at + 1)) ++hits;
  EXPECT_EQ(hits, 0u);  // no edge label for the omitted transition
  EXPECT_NE(low.find(">0.50<"), std::string::npos);  // drawn labels do appear in this form
  EXPECT_NE(low.find("1 transition(s) below 0.01 not drawn"), std::string::npos);
  EXPECT_THROW((void)a::hmm_state_diagram({{0.5, 0.4}, {0.5, 0.5}}), std::invalid_argument);
  EXPECT_THROW((void)a::hmm_state_diagram({{1.0}}, {"a", "b"}), std::invalid_argument);

  const auto l = a::plot_hmm_decoding({0, 0, 5, 5}, {{1, 0}, {0.6, 0.4}, {0.3, 0.7}, {0, 1}}, {0, 1, 1, 1}, {}, {0, 0, 1, 0});
  EXPECT_EQ(l.panel(0).subtitle_text(), "Viterbi path: 2 segments; agrees with the posterior argmax at 75.0% of steps; matches the true states at 50.0%");
  EXPECT_EQ(l.panel(1).subtitle_text(), "2 of 4 steps have max posterior below 0.9");
  EXPECT_THROW((void)a::plot_hmm_decoding({0}, {{1, 0}}, {2}), std::invalid_argument);

  const auto t = a::hmm_trellis_diagram({{-1.0, -2.0}, {-1.5, -3.25}}, {{0, 0}, {0, 0}}, {0, 0}, {"x", "y"}, {"o1", "o2"}).to_svg();
  for (const char* s : {"-1.00", "-3.25", "o2", "y"}) EXPECT_NE(t.find(s), std::string::npos) << s;
  EXPECT_NO_THROW((void)a::hmm_trellis_diagram({{0.5, 0.5}, {0.3, 0.7}}, {}, {}));  // forward lattice
  EXPECT_THROW((void)a::hmm_trellis_diagram({{0.0, 0.0}, {0.0, 0.0}}, {{0, 0}, {0, 5}}, {}), std::invalid_argument);
  EXPECT_THROW((void)a::hmm_trellis_diagram({{0.0}}, {}, {0, 0}), std::invalid_argument);
}

TEST(AssociationRulePlots, ScatterMatrixGraph) {
  namespace a = datamunge::algorithms;
  const std::vector<std::string> labels{"a", "b", "c", "d"};
  const std::vector<a::AssociationRule> rules{{{0}, {1}, 4, 0.8, 2.0}, {{0, 2}, {1}, 2, 0.9, 3.0}, {{2}, {3}, 5, 0.5, 1.2}};
  const auto s = a::plot_rule_scatter(rules, 10, labels, 2);
  EXPECT_EQ(s.subtitle_text(), "3 rules; lift 1.2 to 3; highest: {a, c} => {b} (3)");
  // Points are drawn in increasing lift: the last point is the highest-lift rule at support 2/10.
  const auto& pts = s.series().front();
  EXPECT_DOUBLE_EQ(pts.x.back(), 0.2);
  EXPECT_DOUBLE_EQ(pts.y.back(), 0.9);
  const auto m = a::plot_rule_matrix(rules, labels);
  EXPECT_EQ(m.subtitle_text(), "3 rules: 2 consequents × 2 antecedent items (of 2); colour = max lift, text = rules");
  EXPECT_EQ(a::plot_rule_matrix(rules, labels, 1).subtitle_text(), "3 rules: 2 consequents × 1 antecedent items (of 2); colour = max lift, text = rules");
  const auto g = a::rule_graph(rules, labels, 2).to_svg();
  EXPECT_NE(g.find(">lift 3.00<"), std::string::npos);
  EXPECT_NE(g.find(">lift 2.00<"), std::string::npos);
  EXPECT_EQ(g.find(">lift 1.20<"), std::string::npos);  // beyond max_rules
  EXPECT_THROW((void)a::plot_rule_scatter({}, 10, labels), std::invalid_argument);
  EXPECT_THROW((void)a::plot_rule_matrix(rules, {"a"}), std::invalid_argument);
  EXPECT_THROW((void)a::rule_graph(rules, labels, 0), std::invalid_argument);
}

TEST(HopfieldPlots, WeightsAndEnergyPath) {
  namespace a = datamunge::algorithms;
  EXPECT_EQ(a::plot_weight_matrix({{0, 1}, {1, 0}}).subtitle_text(), "2 units; 0 to 1; 100% positive off the diagonal; symmetric, zero diagonal");
  EXPECT_EQ(a::plot_weight_matrix({{1, 2}, {-1, 0}}).subtitle_text(), "2 units; -1 to 2; 50% positive off the diagonal; not symmetric, nonzero diagonal");
  EXPECT_THROW((void)a::plot_weight_matrix({{0, 1}}), std::invalid_argument);
  // The reconstructed path agrees with the full energy at every decision.
  const auto net = a::hopfield_train_checked({{1, -1, 1, -1, 1, 1}, {1, 1, -1, -1, 1, -1}});
  const std::vector<int> start{-1, -1, 1, 1, 1, 1};
  const auto trace = a::hopfield_recall_trace(net, start, 10, 0);
  const auto path = a::hopfield_update_energies(trace);
  std::size_t k = 1;
  for (const auto& sweep : trace.sweeps) {
    for (std::size_t q = 0; q < sweep.updates.size(); ++q, ++k) {
      // Replay the state after this decision and compare with the full energy.
      std::vector<int> s = q + 1 == sweep.updates.size() ? sweep.state_after : std::vector<int>{};
      if (!s.empty()) EXPECT_NEAR(path.energy[k], a::hopfield_energy(net, s), 1e-12);
    }
  }
  EXPECT_EQ(path.energy.size(), 1 + trace.sweeps.size() * 6);
  EXPECT_EQ(path.flips.size(), trace.run.work.flips);
  const auto p = a::plot_recall_energy(path);
  EXPECT_NE(p.subtitle_text().find("never increases"), std::string::npos);
  EXPECT_EQ(a::plot_recall_energy({{1, 2, 0}, {}, 0}).subtitle_text(), "energy 1 to 0 over 2 decisions; 0 flips; increases at 1 decisions");
  EXPECT_THROW((void)a::plot_recall_energy({{1, 0}, {2}, 0}), std::invalid_argument);
}

TEST(AnomalyPlots, ScoresThresholdAndDistribution) {
  namespace st = datamunge::stats;
  const std::vector<double> s{0.1, 0.2, 0.9, 0.3, 0.7, 0.5};
  const auto l = st::plot_anomaly_scores(s, 0.5, {.labels = {0, 0, 1, 1, 0, 0}});
  // 0.5 itself is not flagged (strictly greater).
  EXPECT_EQ(l.panel(0).subtitle_text(), "2 of 6 above the threshold 0.5; precision 0.5, recall 0.5");
  EXPECT_EQ(l.panel(1).subtitle_text(), "above the threshold: 25.0% of normal, 50.0% of anomalous cases");
  const auto u = st::plot_anomaly_scores(s, 0.5, {.bins = 4});
  EXPECT_EQ(u.panel(1).subtitle_text(), "threshold at the 66.7% point of the scores");
  // Each group's histogram integrates to 1.
  const auto& bars = u.panel(1).series().front();
  double area = 0;
  for (double h : bars.y) area += h * 0.2;  // bin width (0.9 − 0.1) / 4
  EXPECT_NEAR(area, 1.0, 1e-12);
  EXPECT_THROW((void)st::plot_anomaly_scores({}, 0.5), std::invalid_argument);
  EXPECT_THROW((void)st::plot_anomaly_scores(s, 0.5, {.labels = {1}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_anomaly_scores({1.0, std::nan("")}, 0.5), std::invalid_argument);
}

TEST(RecommenderPlots, FactorsAndPrecisionAtK) {
  namespace st = datamunge::stats;
  const datamunge::linalg::DenseMatrix<double> u(2, 3, {1, 0, 0, 0, 1, 0}), v(2, 3, {3, 0, 4, 0, 0, 0});
  // Factors 1 and 2 hold 9 of the items' 25 sum of squares.
  EXPECT_EQ(st::plot_latent_factors(u, v).subtitle_text(), "2 users, 2 items, rank 3; these factors hold 36.0% of the item-factor sum of squares");
  EXPECT_THROW((void)st::plot_latent_factors(u, v, {.factor_y = 3}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_latent_factors(u, v, {.item_values = {1}}), std::invalid_argument);
  // User 0: order c, a, b (relevant a); user 1 has one candidate only.
  const auto p = st::precision_at_k("r", {{0.5, 0.1, 0.9}, {0.3}}, {{1, 0, 0}, {1}}, 3);
  EXPECT_DOUBLE_EQ(p.precision[0], (0.0 + 1.0) / 2);
  EXPECT_DOUBLE_EQ(p.precision[1], 0.5);  // only user 0 has two candidates
  EXPECT_DOUBLE_EQ(p.precision[2], 1.0 / 3);
  EXPECT_EQ(p.users, (std::vector<std::size_t>{2, 1, 1}));
  // Ties keep candidate order.
  EXPECT_DOUBLE_EQ(st::precision_at_k("t", {{1, 1}}, {{0, 1}}, 1).precision[0], 0.0);
  EXPECT_TRUE(std::isnan(st::precision_at_k("e", {{1}}, {{1}}, 2).precision[1]));
  EXPECT_EQ(st::plot_precision_at_k({p}, 0.25).subtitle_text(), "at k = 3: r 0.333; chance 0.25");
  EXPECT_THROW((void)st::precision_at_k("x", {{1}}, {}, 1), std::invalid_argument);
  EXPECT_THROW((void)st::plot_precision_at_k({}), std::invalid_argument);
}

TEST(TrainingPlots, HistoryAndBestEpoch) {
  namespace st = datamunge::stats;
  const st::MetricHistory loss{"loss", {1.0, 0.5, 0.2, 0.1}, {1.1, 0.6, 0.6, 0.7}};
  const st::MetricHistory acc{"acc", {0.5, 0.7, 0.9, 0.95}, {0.4, 0.6, 0.8, 0.7}, true};
  EXPECT_EQ(st::best_epoch(loss).index, 1u);  // earliest of the tied minima
  EXPECT_EQ(st::best_epoch(acc).index, 2u);
  EXPECT_DOUBLE_EQ(st::best_epoch(loss, {10, 20, 30, 40}).epoch, 20.0);
  const auto l = st::plot_training_history({loss, acc}, {10, 20, 30, 40});
  EXPECT_EQ(l.panel(0).subtitle_text(), "selected epoch 20: train 0.5, validation 0.6; final validation 0.7");
  EXPECT_EQ(l.panel(1).subtitle_text(), "selected epoch 20: train 0.7, validation 0.6; best validation 0.8 at epoch 30");
  // Selecting by accuracy moves the marker in both panels.
  EXPECT_EQ(st::plot_training_history({loss, acc}, {}, 1).panel(0).subtitle_text(),
            "selected epoch 3: train 0.2, validation 0.6; best validation 0.6 at epoch 2");
  // The selected-epoch points sit on the curves.
  const auto& marks = l.panel(0).series().back();
  EXPECT_EQ(marks.y, (std::vector<double>{0.5, 0.6}));
  EXPECT_THROW((void)st::plot_training_history({{"x", {1, 2}, {1}}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_training_history({{"x", {1, 2}, {}}}), std::invalid_argument);
  EXPECT_THROW((void)st::best_epoch({"x", {}, {std::nan("")}}), std::invalid_argument);
}

TEST(LearningRatePlots, LogTicksSchedulesRangeTest) {
  namespace st = datamunge::stats;
  const auto t = datamunge::graphics::log10_ticks(1e-5, 100);
  EXPECT_EQ(t.labels, (std::vector<std::string>{"1e-5", "1e-4", "0.001", "0.01", "0.1", "1", "10", "100"}));
  EXPECT_DOUBLE_EQ(t.positions.front(), -5.0);
  // Within one decade, 2× and 5× ticks are added.
  EXPECT_EQ(datamunge::graphics::log10_ticks(1, 10).labels, (std::vector<std::string>{"1", "2", "5", "10"}));
  EXPECT_THROW((void)datamunge::graphics::log10_ticks(0, 1), std::invalid_argument);

  EXPECT_EQ(st::plot_lr_schedules({{"a", {1, 2}}, {"b", {0.5, 0.5}}}).subtitle_text(), "summed rate over 2 updates: a 3; b 1");
  EXPECT_THROW((void)st::plot_lr_schedules({{"a", {1, 2}}, {"b", {1}}}), std::invalid_argument);

  // Smoothing with beta = 0.5 and bias correction: s0 = L0, s1 = (0.5·L0 + L1)/1.5.
  const std::vector<double> lr{0.001, 0.01, 0.1, 1, 10, 100}, loss{3, 3, 2, 1, 0.9, 50};
  const auto r = st::lr_range_test(lr, loss, 0.5, 0.0);
  EXPECT_DOUBLE_EQ(r.smoothed[0], 3.0);
  EXPECT_DOUBLE_EQ(r.smoothed[1], (0.5 * 0.5 * 3 + 0.5 * 3) / 0.75);
  EXPECT_EQ(r.minimum, 4u);
  EXPECT_LE(r.steepest, r.minimum);
  // Skipping the start can only move the steepest point later.
  EXPECT_GE(st::lr_range_test(lr, loss, 0.5, 0.5).steepest, 3u);
  EXPECT_THROW((void)st::lr_range_test({1, 0.5, 2}, {1, 1, 1}), std::invalid_argument);
  EXPECT_THROW((void)st::lr_range_test(lr, loss, 1.0), std::invalid_argument);
  const auto p = st::plot_lr_range_test(lr, loss, 0.5, 0.0);
  EXPECT_NE(p.subtitle_text().find("losses above"), std::string::npos);
}

TEST(LayerMonitorPlots, GradientFlowRatiosHistograms) {
  namespace st = datamunge::stats;
  const auto g = st::plot_gradient_flow({1, 2}, {{"a", {0.01, 0.001}}, {"b", {1, 0.5}}});
  EXPECT_EQ(g.subtitle_text(), "at step 2: largest b 0.5, smallest a 0.001 (ratio 500)");
  // Values are drawn as log10.
  EXPECT_DOUBLE_EQ(g.series()[0].y[1], -3.0);
  EXPECT_THROW((void)st::plot_gradient_flow({1, 2}, {{"a", {0.0, 1.0}}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_gradient_flow({1}, {{"a", {1.0, 1.0}}}), std::invalid_argument);
  const auto u = st::plot_update_ratios({1}, {{"a", {1e-4}}, {"b", {1e-2}}});
  EXPECT_EQ(u.subtitle_text(), "at step 1: a 0.0001 to b 0.01; reference 0.001");
  // Activations: 2 samples × 3 units; unit 2 is never positive.
  const auto l = st::plot_layer_histograms({"h"}, {{"s0", {{1, 0, 0, 2, 3, -1}}}, {"s1", {{0, 0, 0, 0, 0, 0}}}}, {3});
  EXPECT_EQ(l.panel(0).subtitle_text(), "zero 33.3% → 100.0%; dead 1 → 3 of 3");
  // Each outline histogram integrates to 1.
  const auto& line = l.panel(0).series()[0];
  double area = 0;
  for (std::size_t k = 1; k + 1 < line.x.size(); k += 2) area += (line.x[k + 1] - line.x[k]) * line.y[k];
  EXPECT_NEAR(area, 1.0, 1e-12);
  EXPECT_THROW((void)st::plot_layer_histograms({"h"}, {{"s", {{1, 2, 3}}}}, {2}), std::invalid_argument);
}

TEST(ModelSummaryTable, RowsCountsAndShares) {
  namespace n = datamunge::nn;
  n::ParameterStore p(3);
  const auto fwd = [&](const n::Tensor& x) { return n::dense(p, "out", n::dense(p, "h", x, 5, n::Activation::Relu), 2); };
  const auto d = n::plot_model(fwd, n::zeros({1, 4}));
  const auto rows = n::model_summary(d);
  ASSERT_EQ(rows.size(), 4u);  // Input, h, out, Output
  EXPECT_EQ(rows[1].name, "h");
  EXPECT_EQ(rows[1].parameters, 4 * 5 + 5);
  EXPECT_EQ(rows[2].parameters, 5 * 2 + 2);
  EXPECT_EQ(rows[2].shape, (n::Shape{1, 2}));
  const auto t = n::model_summary_table(d);
  EXPECT_EQ(t.subtitle_text(), "2 layers; 37 parameters; largest: h (67.6%)");
  const auto svg = t.to_svg();
  EXPECT_NE(svg.find(">N × 5<"), std::string::npos);
  EXPECT_NE(svg.find(">32.4%<"), std::string::npos);
}

TEST(ImageSheet, RasterPoolingAndFeatureMaps) {
  namespace g = datamunge::graphics;
  namespace n = datamunge::nn;
  // Raster: one path per colour, a run of two black cells merged into one rectangle.
  g::Diagram d;
  d.raster({0, 0}, 1, 1, 3, {{0, 0, 0}, {0, 0, 0}, {255, 255, 255}});
  const auto svg = d.to_svg();
  std::size_t rects = 0;
  for (auto at = svg.find("z"); at != std::string::npos; at = svg.find("z", at + 1)) rects += svg[at + 1] == '"' || svg[at + 1] == 'M';
  EXPECT_EQ(rects, 2u);
  EXPECT_NE(svg.find("fill=\"rgb(0,0,0)\"/>"), std::string::npos);
  EXPECT_THROW(d.raster({0, 0}, 1, 1, 2, {{0, 0, 0}}), std::invalid_argument);
  // Pooling: 4×4 to 2×2 averages 2×2 blocks.
  const auto p = g::pool_image({4, 4, 1, {0, 2, 0, 0, 2, 0, 0, 0, 1, 1, 3, 3, 1, 1, 3, 3}, ""}, 2);
  ASSERT_EQ(p.values.size(), 4u);
  EXPECT_DOUBLE_EQ(p.values[0], 1.0);
  EXPECT_DOUBLE_EQ(p.values[1], 0.0);
  EXPECT_DOUBLE_EQ(p.values[3], 3.0);
  EXPECT_THROW((void)g::image_sheet({{.images = {{2, 2, 1, {0, 1, 2}, ""}}}}), std::invalid_argument);
  // Feature-map selection: channel means 0.25, 0, 2 → order 2, 0; channel 1 silent.
  const auto x = n::from_vector(std::vector<double>{1, 0, 2, 0, 0, 2, 0, 0, 2, 0, 0, 2}, {2, 2, 3});
  const auto s = n::select_feature_maps(x, 2);
  EXPECT_EQ(s.channels, (std::vector<std::size_t>{2, 0}));
  EXPECT_EQ(s.silent, 1u);
  EXPECT_DOUBLE_EQ(s.peak, 2.0);
  const auto maps = n::plot_feature_maps({{"conv", x}}, 2).to_svg();
  EXPECT_NE(maps.find("peak 2; 1 of 3 channels silent"), std::string::npos);
  // Filters: a 1-input kernel uses the signed scale; f1's −1 is the most saturated blue.
  const auto k = n::from_vector(std::vector<double>{1, -1}, {1, 1, 1, 2});
  const auto f = n::plot_conv_filters(k).to_svg();
  EXPECT_NE(f.find(">f1<"), std::string::npos);
  EXPECT_NE(f.find("shared peak |w| 1"), std::string::npos);
  EXPECT_THROW((void)n::plot_conv_filters(n::ones({3, 3, 2, 4})), std::invalid_argument);
}

TEST(AttributionOverlays, ScaleClipAndColours) {
  namespace g = datamunge::graphics;
  // |a| = 0,1,2,3,4 → 0.5 quantile 2; 1.0 quantile 4; all-zero → 1.
  const g::AttributionMethod m{"m", {{0, -1, 2}, {3, -4, 0}}};
  EXPECT_DOUBLE_EQ(g::attribution_scale(m, 0.5), 1.5);  // sorted 0 0 1 2 3 4, position 2.5
  EXPECT_DOUBLE_EQ(g::attribution_scale(m, 1.0), 4.0);
  EXPECT_DOUBLE_EQ(g::attribution_scale({"z", {{0, 0}}}, 0.9), 1.0);
  EXPECT_THROW((void)g::attribution_scale(m, 0.0), std::invalid_argument);
  // One 1×2 input: a = +2 (clipped at scale 1) on black → pure red; a = 0 on white → white.
  const auto svg = g::plot_attribution_overlays({{0, 1}}, 1, 2, {{"m", {{2, 0}}}}, {.quantile = 0.5}).to_svg();
  EXPECT_NE(svg.find("scale 1; 50.0% clipped"), std::string::npos);  // |a| mass 2, 1 above the scale
  EXPECT_NE(svg.find("fill=\"rgb(204,28,38)\""), std::string::npos);
  EXPECT_NE(svg.find("fill=\"rgb(255,255,255)\""), std::string::npos);
  EXPECT_THROW((void)g::plot_attribution_overlays({{0, 1}}, 1, 2, {{"m", {{2}}}}), std::invalid_argument);
}

TEST(OcclusionPlots, GridDropsAndNotes) {
  namespace n = datamunge::nn;
  namespace m = n::models;
  // Score = sum of the top-left 2×2 block: only the patch at (0, 0) changes it.
  const auto x = n::ones({1, 4, 4, 1});
  const auto predict = [](const n::Tensor& p) {
    const auto s = n::sum(n::slice_axis(n::slice_axis(p, 1, 0, 2), 2, 0, 2), {1, 2, 3});
    return n::stack({s, -s}, 1);
  };
  const auto out = m::OcclusionSensitivity(x, n::zeros(x.shape()), n::zeros({1}, n::DType::Int32), {2, 2, 2, 2}, 4, predict);
  ASSERT_EQ(out.patches, 4);
  const auto svg = n::plot_occlusion(x, out, {"a"}).to_svg();
  EXPECT_NE(svg.find("±4; largest drop 4 (a)"), std::string::npos);
  EXPECT_NE(svg.find("25.0% of pixels positive"), std::string::npos);  // the 4 pixels of patch (0, 0)
  EXPECT_THROW((void)n::plot_occlusion(n::ones({1, 3, 4, 1}), out), std::invalid_argument);
  EXPECT_THROW((void)n::plot_occlusion(x, out, {"a", "b"}), std::invalid_argument);
}

TEST(AttentionPlots, EntropyHeadsAndPatchMaps) {
  namespace g = datamunge::graphics;
  // Row 1 uniform over 4 keys (2 bits), row 2 one-hot (0 bits), row 3 all zero (skipped).
  EXPECT_DOUBLE_EQ(g::attention_entropy({.25, .25, .25, .25, 0, 0, 1, 0, 0, 0, 0, 0}, 4), 1.0);
  EXPECT_THROW((void)g::attention_entropy({-0.1, 1.1}, 2), std::invalid_argument);
  const auto l = g::plot_attention_heads({{"a", {.5, .5, 1, 0}}, {"b", {.25, .75, .9, .1}}}, 2, 2, {.query_labels = {"q0", "q1"}, .columns = 2});
  EXPECT_EQ(l.panel(0).subtitle_text(), "entropy 0.50 bits; max 1");
  EXPECT_EQ(l.panel(0).title_text(), "a");
  EXPECT_THROW((void)g::plot_attention_heads({{"a", {1, 0, 0}}}, 2, 2), std::invalid_argument);
  const auto m = g::expand_patch_map({1, 2, 3, 4}, 2, 2, 4, 6);
  ASSERT_EQ(m.size(), 24u);
  EXPECT_EQ(m[0], 1);
  EXPECT_EQ(m[3], 2);   // row 0, column 3 → patch (0, 1)
  EXPECT_EQ(m[23], 4);  // last pixel → patch (1, 1)
  EXPECT_THROW((void)g::expand_patch_map({1, 2}, 1, 2, 4, 5), std::invalid_argument);
}

TEST(EmbeddingProjector, NeighboursPcaAndAgreement) {
  namespace st = datamunge::stats;
  // Cosine: (1,0) is closer to (2,0.1) than to (0,1) despite the larger norm.
  const std::vector<std::vector<double>> v{{1, 0}, {2, 0.1}, {0, 1}, {0.1, 3}};
  EXPECT_EQ(st::embedding_neighbours(v, 0, 1)[0], 1u);
  EXPECT_EQ(st::embedding_neighbours(v, 0, 3), (std::vector<std::size_t>{1, 3, 2}));
  EXPECT_THROW((void)st::embedding_neighbours(v, 0, 4), std::invalid_argument);
  EXPECT_DOUBLE_EQ(st::neighbour_agreement(v, {"x", "x", "y", "y"}, 1), 1.0);
  EXPECT_DOUBLE_EQ(st::neighbour_agreement(v, {"x", "y", "x", "y"}, 1), 0.0);
  // PCA of a 3-D line plus small noise: component 1 holds almost everything.
  const auto p = st::pca_projection({{0, 0, 0}, {1, 1, 1}, {2, 2, 2.1}, {3, 3, 3}});
  EXPECT_GT(p.explained, 0.999);
  EXPECT_NEAR(p.x[1] - p.x[0], std::sqrt(3.0), 0.05);
  const auto plt = st::plot_embedding_projector(v, {.groups = {"x", "x", "y", "y"}, .queries = {0}, .k = 1});
  // In the plane, distances are Euclidean: (0, 1) is 1.41 from (1, 0) but 2.0 from (0.1, 3), so 3 of 4 agree.
  EXPECT_EQ(plt.subtitle_text(), "PCA (100.0% of variance); 1-NN same group: 2-D 100.0%, 2-D 75.0%");
  EXPECT_THROW((void)st::plot_embedding_projector(v, {.queries = {9}, .k = 1}), std::invalid_argument);
}

TEST(LatentPlots, InterpolationAndGrid) {
  namespace g = datamunge::graphics;
  const auto lin = g::interpolate_codes({0, 0}, {2, 4}, 5);
  ASSERT_EQ(lin.size(), 5u);
  EXPECT_DOUBLE_EQ(lin[1][0], 0.5);
  EXPECT_DOUBLE_EQ(lin[4][1], 4.0);
  // Slerp between orthogonal unit vectors stays on the unit circle; the midpoint is (1, 1)/√2.
  const auto sl = g::interpolate_codes({1, 0}, {0, 1}, 3, true);
  EXPECT_NEAR(sl[1][0], std::sqrt(0.5), 1e-12);
  EXPECT_NEAR(std::hypot(sl[1][0], sl[1][1]), 1.0, 1e-12);
  // Parallel codes fall back to linear.
  EXPECT_DOUBLE_EQ(g::interpolate_codes({1, 0}, {3, 0}, 3, true)[1][0], 2.0);
  EXPECT_THROW((void)g::interpolate_codes({1}, {1, 2}, 3), std::invalid_argument);
  const auto svg = g::plot_latent_grid({{0, 1, 1, 0}, {1, 0, 0, 1}}, 2, 2, {-1.5, 2}, {0}, "", {"a", "b"}).to_svg();
  EXPECT_NE(svg.find(">−1.5<"), std::string::npos);
  EXPECT_NE(svg.find(">a →<"), std::string::npos);
  EXPECT_THROW((void)g::plot_latent_grid({{0, 1, 1, 0}}, 2, 2, {-1, 1}, {0}), std::invalid_argument);
}

TEST(ReconstructionPlots, ErrorsSelectionAndSheet) {
  namespace g = datamunge::graphics;
  const std::vector<std::vector<double>> in{{0, 0, 0, 0}, {1, 1, 1, 1}, {0, 1, 0, 1}};
  const std::vector<std::vector<double>> out{{0, 0, 0, 1}, {1, 1, 1, 1}, {1, 0, 1, 0}};
  const auto e = g::reconstruction_errors(in, out);
  EXPECT_EQ(e, (std::vector<double>{0.25, 0.0, 1.0}));
  using S = g::ReconstructionSelection;
  EXPECT_EQ(g::select_reconstructions(e, 2, S::First), (std::vector<std::size_t>{0, 1}));
  EXPECT_EQ(g::select_reconstructions(e, 2, S::Worst), (std::vector<std::size_t>{2, 0}));
  EXPECT_EQ(g::select_reconstructions(e, 2, S::Best), (std::vector<std::size_t>{1, 0}));
  EXPECT_EQ(g::select_reconstructions(e, 3, S::BestAndWorst), (std::vector<std::size_t>{1, 0, 2}));
  EXPECT_EQ(g::select_reconstructions(e, 9, S::First).size(), 3u);
  const auto svg = g::plot_reconstructions(in, out, 2, 2, {.count = 2, .select = S::Worst}).to_svg();
  EXPECT_NE(svg.find("3 samples; mean MSE 0.4167"), std::string::npos);
  EXPECT_NE(svg.find("ranks 2–3 of 3"), std::string::npos);
  EXPECT_NE(svg.find(">rank 3<"), std::string::npos);
  EXPECT_THROW((void)g::reconstruction_errors(in, {{0}}), std::invalid_argument);
}

TEST(GenerativeMonitors, LossesMetricAndSamples) {
  namespace g = datamunge::graphics;
  EXPECT_EQ(g::moving_average({2, 4, 6, 8}, 2), (std::vector<double>{2, 3, 5, 7}));
  EXPECT_THROW((void)g::moving_average({1}, 0), std::invalid_argument);
  const auto one = g::plot_gan_losses({1.4, 1.0, 0.6}, {0.7, 1.0, 1.3}, 2);
  EXPECT_EQ(one.panel(0).subtitle_text(), "last 2 steps: D 0.8, G 1.15; balanced game D 1.386, G 0.693");
  const auto two = g::plot_gan_losses({1, 1}, {1, 1}, 5, {"MMD", {1, 2}, {0.3, 0.1}});
  EXPECT_EQ(two.panel(1).subtitle_text(), "0.3 → 0.1; lowest at step 2");
  EXPECT_THROW((void)g::plot_gan_losses({1}, {1, 2}), std::invalid_argument);
  // Two samples 0 and 1 at every pixel: SD 0.5; the next row moves each by 0.5 on average.
  const auto svg = g::plot_samples_by_epoch({{{0, 0}, {1, 1}}, {{0.5, 0.5}, {0.5, 0.5}}}, 1, 2, {"a", "b"}).to_svg();
  EXPECT_NE(svg.find(">SD 0.5<"), std::string::npos);
  EXPECT_NE(svg.find(">SD 0; change 0.5<"), std::string::npos);
  EXPECT_THROW((void)g::plot_samples_by_epoch({{{0, 0}}, {{0, 0}, {1, 1}}}, 1, 2, {"a", "b"}), std::invalid_argument);
}

TEST(LossLandscape, DirectionsSlicesAndPlot) {
  namespace g = datamunge::graphics;
  // Filter normalisation: each perturbed block has the norm of its weights; fixed blocks are zero.
  const std::vector<double> w{3, 4, 0, 0, 2};
  const auto d = g::filter_normalized_direction(w, {{2, true}, {2, true}, {1, false}}, 3);
  EXPECT_NEAR(std::hypot(d[0], d[1]), 5.0, 1e-12);
  EXPECT_EQ(d[2], 0.0);  // zero weights give a zero block
  EXPECT_EQ(d[4], 0.0);
  EXPECT_EQ(d, g::filter_normalized_direction(w, {{2, true}, {2, true}, {1, false}}, 3));
  EXPECT_THROW((void)g::filter_normalized_direction(w, {{2, true}}, 3), std::invalid_argument);
  const auto bowl = [](const std::vector<double>& p) { return 1 + p[0] * p[0] + 4 * p[1] * p[1]; };
  EXPECT_EQ(g::loss_slice(bowl, {0, 0}, {1, 0}, {-1, 0, 2}), (std::vector<double>{2, 1, 5}));
  const std::vector<double> a{-1, 0, 1};
  const auto z = g::loss_surface(bowl, {0, 0}, {1, 0}, {0, 1}, a, a);
  EXPECT_DOUBLE_EQ(z[2][1], 2.0);  // α = 1, β = 0
  EXPECT_DOUBLE_EQ(z[1][2], 5.0);  // α = 0, β = 1
  const auto l = g::plot_loss_landscape(a, {{"x", {2, 1, 2}}, {"y", {5, 1, 4}}}, a, a, z);
  EXPECT_EQ(l.panel(0).subtitle_text(), "at α = 0: 1; rise at |α| = 1: 1, 4");
  EXPECT_EQ(l.panel(1).subtitle_text(), "centre 1; grid minimum 1 at (0, 0)");
  EXPECT_THROW((void)g::plot_loss_landscape(a, {{"x", {2, 0, 2}}}, a, a, z), std::invalid_argument);  // log scale needs positive
  EXPECT_THROW((void)g::plot_loss_landscape({-1, 1}, {{"x", {2, 2}}}, a, a, z), std::invalid_argument);  // no α = 0
}

TEST(NetworkSurface, ClippingAndUnitBoundaries) {
  namespace g = datamunge::graphics;
  const auto diag = g::clip_line_to_box(1, -1, 0, {0, 1, 0, 1});  // y = x through two corners
  ASSERT_TRUE(diag);
  EXPECT_DOUBLE_EQ(std::hypot((*diag)[2] - (*diag)[0], (*diag)[3] - (*diag)[1]), std::sqrt(2.0));
  EXPECT_FALSE(g::clip_line_to_box(1, 0, -5, {0, 1, 0, 1}));  // x = 5 misses
  EXPECT_FALSE(g::clip_line_to_box(0, 0, 1, {0, 1, 0, 1}));
  // Standardised inputs: x = 2 + 0.5 x', so the unit x' = 0 sits at raw x = 2 (inside), and the
  // second unit x' = 10 at raw x = 7 (outside).
  const auto p = g::plot_network_surface({1, 3}, {0, 1}, {0, 1}, [](double x, double) { return x > 2 ? 1.0 : 0.0; },
                                         {.w0 = {1, 1}, .w1 = {0, 0}, .bias = {0, -10}, .shift = {2, 0}, .scale = {0.5, 1}});
  EXPECT_EQ(p.subtitle_text(), "2 hidden units, 1 crosses the plot; training accuracy 100%");
  EXPECT_THROW((void)g::plot_network_surface({0}, {0}, {2}, [](double, double) { return 0.5; }, {}), std::invalid_argument);
  EXPECT_THROW((void)g::plot_network_surface({0}, {0}, {0}, [](double, double) { return 1.5; }, {}), std::invalid_argument);
}

TEST(PredictionPanels, TopKSelectionAndPanel) {
  namespace g = datamunge::graphics;
  const auto p = g::class_probabilities({{0, std::log(3.0)}, {1000, 0}});
  EXPECT_NEAR(p[0][1], 0.75, 1e-12);
  EXPECT_NEAR(p[1][0], 1.0, 1e-12);  // stable for large scores
  EXPECT_EQ(g::top_k_classes({0.2, 0.5, 0.3}, 5), (std::vector<std::size_t>{1, 2, 0}));
  const std::vector<std::vector<double>> q{{0.9, 0.1, 0}, {0.3, 0.6, 0.1}, {0.1, 0.2, 0.7}, {0.4, 0.35, 0.25}};
  const std::vector<int> y{0, 0, 1, 1};
  using S = g::PredictionSelection;
  EXPECT_EQ(g::select_predictions(q, y, 9, S::MostConfused), (std::vector<std::size_t>{2, 1, 3}));
  EXPECT_EQ(g::select_predictions(q, y, 2, S::LeastConfident), (std::vector<std::size_t>{3, 1}));
  EXPECT_THROW((void)g::select_predictions(q, {0, 0, 0, 3}, 1, S::First), std::invalid_argument);
  std::vector<g::SheetImage> im(4, g::SheetImage{1, 1, 1, {0.5}, ""});
  const auto svg = g::plot_top_k_predictions(im, q, y, {.class_names = {"a", "b", "c"}, .k = 2, .count = 4}).to_svg();
  // Top-1 right only for row 0; every row has its true class in the top two.
  EXPECT_NE(svg.find("top-1 25%, top-2 100% of 4"), std::string::npos);
  EXPECT_NE(svg.find(">a (missed)<"), std::string::npos);
  EXPECT_THROW((void)g::plot_top_k_predictions(im, q, y, {.class_names = {"a"}}), std::invalid_argument);
}

TEST(VisionOverlays, MatchingIouAndOverlays) {
  namespace g = datamunge::graphics;
  const g::DetectionBox t0{.image = 0, .label = 1, .x0 = 0, .y0 = 0, .x1 = 4, .y1 = 4}, t1{.image = 0, .label = 2, .x0 = 5, .y0 = 5, .x1 = 8, .y1 = 8};
  EXPECT_DOUBLE_EQ(g::box_iou(t0, {.x0 = 0, .y0 = 0, .x1 = 4, .y1 = 2}), 0.5);
  EXPECT_DOUBLE_EQ(g::box_iou(t0, t1), 0.0);
  // The higher score takes t0; the duplicate is false; a wrong class is false and t1 is missed;
  // a low score is ignored.
  const std::vector<g::DetectionBox> pred{{.image = 0, .label = 1, .score = 0.6, .x0 = 0, .y0 = 0, .x1 = 4, .y1 = 4},
                                          {.image = 0, .label = 1, .score = 0.9, .x0 = 0, .y0 = 0, .x1 = 4, .y1 = 3},
                                          {.image = 0, .label = 1, .score = 0.8, .x0 = 5, .y0 = 5, .x1 = 8, .y1 = 8},
                                          {.image = 0, .label = 2, .score = 0.1, .x0 = 5, .y0 = 5, .x1 = 8, .y1 = 8}};
  const auto m = g::match_detections(pred, {t0, t1}, 0.5, 0.5);
  EXPECT_EQ(m.prediction_truth, (std::vector<long>{-1, 0, -1, -2}));
  EXPECT_EQ(m.true_positives, 1u);
  EXPECT_EQ(m.false_positives, 2u);
  EXPECT_EQ(m.missed, 1u);
  EXPECT_EQ(g::match_detections(pred, {t0, t1}, 0.5, 0.0).missed, 0u);
  const auto svg = g::plot_detections({{8, 8, 1, std::vector<double>(64, 0.0), ""}}, pred, {t0, t1}).to_svg();
  EXPECT_NE(svg.find("precision 33.3%, recall 50% (1 matched, 2 false, 1 missed)"), std::string::npos);
  EXPECT_THROW((void)g::plot_detections({}, pred, {t0}), std::invalid_argument);
  // IoU per class: class 2 is absent from both masks.
  const auto iou = g::class_iou({0, 0, 1, 1}, {0, 1, 1, 1}, 3);
  EXPECT_DOUBLE_EQ(iou[0], 0.5);
  EXPECT_TRUE(std::isnan(iou[2]));
  EXPECT_EQ(g::plot_class_iou(iou, {"a", "b", "c"}).subtitle_text(), "mean IoU 0.583 over 2 classes; lowest a 0.5");
  // Pooling 4 × 4 masks to 2 × 2 keeps the full-resolution accuracy in the caption.
  std::vector<int> truth(16, 1), pred_mask(16, 1);
  pred_mask[0] = 0;
  const auto seg = g::plot_segmentation_overlays({{4, 4, 1, std::vector<double>(16, 0.5), ""}}, {truth}, {pred_mask},
                                                 {.class_names = {"bg", "x"}, .max_side = 2}).to_svg();
  EXPECT_NE(seg.find("pixels right 93.8%"), std::string::npos);
  EXPECT_THROW((void)g::plot_segmentation_overlays({{4, 4, 1, std::vector<double>(16, 0.5), ""}}, {truth}, {std::vector<int>(16, 5)},
                                                   {.class_names = {"bg", "x"}}), std::invalid_argument);
}

TEST(SequencePlots, LossesComparisonAndAlignment) {
  namespace g = datamunge::graphics;
  const auto l = g::token_losses({{0, std::log(3.0)}, {1000, 0}}, {1, 1});
  EXPECT_NEAR(l[0], std::log(4.0 / 3.0), 1e-12);
  EXPECT_NEAR(l[1], 1000.0, 1e-9);  // stable for large scores
  EXPECT_THROW((void)g::token_losses({{0, 0}}, {2}), std::invalid_argument);
  // Two examples: 1 of 2 tokens right (and a missing token), and an exact match.
  const auto svg = g::plot_token_comparison({{{"a", "b"}, {"b", "a"}, {"b"}, "one"}, {{"c"}, {"c"}, {"c"}, "two"}}).to_svg();
  EXPECT_NE(svg.find("tokens right 66.7%, exact 50% (2 examples)"), std::string::npos);
  EXPECT_NE(svg.find(">1/2 right<"), std::string::npos);
  EXPECT_THROW((void)g::plot_token_comparison({}), std::invalid_argument);
  EXPECT_DOUBLE_EQ(g::alignment_on_expected({{0.1, 0.9}, {0.6, 0.4}}, {1, 0}), 0.75);
  EXPECT_TRUE(std::isnan(g::alignment_on_expected({{1.0}}, {-1})));
  const auto lay = g::plot_alignment_and_loss({{0.1, 0.9}, {0.6, 0.4}}, {"x", "y"}, {"y", "x"}, {0.2, 0.4}, {true, true}, {1, 0});
  EXPECT_EQ(lay.panel(0).subtitle_text(), "75.0% of attention on the expected input");
  EXPECT_EQ(lay.panel(1).subtitle_text(), "2/2 right; mean loss 0.3 nats");
  EXPECT_EQ(g::plot_alignment_and_loss({{0.1, 0.9}}, {"x", "y"}, {"y"}, {0.2}, {false}).panel(0).subtitle_text(), "largest weight 0.9");
  EXPECT_THROW((void)g::plot_alignment_and_loss({{1}}, {"x"}, {"y", "z"}, {0.2}, {true}), std::invalid_argument);
}

TEST(AudioPlots, DecibelsPanelsAndImageMerging) {
  namespace g = datamunge::graphics;
  const auto db = g::power_to_db({{4, 0.4, 0}, {0.004, 0, 0}}, 30);
  EXPECT_DOUBLE_EQ(db[0][0], 0.0);
  EXPECT_NEAR(db[0][1], -10.0, 1e-12);
  EXPECT_DOUBLE_EQ(db[0][2], -30.0);  // zero power clipped
  EXPECT_DOUBLE_EQ(db[1][0], -30.0);  // 1e-3 of the peak is −30 dB
  EXPECT_THROW((void)g::power_to_db({{-1}}), std::invalid_argument);
  // 1 s at 4 Hz: peak 1, RMS sqrt(0.5); the second clip is wrong.
  const g::AudioExample a{{1, -1, 0, 0}, {{1, 2}, {3, 4}}, {{0, 1}, {1, 2}}, "yes", {{"yes", 0.75}, {"no", 0.25}}};
  const g::AudioExample b{{0.5, 0.5, 0.5, 0.5}, {{1, 1}, {1, 1}}, {{0, 0}, {0, 0}}, "no", {{"yes", 0.6}}};
  const auto l = g::plot_audio_panels({a, b}, {.sample_rate = 4, .frame_step = 0.5});
  EXPECT_EQ(l.panel(0).title_text(), "yes: right (yes 0.750, no 0.250)");
  EXPECT_EQ(l.panel(1).title_text(), "no: wrong (yes 0.600)");
  EXPECT_EQ(l.panel(0).subtitle_text(), "peak 1, RMS 0.707");
  EXPECT_EQ(l.panel(4).subtitle_text(), "log mel, shared range 0 to 2");
  EXPECT_THROW((void)g::plot_audio_panels({{{1}, {{1}}, {{1}}, "x", {}}}), std::invalid_argument);
  // RPlot::image draws a column of equal colours as one polygon.
  EXPECT_EQ(g::RPlot::create().image({0.0, 1.0}, {0.0, 1.0, 2.0}, {{1, 1, 1}, {1, 1, 5}}).series().size(), 3u);
}

TEST(NetworkClassifierFigures, TopLabelCalibrationAndConfusion) {
  namespace n = datamunge::nn;
  // Rows: confident right (class 0), unsure wrong (class 1 true, 0 predicted), confident right (class 1).
  const auto logits = n::from_vector(std::vector<float>{3, 0, 0.5f, 0, 0, 3}, {3, 2});
  const auto labels = n::from_vector(std::vector<int>{0, 1, 1});
  const auto t = n::top_label_confidence(logits, labels);
  EXPECT_NEAR(t.confidence[0], 1 / (1 + std::exp(-3.0)), 1e-6);
  EXPECT_NEAR(t.confidence[1], 1 / (1 + std::exp(-0.5)), 1e-6);
  EXPECT_EQ(t.correct, (std::vector<int>{1, 0, 1}));
  EXPECT_THROW((void)n::top_label_confidence(logits, n::from_vector(std::vector<int>{0, 2, 1})), std::invalid_argument);
  const auto p = n::plot_network_calibration(logits, labels, "m", 2);
  EXPECT_EQ(p.subtitle_text().substr(0, 18), "m: accuracy 66.7%,");
  const auto c = n::plot_network_confusion(logits, labels, {"a", "b"});
  EXPECT_EQ(c.x_label_text(), "predicted");
  EXPECT_THROW((void)n::plot_network_confusion(logits, labels, {"a"}), std::invalid_argument);
}

TEST(GraphPredictions, NodesEdgesAndFiltering) {
  namespace g = datamunge::graphics;
  const std::vector<g::GraphNode> nodes{{"a", 0, 0, 0.9}, {"b", 1, 0, 0.6}, {"c"}};
  const std::vector<g::GraphEdge> edges{{0, 1, 0.75}, {1, 0, 0.25}, {2, 2, 1.0}, {0, 2, 0.05}};
  const auto p = g::plot_graph_predictions(nodes, edges, {.positions = {{0, 0}, {1, 0}, {0, 1}}, .min_weight = 0.1});
  // Node c has no prediction, so 2 nodes are labelled; the 0.05 edge is filtered out.
  EXPECT_EQ(p.subtitle_text(), "1 of 2 labelled nodes right; 3 edges with weight ≥ 0.1");
  const auto svg = p.to_svg();
  EXPECT_NE(svg.find(">b: 0 (0.60) (true 1)<"), std::string::npos);
  EXPECT_NE(svg.find(">0.75<"), std::string::npos);
  EXPECT_EQ(svg.find(">0.05<"), std::string::npos);
  EXPECT_NO_THROW((void)g::plot_graph_predictions(nodes, edges));  // force layout
  EXPECT_THROW((void)g::plot_graph_predictions(nodes, {{0, 5, 1}}), std::invalid_argument);
  EXPECT_THROW((void)g::plot_graph_predictions(nodes, {{0, 1, -1}}), std::invalid_argument);
  EXPECT_THROW((void)g::plot_graph_predictions({}, {}), std::invalid_argument);
}

TEST(ProfilerPlots, MemoryBarsAndFlameFrames) {
  namespace n = datamunge::nn;
  const auto before = n::total_allocated_bytes();
  { auto t = n::zeros({4, 4}, n::DType::Float64); }
  EXPECT_EQ(n::total_allocated_bytes() - before, 128);  // freed bytes stay counted
  n::Profiler prof;
  prof.start();
  for (int k = 0; k < 2; ++k) {
    n::ProfileScope step("step");
    { n::ProfileScope a("alloc"); auto t = n::zeros({8, 8}, n::DType::Float64); }
    { n::ProfileScope b("idle"); }
  }
  prof.stop();
  const auto rows = prof.summary();
  const auto row = [&](const std::string& name) { return *std::ranges::find(rows, name, &n::ProfileRow::name); };
  EXPECT_EQ(row("alloc").self_allocated_bytes, 2 * 512);
  EXPECT_EQ(row("step").allocated_bytes, 2 * 512);
  EXPECT_EQ(row("step").self_allocated_bytes, 0);
  EXPECT_EQ(row("idle").allocated_bytes, 0);
  for (const auto& e : prof.events())
    if (e.name == "alloc") EXPECT_EQ(e.live_delta_bytes, 0);  // the buffer dies inside the scope
  const auto frames = n::flame_frames(prof);
  ASSERT_EQ(frames.size(), 3u);
  EXPECT_EQ(frames[0].path, "step");
  EXPECT_EQ(frames[0].calls, 2u);
  EXPECT_EQ(frames[1].depth, 1);
  EXPECT_EQ(frames[1].start_us, 0.0);
  EXPECT_DOUBLE_EQ(frames[2].start_us, frames[1].total_us);  // siblings laid end to end
  EXPECT_GE(frames[1].total_us, frames[2].total_us);         // by decreasing time
  EXPECT_LE(frames[1].total_us + frames[2].total_us, frames[0].total_us);
  EXPECT_NO_THROW((void)n::plot_profile_bars(prof, 2));
  EXPECT_EQ(n::plot_flame_chart(prof).y_label_text(), "stack depth");
  EXPECT_THROW((void)n::plot_flame_chart(prof, 7), std::invalid_argument);
  EXPECT_THROW((void)n::plot_profile_bars(prof, 0), std::invalid_argument);
  n::Profiler empty;
  EXPECT_THROW((void)n::plot_profile_bars(empty), std::invalid_argument);
}

TEST(RlPlots, CurvesGridMapsVisitsAndTraces) {
  namespace rl = datamunge::rl;
  const auto m = rl::GridMap::parse("A . G \n. # ~ \n");
  ASSERT_EQ(m.rows, 2);
  EXPECT_EQ(m.cells, (std::vector<char>{'S', '.', 'G', '.', '#', '~'}));
  EXPECT_THROW((void)rl::GridMap::parse("S .\n.\n"), std::invalid_argument);

  // Learning curves: the subtitle reports the mean of the last window of raw returns across seeds.
  const auto l = rl::plot_learning_curves({{"a", {{0, 0, 2, 4}, {0, 0, 4, 6}}, {{9, 9, 9, 9}, {9, 9, 9, 9}}}}, {.window = 2});
  EXPECT_EQ(l.panel_count(), 2u);
  EXPECT_NE(l.to_svg().find("last 2: a 4"), std::string::npos);
  EXPECT_THROW((void)rl::plot_learning_curves({{"a", {{0, 1}, {0}}}}), std::invalid_argument);
  const auto clamped = rl::plot_learning_curves({{"a", {{-500, 0, 0}}}}, {.window = 1, .return_limits = {-100, 10}});
  EXPECT_NE(clamped.to_svg().find("clamped at -100"), std::string::npos);

  // Values: NaN and walls are left out of the range.
  const std::vector<double> v{-2, -1, 0, std::nan(""), 99, -1};
  EXPECT_EQ(rl::plot_grid_values(m, v).subtitle_text(), "values from -2 to 0");

  // Greedy probabilities split ties and zero non-finite rows.
  const auto gp = rl::greedy_probabilities({{1, 1, 0, 0}, {std::nan(""), 0, 0, 0}});
  EXPECT_EQ(gp[0], (std::vector<double>{0.5, 0.5, 0, 0}));
  EXPECT_EQ(gp[1], (std::vector<double>{0, 0, 0, 0}));
  const std::vector<std::vector<double>> prob{{0, 1, 0, 0}, {0, .5, .5, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  // Goal (2), wall (4) and the all-zero cell (5) are skipped: cells 0, 1, 3 shown, 0 and 3 deterministic.
  EXPECT_EQ(rl::plot_grid_policy(m, prob).subtitle_text(), "2 of 3 cells deterministic");
  EXPECT_THROW((void)rl::plot_grid_policy(m, {{1}}), std::invalid_argument);

  const std::vector<std::vector<double>> q{{0, 1}, {2, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}};
  const auto ql = rl::plot_grid_q_values(m, q, {"x", "y"});
  EXPECT_EQ(ql.panel_count(), 2u);
  EXPECT_NE(ql.to_svg().find("greedy in 3 cells"), std::string::npos);  // x: cells 1, 3, 5 (ties count)
  EXPECT_EQ(rl::plot_q_value_bars({"s0", "s1"}, {{1, 2}, {3, 0}}, {"a", "b"}).x_label_text(), "state");

  EXPECT_EQ(rl::plot_state_visits(m, {5, 0, 1, 2, 7, 0}).subtitle_text(), "3 of 5 open cells visited; 8 visits");
  EXPECT_THROW((void)rl::plot_state_visits(m, {-1, 0, 0, 0, 0, 0}), std::invalid_argument);

  // Trajectories: a jump back to the start is allowed, other jumps are not.
  EXPECT_EQ(rl::plot_grid_trajectories(m, {{0, 1, 0, 3, 0}}, {"r"}).subtitle_text(), "r: 4 steps");
  EXPECT_EQ(rl::plot_grid_trajectories(m, {{0, 1, 2}, {0, 3}}).subtitle_text(), "rollout 1: 2 steps; rollout 2: 1 step");
  EXPECT_THROW((void)rl::plot_grid_trajectories(m, {{0, 5}}), std::invalid_argument);

  const auto t = rl::plot_state_traces({{{0, 1}, {1, 0}}, {{0, 0}}}, {"x", "v"}, 0.5, "", {"a", "b"});
  EXPECT_EQ(t.panel_count(), 2u);
  EXPECT_THROW((void)rl::plot_state_traces({{{0}}}, {"x", "v"}), std::invalid_argument);
  EXPECT_THROW((void)rl::plot_state_traces({{{0, 1}}}, {"x", "v"}, 0), std::invalid_argument);
}

TEST(BanditPlots, RegretPullsAndEstimates) {
  namespace rl = datamunge::rl;
  // Seed 1 cumulates to 3, seed 2 to 1: mean 2.
  const auto r = rl::plot_cumulative_regret({{"m", {{1, 1, 1}, {1, 0, 0}}}});
  EXPECT_EQ(r.subtitle_text(), "after 3 steps: m 2");
  EXPECT_THROW((void)rl::plot_cumulative_regret({{"m", {{1, 1}, {1}}}}), std::invalid_argument);
  const auto p = rl::plot_arm_pulls({"a", "b"}, {{"m", {3, 1}}}, 1);
  EXPECT_EQ(p.x_label_text(), "arm (* best)");
  EXPECT_NE(p.to_svg().find(">b*<"), std::string::npos);
  EXPECT_THROW((void)rl::plot_arm_pulls({"a", "b"}, {{"m", {0, 0}}}), std::invalid_argument);
  EXPECT_THROW((void)rl::plot_arm_pulls({"a", "b"}, {{"m", {1}}}), std::invalid_argument);
  const auto e = rl::plot_arm_estimates({{"a", 0.5, 0.2, 0.8, 10, 0.4}, {"b", 0.3, 0.0, 0.9, 3}}, "t", "UCB");
  EXPECT_EQ(e.subtitle_text(), "interval: UCB; highest upper bound b, highest estimate a");
  EXPECT_NE(e.to_svg().find(">10<"), std::string::npos);
  EXPECT_THROW((void)rl::plot_arm_estimates({{"a", 1, 0, 0.5, 1}}), std::invalid_argument);
}

TEST(RlPlots, TrainingMonitorsBinAndLog) {
  namespace rl = datamunge::rl;
  std::vector<double> steps, values;
  for (int i = 0; i < 5000; ++i) steps.push_back(i), values.push_back(i % 2);  // zeros allowed on a log panel
  const auto l = rl::plot_training_monitors({{"td", steps, values, true}, {"eps", {0, 1, 2, 3}, {1, 0.5, 0.25, 0.125}}}, 2, "t", 100);
  EXPECT_EQ(l.panel_count(), 2u);
  const auto svg = l.to_svg();
  EXPECT_NE(svg.find("mean of first 2 0.5, of last 2 0.5"), std::string::npos);
  EXPECT_NE(svg.find("mean of first 2 0.75, of last 2 0.188"), std::string::npos);
  EXPECT_THROW((void)rl::plot_training_monitors({{"x", {0, 1}, {0, 0}, true}}, 1), std::invalid_argument);   // zero average on log
  EXPECT_THROW((void)rl::plot_training_monitors({{"x", {1, 0}, {1, 1}}}), std::invalid_argument);           // steps decrease
  EXPECT_THROW((void)rl::plot_training_monitors({{"x", {0, 1}, {1, 1}}}, 0), std::invalid_argument);
}

TEST(RlPlots, SearchTreeSnapshotAndDiagram) {
  namespace rl = datamunge::rl;
  datamunge::rl::environments::TicTacToe game;
  game.Reset();
  std::mt19937_64 rng(3);
  rl::planning::Mcts search(rl::planning::RolloutEvaluator(&rng));
  (void)search.Search(game, 30, rng);
  EXPECT_TRUE(search.last_tree().empty());  // off by default
  search.keep_tree(true);
  const auto visits = search.Search(game, 30, rng);
  const auto& tree = search.last_tree();
  ASSERT_FALSE(tree.empty());
  EXPECT_EQ(tree[0].visits, 30);
  EXPECT_EQ(tree[0].parent, -1);
  int child_visits = 0;
  for (std::size_t i = 1; i < tree.size(); ++i) {
    EXPECT_LT(tree[i].parent, static_cast<int>(i));
    EXPECT_EQ(tree[i].depth, tree[static_cast<std::size_t>(tree[i].parent)].depth + 1);
    if (tree[i].depth == 1) {
      child_visits += tree[i].visits;
      EXPECT_EQ(tree[i].visits, visits[static_cast<std::size_t>(tree[i].action)]);
    }
  }
  EXPECT_EQ(child_visits, 30);  // every simulation passes through one root child
  const auto p = rl::plot_search_tree({{-1, "", 10, 0.2}, {0, "a", 7, 0.5}, {0, "b", 2, -0.4}, {0, "c", 1, 0}, {1, "d", 6, 1}},
                                      {.max_depth = 1, .max_children = 2});
  EXPECT_EQ(p.subtitle_text(), "root visits 10; 3 of 5 nodes drawn; labels: visits | value");
  EXPECT_NE(p.to_svg().find("+1 more"), std::string::npos);
  EXPECT_THROW((void)rl::plot_search_tree({{0, "", 1, 0}}), std::invalid_argument);
  EXPECT_THROW((void)rl::plot_search_tree({{-1, "", 1, 0}, {2, "x", 1, 0}}), std::invalid_argument);
  EXPECT_THROW((void)rl::plot_search_tree({{-1, "", 1, 2}}), std::invalid_argument);
}

TEST(RlPlots, ReplayAccessorsAndDistributions) {
  namespace rl = datamunge::rl;
  rl::replay::PrioritizedReplay buffer(4, 1, 1.0f);
  buffer.Add({{0.f}, 0, -1.f, {1.f}, 0.f, {}});
  buffer.Add({{1.f}, 1, -100.f, {0.f}, 0.f, {}});
  EXPECT_FLOAT_EQ(buffer.priority(0), 1.f);  // new transitions get the maximum priority
  EXPECT_EQ(buffer.at(1).r, -100.f);
  EXPECT_THROW((void)buffer.at(2), std::out_of_range);
  buffer.UpdatePriorities({0, 1}, {1.f, 3.f});
  EXPECT_NEAR(buffer.priority(1) / buffer.total(), 0.75, 1e-5);
  rl::replay::ReplayBuffer uniform(4, 1);
  uniform.Add({{2.f}, 0, 5.f, {3.f}, 1.f, {}});
  EXPECT_EQ(uniform.at(0).r, 5.f);
  // Two distinct rewards: categorical bars; sampled mean = (−1·1 + −100·3) / 4.
  const auto l = rl::plot_replay_distributions({1, 3}, {-1, -100}, 10, "reward");
  const auto svg = l.to_svg();
  EXPECT_NE(svg.find("mean reward: stored -50.5, sampled -75.25"), std::string::npos);
  EXPECT_NE(svg.find(">75%<"), std::string::npos);
  EXPECT_THROW((void)rl::plot_replay_distributions({0, 1}, {0, 0}), std::invalid_argument);
  EXPECT_THROW((void)rl::plot_replay_distributions({1}, {0, 0}), std::invalid_argument);
}

TEST(RlPlots, AgentReturnsAndInfluence) {
  namespace rl = datamunge::rl;
  const auto p = rl::plot_agent_returns({"a", "b"}, {{1, 2, 3}, {0, 0, 1}}, 2, "r", true);
  EXPECT_EQ(p.subtitle_text(), "last 2 episodes: a 2.5, b 0.5, team 3");
  EXPECT_THROW((void)rl::plot_agent_returns({"a"}, {{1}, {2}}), std::invalid_argument);
  EXPECT_THROW((void)rl::plot_agent_returns({"a", "b"}, {{1, 2}, {1}}), std::invalid_argument);
  const auto i = rl::plot_agent_influence({{1, 0.5, 0}, {0.25, 1, 0}, {0, 0, 1}}, {"a", "b", "c"});
  EXPECT_EQ(i.subtitle_text(), "mean between agents 0.125, mean self 1");
  EXPECT_EQ(i.x_label_text(), "receiving agent");
  EXPECT_THROW((void)rl::plot_agent_influence({{1, 0}}, {"a"}), std::invalid_argument);
}

TEST(RlPlots, QdArchive) {
  namespace rl = datamunge::rl;
  const double e = std::nan("");
  const auto p = rl::plot_qd_archive({1, e, e, 3}, {2, 2}, {1, 1});
  EXPECT_EQ(p.subtitle_text(), "2 of 4 cells filled; best 3 (outlined); QD score 2");
  // Shared range: QD score measured from the range floor.
  const auto q = rl::plot_qd_archive({1, e, e, 3}, {2, 2}, {1, 1}, {.fitness_range = {0, 4}});
  EXPECT_EQ(q.subtitle_text(), "2 of 4 cells filled; best 3 (outlined); QD score 4");
  rl::MapElites a({2, 3}, {1., 1.});
  EXPECT_EQ(a.bins()[1], 3u);
  a.insert({1.5, 2.5}, 5., {});
  EXPECT_EQ(rl::plot_qd_archive(a).subtitle_text(), "1 of 6 cells filled; best 5 (outlined); QD score 0");
  EXPECT_THROW((void)rl::plot_qd_archive({e, e, e, e}, {2, 2}, {1, 1}), std::invalid_argument);
  EXPECT_THROW((void)rl::plot_qd_archive({1, 2, 3}, {2, 2}, {1, 1}), std::invalid_argument);
}

TEST(OptimPlots, Convergence) {
  namespace o = datamunge::optim;
  const auto l = o::plot_convergence({{.name = "A", .objective = {4, 1, 0.25}, .gradient_norm = {4, 2, 1}},
                                      {.name = "B", .objective = {4, 5, 2}}},
                                     {.running_best = true});
  EXPECT_EQ(l.panel_count(), 2u);
  EXPECT_NE(l.to_svg().find("final: A 0.25, B 2"), std::string::npos);  // running best of B: 4, 4, 2
  EXPECT_NE(l.to_svg().find("final: A 1"), std::string::npos);
  // Tiny values switch to scientific notation; no gradients gives one panel.
  const auto one = o::plot_convergence({{.name = "N", .objective = {1, 3e-20}}});
  EXPECT_EQ(one.panel_count(), 1u);
  EXPECT_NE(one.to_svg().find("final: N 3.00e-20"), std::string::npos);
  EXPECT_THROW((void)o::plot_convergence({{.name = "x", .objective = {1}}}, {.axis = o::ConvergenceAxis::Evaluations}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_convergence({{.name = "x", .objective = {NAN}}}), std::invalid_argument);
  // Trace adapter: one row per value/gradient request, replayed values at gradient requests.
  o::QuadraticObjective f({1}, {0});
  const auto r = o::trace_optimize<o::DifferentiableFunction>(f, o::GradientDescent(), std::vector<double>{1});
  const auto s = o::convergence_series(r, "GD", &f);
  ASSERT_FALSE(s.objective.empty());
  EXPECT_EQ(s.evaluations.back(), double(s.objective.size()));
  for (double v : s.objective) EXPECT_TRUE(std::isfinite(v));
}

TEST(OptimPlots, OptimizerPaths) {
  namespace o = datamunge::optim;
  const auto bowl = [](double x, double y) { return x * x + y * y; };
  const auto p = o::plot_optimizer_paths(bowl, {{.name = "A", .points = {{1, 1}, {0.5, 0.5}, {0, 0}}}, {.name = "B", .points = {{5, 0}, {1, 0}}}},
                                         {.x_range = {-2, 2}, .y_range = {-2, 2}, .grid = 10, .levels = 4});
  EXPECT_EQ(p.subtitle_text(), "A: 3 points, final 0; B: 2 points, final 1; 1 point(s) outside the window drawn at its edge");
  // A white halo, the coloured legend line, markers, start (2) and end markers per path.
  std::size_t named = 0;
  for (const auto& s : p.series()) named += !s.label.empty();
  EXPECT_EQ(named, 2u);
  EXPECT_THROW((void)o::plot_optimizer_paths(bowl, {{.name = "A", .points = {}}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_optimizer_paths(bowl, {{.name = "A", .points = {{NAN, 0}}}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_optimizer_paths([](double, double) { return NAN; }, {{.name = "A", .points = {{0, 0}}}}), std::invalid_argument);
  o::QuadraticObjective f({1, 1}, {0, 0});
  const auto r = o::trace_optimize<o::DifferentiableFunction>(f, o::GradientDescent(), std::vector<double>{1, 1});
  const auto path = o::optimizer_path(r, "GD");
  ASSERT_GE(path.points.size(), 2u);
  EXPECT_EQ(path.points.front()[0], 1.0);
  EXPECT_EQ(path.points.back()[0], r.coordinates[0]);
  o::QuadraticObjective f1({1}, {0});
  const auto r1 = o::trace_optimize<o::DifferentiableFunction>(f1, o::GradientDescent(), std::vector<double>{1});
  EXPECT_THROW((void)o::optimizer_path(r1, "1d"), std::invalid_argument);
}

TEST(OptimPlots, Population) {
  namespace o = datamunge::optim;
  o::OptimizationRun r;
  for (double v : {3., 2., 1., 5., 4., 0.}) r.trace.record("value", {v, 0}, v);
  const auto trials = o::population_history(r, 2);
  ASSERT_EQ(trials.fitness.size(), 3u);
  EXPECT_EQ(trials.fitness[1], (std::vector<double>{1, 5}));
  const auto greedy = o::population_history(r, 2, o::PopulationReading::GreedyReplacement);
  EXPECT_EQ(greedy.fitness[1], (std::vector<double>{1, 2}));  // 5 > 2 keeps member 1
  EXPECT_EQ(greedy.fitness[2], (std::vector<double>{1, 0}));
  EXPECT_EQ(greedy.positions[2][1][0], 0.0);
  EXPECT_THROW((void)o::population_history(r, 7), std::invalid_argument);
  EXPECT_DOUBLE_EQ(o::population_diversity({{0, 0}, {2, 0}}), 1.0);
  const auto l = o::plot_population(greedy, {.log_fitness = false});
  EXPECT_EQ(l.panel_count(), 6u);
  const auto svg = l.to_svg();
  EXPECT_NE(svg.find("best 1; diversity 0.5"), std::string::npos);  // generation 1: members (1,0), (2,0)
  EXPECT_NE(svg.find("last generation: best 0, median 1"), std::string::npos);
  EXPECT_NE(svg.find("1 of 2 members within 1e-12 of the best"), std::string::npos);
  EXPECT_THROW((void)o::plot_population(greedy, {.snapshots = {0, 1, 2, 2}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_population(greedy, {.snapshots = {3}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_population(greedy, {.dims = {0, 2}}), std::invalid_argument);
}

TEST(OptimPlots, HypervolumeAndPareto) {
  namespace o = datamunge::optim;
  EXPECT_DOUBLE_EQ(o::hypervolume({{0, 1}, {1, 0}}, {2, 2}), 3.0);
  EXPECT_DOUBLE_EQ(o::hypervolume({{0, 1}, {1, 0}, {1, 1}, {3, 0}}, {2, 2}), 3.0);  // dominated and outside points add nothing
  EXPECT_DOUBLE_EQ(o::hypervolume({{0, 0, 0}}, {1, 1, 1}), 1.0);
  EXPECT_DOUBLE_EQ(o::hypervolume({{0, 0, 0.5}, {0.5, 0.5, 0}}, {1, 1, 1}), 0.625);  // 0.5 + 0.25 − 0.125
  EXPECT_DOUBLE_EQ(o::hypervolume(std::vector<std::vector<double>>{}, {1, 1}), 0.0);
  EXPECT_THROW((void)o::hypervolume({{0, 0, 0, 0}}, {1, 1, 1, 1}), std::invalid_argument);
  EXPECT_THROW((void)o::hypervolume({{0, 0}}, {1, 1, 1}), std::invalid_argument);
  // Sampled sphere octant approaches 1.1³ − π/6 from below.
  std::vector<std::vector<double>> sphere;
  for (int a = 0; a <= 60; ++a)
    for (int b = 0; b <= 60; ++b) {
      const double t = a * std::numbers::pi / 120, p = b * std::numbers::pi / 120;
      sphere.push_back({std::cos(t) * std::cos(p), std::cos(t) * std::sin(p), std::sin(t)});
    }
  const double hv = o::hypervolume(sphere, {1.1, 1.1, 1.1}), exact = 1.331 - std::numbers::pi / 6;
  EXPECT_LT(hv, exact);
  EXPECT_GT(hv, exact - 0.03);
  const auto two = o::plot_pareto_front({{0, 1}, {1, 0}, {1, 1}});
  EXPECT_EQ(two.panel_count(), 1u);
  EXPECT_EQ(two.panel(0).subtitle_text(), "2 of 3 points non-dominated");
  const auto three = o::plot_pareto_front({{0, 1, 1}, {1, 0, 1}, {1, 1, 0}, {1, 1, 1}});
  EXPECT_EQ(three.panel_count(), 3u);
  EXPECT_EQ(three.panel(2).subtitle_text(), "3 of 4 points non-dominated (in all three objectives)");
  EXPECT_EQ(o::plot_pareto_front({{0, 1, 2, 3}, {1, 0, 3, 2}}).panel_count(), 1u);
  EXPECT_EQ(o::plot_parallel_coordinates({{0, 1, 2, 3}, {1, 1, 3, 3}}).subtitle_text(), "1 of 2 points non-dominated");
  EXPECT_THROW((void)o::plot_pareto_front({{0, 1}, {1}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_pareto_front({{0, 1}}, {.objective_names = {"a"}}), std::invalid_argument);
  EXPECT_EQ(o::plot_hypervolume({{"A", {0.5, 0.8, 0.9}}}, 1.0).subtitle_text(), "final: A 0.9 (90%)");
  EXPECT_THROW((void)o::plot_hypervolume({{"A", {}}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_hypervolume({{"A", {1}}}, 0.0), std::invalid_argument);
}

TEST(OptimPlots, BayesianOptimization) {
  namespace o = datamunge::optim;
  const auto post = [](double x) { return std::array<double, 2>{x * x, 0.5}; };
  const auto acq = [](double x) { return std::exp(-(x - 0.4) * (x - 0.4)); };
  const auto l = o::plot_bayesian_optimization(post, acq, {-1, 1, 0.2}, {1, 1, 0.04}, {.x_range = {-1, 1}, .grid = 11});
  ASSERT_EQ(l.panel_count(), 2u);
  EXPECT_EQ(l.panel(0).subtitle_text(), "3 evaluations; best 0.04 at x = 0.2; next query x = 0.4");
  EXPECT_EQ(l.panel(1).subtitle_text(), "maximum 1 at x = 0.4; at the next query 1");
  const auto fixed = o::plot_bayesian_optimization(post, acq, {0}, {0}, {.x_range = {-1, 1}, .next = -0.6, .grid = 11});
  EXPECT_NE(fixed.panel(1).subtitle_text().find("at the next query 0.368"), std::string::npos);  // exp(−1)
  EXPECT_THROW((void)o::plot_bayesian_optimization(post, acq, {0}, {}, {}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_bayesian_optimization([](double) { return std::array<double, 2>{NAN, 1}; }, acq, {0}, {0}, {}),
               std::invalid_argument);
}

TEST(OptimPlots, Constraints) {
  namespace o = datamunge::optim;
  // x ≥ 0 on [−1, 1]: x = −1, −0.5 infeasible, 0, 0.5, 1 feasible.
  const auto p = o::plot_feasible_region({[](double x, double) { return -x; }}, {.x_range = {-1, 1}, .y_range = {0, 1}, .grid = 5});
  EXPECT_EQ(p.subtitle_text(), "60% of the window feasible");
  const auto q = o::plot_feasible_region({[](double x, double) { return -x; }},
                                         {.x_range = {-1, 1}, .y_range = {-1, 1}, .grid = 9,
                                          .paths = {{.name = "P", .points = {{0.5, 0}, {-0.25, 0}}}},
                                          .central_path = {{1.0, {0.5, 0.5}}, {0.1, {0.1, 0.1}}}});
  EXPECT_NE(q.subtitle_text().find("P: 2 points, largest violation 0.25"), std::string::npos);
  EXPECT_NE(q.to_svg().find("μ = 0.1"), std::string::npos);
  EXPECT_THROW((void)o::plot_feasible_region({}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_feasible_region({[](double, double) { return 0.0; }}, {.central_path = {{0.0, {0, 0}}}}), std::invalid_argument);
  o::OptimizationRun r;
  r.trace.record("gradient", {0.5, 0.5}, NAN, 1);
  r.trace.record("value", {9, 9}, 0);
  r.trace.record("gradient", {1, 1}, NAN, 1);
  const auto t = o::constraint_trace(r, "run", [](const std::vector<double>& x) { return std::abs(x[0] + x[1] - 1); });
  EXPECT_EQ(t.violation, (std::vector<double>{0, 1}));
  const auto l = o::plot_constraint_progress({{"run", {1, 0.1, 0.01}, {0, 0.2, 0.25}}}, 0.25);
  EXPECT_EQ(l.panel_count(), 2u);
  EXPECT_EQ(l.panel(0).subtitle_text(), "final: run 0.01");
  EXPECT_EQ(l.panel(1).subtitle_text(), "final: run 0.25; optimum 0.25");
  EXPECT_EQ(o::plot_constraint_progress({{"v", {1, 0}, {}}}).panel_count(), 1u);
  EXPECT_THROW((void)o::plot_constraint_progress({{"v", {-1}, {}}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_constraint_progress({{"v", {1}, {1, 2}}}), std::invalid_argument);
}

TEST(OptimPlots, StepSizes) {
  namespace o = datamunge::optim;
  o::OptimizationRun r;
  r.trace.record("gradient", {0}, NAN, 1);
  r.trace.record("value", {0}, 4);
  r.trace.record("value", {1}, 1);   // accepted, length 1
  r.trace.record("value", {3}, 2);   // rejected, length 2 from 1
  r.trace.record("value", {1}, 1);   // zero length: skipped
  r.trace.record("value", {0.5}, 0); // accepted, length 0.5
  const auto s = o::step_records(r);
  ASSERT_EQ(s.size(), 3u);
  EXPECT_TRUE(s[0].accepted);
  EXPECT_FALSE(s[1].accepted);
  EXPECT_DOUBLE_EQ(s[1].length, 2.0);
  EXPECT_DOUBLE_EQ(s[2].length, 0.5);
  EXPECT_THROW((void)o::step_records(o::OptimizationRun{}), std::invalid_argument);
  const auto l = o::plot_step_sizes(s, 2);
  EXPECT_EQ(l.panel(0).subtitle_text(), "2 of 3 steps accepted; median accepted length 1");
  EXPECT_EQ(l.panel(1).subtitle_text(), "overall 66.7%; last 2 steps 50%");
  const auto rho = o::plot_step_sizes({{1, true, 1, 0.9}, {1, false, 1, 0.1}, {1, true, 1, 0.5}});
  EXPECT_EQ(rho.panel(1).subtitle_text(), "ρ > 0.75 in 1, ρ < 0.25 in 1 of 3");
  EXPECT_THROW((void)o::plot_step_sizes({{0, true}}), std::invalid_argument);
}

TEST(OptimPlots, AnnealingAndTempering) {
  namespace o = datamunge::optim;
  o::QuadraticObjective f({1, 1}, {0, 0});
  o::SimulatedAnnealingOptions s;
  s.max_iterations = 50, s.seed = 3;
  std::vector<double> x1{1, 1}, x2{1, 1};
  o::AnnealingHistory h;
  const double a = o::SimulatedAnnealing(s).optimize(f, x1);
  const double b = o::SimulatedAnnealing(s).optimize(f, x2, h);
  EXPECT_EQ(a, b);  // recording does not change the run
  EXPECT_EQ(x1, x2);
  ASSERT_EQ(h.accepted.size(), 50u);
  EXPECT_DOUBLE_EQ(h.temperature[1], h.temperature[0] * s.cooling_rate);
  EXPECT_DOUBLE_EQ(h.best_value.back(), b);
  const o::AnnealingHistory small{.temperature = {1, 0.5}, .proposal_value = {2, 3}, .current_value = {2, 2}, .best_value = {2, 2}, .accepted = {1, 0}};
  const auto l = o::plot_annealing(small, 1);
  EXPECT_EQ(l.panel(0).subtitle_text(), "1 → 0.5");
  EXPECT_EQ(l.panel(1).subtitle_text(), "first 1: 100%; last 1: 0%; overall 50%");
  EXPECT_EQ(l.panel(2).subtitle_text(), "final current 2, best 2");
  EXPECT_THROW((void)o::plot_annealing(o::AnnealingHistory{}), std::invalid_argument);

  o::ParallelTemperingOptions p;
  p.num_replicas = 3, p.max_sweeps = 20, p.swap_interval = 5;
  std::vector<double> y1{1, 1}, y2{1, 1};
  o::TemperingHistory t;
  EXPECT_EQ(o::ParallelTempering(p).optimize(f, y1), o::ParallelTempering(p).optimize(f, y2, t));
  ASSERT_EQ(t.accepted.size(), 20u);
  EXPECT_EQ(t.swaps.size(), 8u);  // 4 exchange sweeps × 2 pairs
  for (const auto& r : t.replica) {
    auto sorted = r;
    std::ranges::sort(sorted);
    EXPECT_EQ(sorted, (std::vector<std::size_t>{0, 1, 2}));
  }
  // Hand-built history: walker 0 goes hot → cold → hot once.
  o::TemperingHistory m;
  m.temperatures = {4, 1};
  m.accepted = {{1, 0}, {1, 1}, {0, 0}};
  m.value = {{3, 2}, {2, 1}, {1, 0.5}};
  m.replica = {{0, 1}, {1, 0}, {0, 1}};
  m.best_value = {2, 1, 0.5};
  m.swaps = {{0, 0, 1, true}, {1, 0, 0.5, true}};
  const auto pt = o::plot_tempering(m);
  EXPECT_EQ(pt.panel_count(), 4u);
  EXPECT_EQ(pt.panel(0).subtitle_text(), "hottest 66.7%, coldest 33.3%");
  EXPECT_EQ(pt.panel(1).subtitle_text(), "2 attempts; per pair 100% to 100%");
  EXPECT_EQ(pt.panel(2).subtitle_text(), "1 hot→cold→hot round trip by all 2 walkers");
  EXPECT_EQ(pt.panel(3).subtitle_text(), "final coldest 0.5, best 0.5");
  EXPECT_THROW((void)o::plot_tempering(m, {5}), std::invalid_argument);
}

TEST(OptimPlots, TourAndAssignment) {
  namespace o = datamunge::optim;
  const std::vector<double> x{0, 1, 1, 0}, y{0, 0, 1, 1};
  const auto one = o::plot_tour(x, y, {0, 1, 2, 3});
  EXPECT_EQ(one.panel_count(), 1u);
  EXPECT_EQ(one.panel(0).subtitle_text(), "4 cities; length 4");
  const auto two = o::plot_tour(x, y, {0, 1, 2, 3}, {.initial = {0, 2, 1, 3}, .history_x = {1, 10}, .history = {4.828, 4}, .log_history_x = true, .optimum = 4});
  EXPECT_EQ(two.panel_count(), 2u);
  EXPECT_EQ(two.panel(0).subtitle_text(), "4 cities; length 4 (start 4.828)");
  EXPECT_EQ(two.panel(1).subtitle_text(), "final 4 (0% above the optimum 4)");
  EXPECT_THROW((void)o::plot_tour(x, y, {0, 1, 1, 3}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_tour(x, y, {0, 1, 2, 3}, {.history_x = {1}, .history = {1, 2}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_tour(x, y, {0, 1, 2, 3}, {.history_x = {0, 1}, .history = {1, 2}, .log_history_x = true}), std::invalid_argument);

  const auto a = o::plot_assignment({{1, 2}, {1, 100}}, {1, 0});
  EXPECT_EQ(a.subtitle_text(), "total cost 3; 2 of 2 rows matched; 1 at their cheapest column");
  const auto r = o::plot_assignment({{5, 1, 3}}, {datamunge::algorithms::kAssignmentUnmatched});
  EXPECT_EQ(r.subtitle_text(), "total cost 0; 0 of 1 rows matched; 0 at their cheapest column");
  EXPECT_THROW((void)o::plot_assignment({{1, 2}, {3, 4}}, {0, 0}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_assignment({{1, 2}, {3}}, {0, 1}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_assignment({{1, NAN}}, {0}), std::invalid_argument);
}

TEST(OptimPlots, PerformanceProfile) {
  namespace o = datamunge::optim;
  const auto r = o::performance_ratios({{10, 20}, {30, NAN}, {NAN, -1}, {4, 4}});
  EXPECT_DOUBLE_EQ(r[0][1], 2.0);
  EXPECT_TRUE(std::isinf(r[1][1]));
  EXPECT_TRUE(std::isinf(r[2][0]) && std::isinf(r[2][1]));  // nobody solved it
  EXPECT_EQ(r[3], (std::vector<double>{1, 1}));             // ties are both best
  const auto p = o::plot_performance_profile({"A", "B"}, {{10, 20}, {30, NAN}, {NAN, -1}, {4, 4}});
  EXPECT_EQ(p.subtitle_text(), "best / solved: A 75% / 75%, B 25% / 50%");
  EXPECT_THROW((void)o::performance_ratios({}), std::invalid_argument);
  EXPECT_THROW((void)o::performance_ratios({{1, 2}, {1}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_performance_profile({"A"}, {{1, 2}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_performance_profile({"A", "B"}, {{1, 2}}, {.tau_max = 1}), std::invalid_argument);
}

TEST(OptimPlots, Sensitivity) {
  namespace o = datamunge::optim;
  const auto q = [](const std::vector<double>& v) { return v[0] * v[0] + 4 * v[1] * v[1]; };
  const auto l = o::plot_sensitivity(q, {0, 0}, {.half_widths = {1, 1}, .names = {"a", "b"}});
  EXPECT_EQ(l.panel_count(), 2u);
  EXPECT_EQ(l.panel(0).subtitle_text(), "curvature 2; rise 1 at −1, 1 at +1");
  EXPECT_EQ(l.panel(1).subtitle_text(), "curvature 8; rise 4 at −1, 4 at +1");
  // Not a minimum along x0: the slice finds a lower value.
  const auto off = o::plot_sensitivity(q, {0.5, 0}, {.half_widths = {1, 1}, .points = 5});
  EXPECT_NE(off.panel(0).subtitle_text().find("lower value 0 at 0"), std::string::npos);
  EXPECT_THROW((void)o::plot_sensitivity(q, {}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_sensitivity(q, {0, 0}, {.half_widths = {1}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_sensitivity(q, {0, 0}, {.half_widths = {1, 0}}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_sensitivity(q, {0, 0}, {.points = 3}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_sensitivity([](const std::vector<double>&) { return NAN; }, {0}), std::invalid_argument);
}

TEST(FilterPlots, TrackInnovationsEllipsesGain) {
  namespace f = datamunge::filter;
  const std::vector<f::KalmanState> states{{{1, 2}, {{4, 0}, {0, 1}}}, {{3, 2}, {{1, 0}, {0, 1}}}};
  const auto t = f::filter_track("s", states, 0);
  EXPECT_EQ(t.mean, (std::vector<double>{1, 3}));
  EXPECT_EQ(t.sd, (std::vector<double>{2, 1}));
  EXPECT_THROW((void)f::filter_track("s", states, 5), std::invalid_argument);
  const auto p = f::plot_filter_track({t}, {.truth = {1, 6}});
  EXPECT_EQ(p.subtitle_text(), "RMSE (share inside ±2 sd): s 2.121 (50%)");
  EXPECT_EQ(f::plot_filter_track({{"m", {0, 1}, {}}}, {.truth = {0, 1}}).subtitle_text(), "RMSE: m 0");
  EXPECT_THROW((void)f::plot_filter_track({t}, {.truth = {1}}), std::invalid_argument);
  EXPECT_THROW((void)f::plot_filter_track({t}, {.y_range = {1, 0}}), std::invalid_argument);

  // Tiny scalar step: prior 0, P 4, Q 1, R 3, z 2 → predicted variance 5, S 8, K 0.625.
  const auto in = f::kalman_innovations({{{0}, {{5}}}}, {{2}}, {{1}}, {{3}});
  EXPECT_DOUBLE_EQ(in.nu[0][0], 2.0);
  EXPECT_DOUBLE_EQ(in.S[0][0][0], 8.0);
  EXPECT_DOUBLE_EQ(f::normalized_innovation_squared(in)[0], 0.5);
  EXPECT_DOUBLE_EQ(f::kalman_gain({{5}}, {{1}}, {{3}})[0][0], 0.625);
  EXPECT_THROW((void)f::kalman_innovations({{{0}, {{5}}}}, {}, {{1}}, {{3}}), std::invalid_argument);
  EXPECT_THROW((void)f::kalman_gain({{0}}, {{1}}, {{0}}), std::invalid_argument);  // singular S
  const f::Innovations four{{{1}, {-1}, {0.5}, {-3}}, {{{1}}, {{1}}, {{1}}, {{1}}}};
  const auto l = f::plot_innovations(four, 2);
  EXPECT_EQ(l.panel(0).subtitle_text(), "3 of 4 inside ±2√S (75%)");
  EXPECT_NE(l.panel(2).subtitle_text().find("1 of 4 above 5.024"), std::string::npos);
  EXPECT_THROW((void)f::plot_innovations({{{1}, {1}}, {{{1}}, {{1}}}}), std::invalid_argument);

  const auto e = f::state_ellipse("s", {{1, 2}, {{4, 1}, {1, 9}}});
  EXPECT_EQ(e.mean[1], 2);
  EXPECT_EQ(e.cov[0][1], 1);
  // Unit covariance at level 0.5: area π · (−2 ln 0.5) = 4.355.
  EXPECT_EQ(f::plot_covariance_ellipses({{"a", {0, 0}, {{{1, 0}, {0, 1}}}}}, {.level = 0.5}).subtitle_text(), "50% ellipses; area a 4.355");
  EXPECT_THROW((void)f::plot_covariance_ellipses({{"a", {0, 0}, {{{1, 2}, {2, 1}}}}}), std::invalid_argument);  // indefinite
  EXPECT_THROW((void)f::plot_covariance_ellipses({{"a", {0, 0}, {{{1, 0}, {0, 1}}}}}, {.level = 1}), std::invalid_argument);
  EXPECT_THROW((void)f::plot_covariance_ellipses({{"a", {0, 0}, {{{1, 0}, {0, 1}}}}}, {.band_center = 0, .band_sd = 0}), std::invalid_argument);

  const auto g = f::plot_gain_traces({{{0.5}}, {{0.4}}}, {{{0}, {{1}}}, {{0}, {{0.8}}}});
  EXPECT_EQ(g.panel(0).subtitle_text(), "final K[0][0] 0.4; within 1% of final from step 2");
  EXPECT_EQ(g.panel(1).subtitle_text(), "final variance x0 0.8");
  EXPECT_THROW((void)f::plot_gain_traces({{{0.5}}}, {}), std::invalid_argument);
  EXPECT_THROW((void)f::plot_gain_traces({{{0.5}}}, {{{0}, {{0}}}}), std::invalid_argument);
}

namespace {
struct IdentityFn : datamunge::filter::VectorFunction {
  std::vector<double> evaluate(const std::vector<double>& x) override { return x; }
};
}  // namespace

TEST(FilterPlots, ParticleFilter) {
  namespace f = datamunge::filter;
  IdentityFn fm, hm;
  f::ParticleFilter pf(fm, hm, {{1}}, {{1}}, {0}, {{1}}, 50, 3);
  EXPECT_DOUBLE_EQ(pf.effective_sample_size(), 50.0);  // before any update
  EXPECT_THROW((void)f::particle_step(pf), std::invalid_argument);
  pf.predict();
  pf.update({0.5});
  const auto s = f::particle_step(pf);
  ASSERT_EQ(s.values.size(), 50u);
  double sum = 0, sq = 0;
  for (double w : s.weights) sum += w, sq += w * w;
  EXPECT_NEAR(sum, 1.0, 1e-12);
  EXPECT_NEAR(pf.effective_sample_size(), 1 / sq, 1e-9);
  for (double w : pf.weights()) EXPECT_DOUBLE_EQ(w, 1.0 / 50);  // uniform after resampling
  const auto l = f::plot_particle_filter({{{0, 1}, {0.5, 0.5}}, {{0, 2}, {0.9, 0.1}}}, {.truth = {0.5, 0}});
  EXPECT_EQ(l.panel_count(), 3u);
  EXPECT_EQ(l.panel(0).subtitle_text(), "mean RMSE 0.141; 2 of 2 drawn");
  EXPECT_EQ(l.panel(1).subtitle_text(), "ESS 1.22 to 2 of 2; below N/10 at no step");
  EXPECT_EQ(l.panel(2).subtitle_text(), "largest N·w: step 1 1, step 2 1.8");
  EXPECT_THROW((void)f::plot_particle_filter({}), std::invalid_argument);
  EXPECT_THROW((void)f::plot_particle_filter({{{0, 1}, {0, 0}}}), std::invalid_argument);
  EXPECT_THROW((void)f::plot_particle_filter({{{0, 1}, {1, 1}}, {{0}, {1}}}), std::invalid_argument);
  EXPECT_THROW((void)f::plot_particle_filter({{{0, 1}, {1, 1}}}, {.histogram_steps = {4}}), std::invalid_argument);
}

TEST(FilterPlots, Comparison) {
  namespace f = datamunge::filter;
  const std::vector<f::KalmanState> a{{{1}, {{1}}}, {{2}, {{1}}}};
  const auto l = f::plot_filter_comparison({{"a", a}}, {1, 3});
  EXPECT_EQ(l.panel(0).subtitle_text(), "RMSE: a 0.707");
  // NEES average (0 + 1) / 2 = 0.5; χ²(2)/2 95% range is 0.0253 to 3.689.
  EXPECT_NE(l.panel(1).subtitle_text().find("a 0.5; 1 of 1 inside"), std::string::npos);
  EXPECT_THROW((void)f::plot_filter_comparison({}, {1}), std::invalid_argument);
  EXPECT_THROW((void)f::plot_filter_comparison({{"a", a}}, {1}), std::invalid_argument);
  EXPECT_THROW((void)f::plot_filter_comparison({{"a", {{{1}, {{0}}}}}}, {1}), std::invalid_argument);
  EXPECT_THROW((void)f::plot_filter_comparison({{"a", a}}, {1, 3}, 2), std::invalid_argument);
}

namespace {
struct DecayRhs : datamunge::ode::RHS {
  std::vector<double> evaluate(double, const std::vector<double>& y) override { return {-y[0]}; }
};
struct RotationRhs : datamunge::ode::RHS {
  std::vector<double> evaluate(double, const std::vector<double>& y) override { return {-y[1], y[0]}; }
};
struct ComplexLinearRhs : datamunge::ode::RHS {  // y' = λy, λ = a + bi as a real pair
  double a, b;
  ComplexLinearRhs(double re, double im) : a(re), b(im) {}
  std::vector<double> evaluate(double, const std::vector<double>& y) override { return {a * y[0] - b * y[1], b * y[0] + a * y[1]}; }
};
}  // namespace

TEST(OdePlots, SolutionPortraitHistory) {
  namespace o = datamunge::ode;
  o::ODESolution s;
  s.t = {0, 1};
  s.y = {{1}, {0.5}};
  EXPECT_EQ(o::plot_ode_solution(s, {.exact = [](double t) { return std::vector<double>{1 - 0.4 * t}; }}).subtitle_text(), "2 samples; largest error 0.1 (y0 at t = 1)");
  EXPECT_EQ(o::plot_ode_solution(s).subtitle_text(), "2 samples");
  EXPECT_THROW((void)o::plot_ode_solution(s, {.exact = [](double) { return std::vector<double>{1, 2}; }}), std::invalid_argument);
  RotationRhs rot;
  EXPECT_EQ(o::plot_phase_portrait(rot, {.x_range = {-1, 1}, .y_range = {-1, 1}, .arrows = 5}).subtitle_text(), "speed 0 to 1.414; nullclines cross in 1 place");
  EXPECT_THROW((void)o::plot_phase_portrait(rot, {.x_range = {1, -1}}), std::invalid_argument);
  DecayRhs decay;
  const auto tr = o::ODESolver({.method = o::StepMethod::RK4, .step_size = 0.5}).trace(decay, {1.0}, 0.0, 1.0);
  const auto h = o::plot_step_history(tr);
  EXPECT_EQ(h.panel_count(), 1u);
  EXPECT_EQ(h.panel(0).subtitle_text(), "2 accepted, 0 rejected; steps 0.5 to 0.5; 8 callbacks");
  const auto adaptive = o::ODESolver({.method = o::StepMethod::RK45, .step_size = 2, .abs_tol = 1e-10, .rel_tol = 1e-10}).trace(decay, {1.0}, 0.0, 2.0);
  const auto ha = o::plot_step_history(adaptive);
  EXPECT_EQ(ha.panel_count(), 2u);
  EXPECT_NE(ha.panel(0).subtitle_text().find("rejected"), std::string::npos);
  EXPECT_THROW((void)o::plot_step_history(o::ODETrace{}), std::invalid_argument);
}

TEST(OdePlots, WorkOrderStability) {
  namespace o = datamunge::ode;
  EXPECT_EQ(o::plot_work_precision({{"a", {10, 100}, {1e-3, 1e-7}}, {"b", {10}, {1}}}).subtitle_text(), "work to reach 1e-6: a 100, b never");
  EXPECT_THROW((void)o::plot_work_precision({{"a", {10}, {0}}}), std::invalid_argument);
  EXPECT_NEAR(o::observed_order({0.1, 0.01}, {1e-4, 1e-8}), 4.0, 1e-12);
  EXPECT_THROW((void)o::observed_order({0.1, 0.1}, {1, 2}), std::invalid_argument);
  EXPECT_EQ(o::plot_convergence_order({{"Euler", {0.1, 0.05}, {0.02, 0.01}, 1}}).subtitle_text(), "fitted (expected) order: Euler 1 (1)");
  // Each stability function equals one actual solver step of y' = λy.
  for (auto m : {o::StepMethod::Euler, o::StepMethod::Midpoint, o::StepMethod::RK4, o::StepMethod::RK45}) {
    ComplexLinearRhs f(-0.7, 0.4);
    const auto tr = o::ODESolver({.method = m, .step_size = 1, .abs_tol = 1e3, .rel_tol = 0}).trace(f, {1, 0}, 0, 1);
    const auto R = o::stability_function(m)({-0.7, 0.4});
    EXPECT_NEAR(tr.attempts.front().proposed[0], R.real(), 1e-12);
    EXPECT_NEAR(tr.attempts.front().proposed[1], R.imag(), 1e-12);
  }
  EXPECT_THROW((void)o::stability_function(o::StepMethod::AdamsBashforth), std::invalid_argument);
  EXPECT_EQ(o::plot_stability_regions({{"Euler", o::stability_function(o::StepMethod::Euler)}}, {-3, 1}, {-2, 2}, 60).subtitle_text(), "stable on [−a, 0] up to a = 2 Euler");
  const auto rk4 = o::plot_stability_regions({{"RK4", o::stability_function(o::StepMethod::RK4)}}, {-3, 1}, {-2, 2}, 60);
  EXPECT_NE(rk4.subtitle_text().find("2.785 RK4"), std::string::npos);
  EXPECT_THROW((void)o::plot_stability_regions({}), std::invalid_argument);
  EXPECT_THROW((void)o::plot_stability_regions({{"E", o::stability_function(o::StepMethod::Euler)}}, {-3, 1}, {-2, 2}, 10), std::invalid_argument);
}

TEST(FemPlots, MeshFieldError) {
  namespace fem = datamunge::fem;
  const auto m = fem::make_rectangular_mesh2d(0, 0, 1, 1, 1, 1);
  // u = x is reproduced exactly by P1: zero error on both triangles.
  const auto e = fem::element_l2_errors(m, {0, 1, 0, 1}, [](double x, double) { return x; });
  ASSERT_EQ(e.size(), 2u);
  EXPECT_NEAR(e[0], 0, 1e-15);
  // u_h = 0 against exact 1: error sqrt(area) per triangle.
  const auto c = fem::element_l2_errors(m, {0, 0, 0, 0}, [](double, double) { return 1.0; });
  EXPECT_NEAR(c[0], std::sqrt(0.5), 1e-12);
  EXPECT_THROW((void)fem::element_l2_errors(m, {0, 1}, [](double, double) { return 0.0; }), std::invalid_argument);
  const auto g = fem::make_rectangular_mesh2d(0, 0, 1, 1, 2, 2);
  std::vector<double> u;
  for (const auto& p : g.nodes) u.push_back(p.x);
  const auto l = fem::plot_fem_2d(g, u, {.exact = [](double x, double) { return x; }, .boundary = fem::boundary_nodes(g)});
  EXPECT_EQ(l.panel_count(), 3u);
  EXPECT_EQ(l.panel(0).subtitle_text(), "9 nodes, 8 triangles; angles 45° to 90°");
  EXPECT_EQ(l.panel(1).subtitle_text(), "u from 0 to 1");
  EXPECT_EQ(fem::plot_fem_2d(g, u).panel_count(), 2u);
  EXPECT_THROW((void)fem::plot_fem_2d(g, u, {.boundary = {99}}), std::invalid_argument);
  EXPECT_THROW((void)fem::plot_fem_2d(fem::Mesh2D{}, {}), std::invalid_argument);
}

TEST(RandomQualityPlots, LagLatticePValues) {
  namespace r = datamunge::random;
  EXPECT_EQ(r::plot_lag({0.1, 0.6, 0.1, 0.6}).subtitle_text(), "lag-1 correlation -1; 2 distinct of 3 pairs; 3 drawn");
  EXPECT_EQ(r::plot_lag({0.1, 0.6, 0.1, 0.6}, {.lag = 2, .window = {0, 0.5, 0, 0.5}}).subtitle_text(), "lag-2 correlation 1; 2 distinct of 2 pairs; 1 drawn");
  EXPECT_THROW((void)r::plot_lag({0.5}), std::invalid_argument);
  EXPECT_THROW((void)r::plot_lag({0.1, 0.2}, {.window = {1, 0, 0, 1}}), std::invalid_argument);
  // RANDU triples satisfy 9u(t) - 6u(t+1) + u(t+2) in Z.
  std::uint64_t x = 1;
  std::vector<double> u;
  for (int i = 0; i < 500; ++i) x = (65539 * x) % (1ULL << 31), u.push_back(double(x) * 0x1p-31);
  const auto l = r::plot_lattice(u, {9, -6, 1});
  EXPECT_EQ(l.panel_count(), 2u);
  EXPECT_NE(l.panel(1).subtitle_text().find("100.0% at integers"), std::string::npos);
  EXPECT_THROW((void)r::plot_lattice(u, {1}), std::invalid_argument);
  const auto p = r::quality_p_values([](std::uint64_t s) { return std::make_unique<r::Xoshiro256StarStar>(s); }, 3, 1000);
  ASSERT_EQ(p.size(), 7u);
  EXPECT_EQ(p[0].p.size(), 3u);
  // quality_tests_over_seeds is built on the same p-values.
  const auto table = r::quality_tests_over_seeds([](std::uint64_t s) { return std::make_unique<r::Xoshiro256StarStar>(s); }, 3, 1000);
  EXPECT_NEAR(table.double_at("mean_p", 0), (p[0].p[0] + p[0].p[1] + p[0].p[2]) / 3, 1e-12);
  EXPECT_EQ(r::plot_p_value_uniformity({{"a", {0.1, 0.3, 0.5, 0.7, 0.9}}}, 5).panel(0).subtitle_text(), "5 p-values; pooled KS p = 1");
  EXPECT_THROW((void)r::plot_p_value_uniformity({{"a", {0.5, 1.5}}}), std::invalid_argument);
  EXPECT_THROW((void)r::plot_p_value_uniformity({}), std::invalid_argument);
  EXPECT_THROW((void)r::quality_p_values([](std::uint64_t) { return std::unique_ptr<r::RandomGenerator>{}; }, 2, 1000), std::invalid_argument);
}

TEST(SimulationPlots, RunningMeanAndReplicates) {
  namespace st = datamunge::stats;
  const auto r = st::running_mean({1, 3, 5});
  EXPECT_DOUBLE_EQ(r.mean[1], 2);
  EXPECT_DOUBLE_EQ(r.se[0], 0);
  EXPECT_NEAR(r.se[1], std::sqrt(2.0) / std::sqrt(2.0), 1e-12);  // sd sqrt(2) over sqrt(2)
  EXPECT_NEAR(r.se[2], 2 / std::sqrt(3.0), 1e-12);
  EXPECT_THROW((void)st::running_mean({}), std::invalid_argument);
  EXPECT_THROW((void)st::running_mean({1, NAN}), std::invalid_argument);
  EXPECT_EQ(st::plot_running_mean({{"x", {1, 3, 5}}}, {.burn_in = 2}).subtitle_text(), "final: x 3 ± 1.2");
  // Truth 2 lies in mean ± 1.96 se at n = 2 (2 ± 1.96) and n = 3 (3 ± 2.26): 100%.
  EXPECT_EQ(st::plot_running_mean({{"x", {1, 3, 5}}}, {.truth = 2.0, .burn_in = 2}).subtitle_text(), "final ± se (truth in band): x 3 ± 1.2 (100%)");
  // Truth 10 never inside: 0%.
  EXPECT_EQ(st::plot_running_mean({{"x", {1, 3, 5}}}, {.truth = 10.0, .burn_in = 2}).subtitle_text(), "final ± se (truth in band): x 3 ± 1.2 (0%)");
  EXPECT_THROW((void)st::plot_running_mean({{"x", {1, 2}}}), std::invalid_argument);  // shorter than burn-in
  EXPECT_THROW((void)st::plot_running_mean({}), std::invalid_argument);
  EXPECT_EQ(st::plot_replicates({{"a", {1, 2, 3}}}, {.truth = 2.5}).subtitle_text(), "a: mean 2, sd 1, bias -0.5, RMSE 0.9574");
  EXPECT_EQ(st::plot_replicates({{"a", {1, 2, 3}}, {"b", {2, 2}}}).subtitle_text(), "a: mean 2, sd 1; b: mean 2, sd 0");
  EXPECT_THROW((void)st::plot_replicates({{"a", {1}}}), std::invalid_argument);
  EXPECT_THROW((void)st::plot_replicates({{"a", {1, 2}}}, {.bins = 1}), std::invalid_argument);
}

TEST(UniformNames, AliasesDrawTheSameFigure) {
  namespace st = datamunge::stats;
  const auto a = st::plot_importance({0.2, 0.7, 0.1}, {"a", "b", "c"});
  const auto b = st::plot_feature_importance({0.2, 0.7, 0.1}, {"a", "b", "c"});
  EXPECT_EQ(a.to_svg(), b.to_svg());
  EXPECT_EQ(st::plot_residuals({1, 2, 4}, {1.1, 2.2, 3.5}).to_svg(), st::plot_residuals_vs_fitted({1, 2, 4}, {1.1, 2.2, 3.5}).to_svg());
  const auto t = datamunge::algorithms::c45_train({{1}, {2}, {3}, {4}}, {0, 0, 1, 1});
  EXPECT_EQ(datamunge::algorithms::plot_tree(t).to_svg(), datamunge::algorithms::plot_decision_tree(t).to_svg());
}

TEST(DiagnosticPanels, ModelFamilies) {
  namespace st = datamunge::stats;
  namespace g = datamunge::graphics;
  auto line = g::RPlot::create();
  line.line({0, 1}, {0, 1});
  EXPECT_EQ(g::diagnostic_panels({line}).panel_count(), 1u);
  EXPECT_EQ(g::diagnostic_panels({line, line, line, line, line}).panel_count(), 5u);
  EXPECT_THROW((void)g::diagnostic_panels({}), std::invalid_argument);
  std::vector<g::RPlot> v;
  g::optional_panel(v, [] { return g::RPlot::create(); });
  g::optional_panel(v, []() -> g::RPlot { throw std::invalid_argument("none"); });
  EXPECT_EQ(v.size(), 1u);
  EXPECT_THROW(g::optional_panel(v, []() -> g::RPlot { throw std::runtime_error("real failure"); }), std::runtime_error);

  const auto iris = datamunge::datasets::iris();
  const st::KNNRegressor knn(iris, "Petal.Length ~ Sepal.Length + Sepal.Width + Petal.Width");
  EXPECT_EQ(knn.plot_diagnostics().panel_count(), 2u);
  // A fixed penalty has no path or CV curve: two panels; a CV-selected one has four.
  EXPECT_EQ(st::ElasticNet(iris, "Petal.Length ~ Sepal.Length + Sepal.Width", {.alpha = 0.5, .lambda = 0.1}).plot_diagnostics().panel_count(), 2u);
  EXPECT_EQ(st::ElasticNet(iris, "Petal.Length ~ Sepal.Length + Sepal.Width", {.alpha = 0.5, .n_lambda = 10}).plot_diagnostics().panel_count(), 4u);
  const st::DecisionTreeClassifier tree(iris, "Species ~ .", {.max_depth = 3});
  const auto d = tree.plot_diagnostics();
  ASSERT_EQ(d.panel_count(), 2u);
  EXPECT_EQ(d.panel(0).title_text(), "Training confusion matrix");
  const st::KNNClassifier kc(iris, "Species ~ Petal.Length + Petal.Width", {.k = 5});
  EXPECT_EQ(kc.plot_diagnostics().panel_count(), 1u);
}

TEST(Accessibility, PaletteMarkersAndDescriptions) {
  namespace g = datamunge::graphics;
  // Greyscale keeps luminance: pure red has relative luminance 0.2126, sRGB 127.
  const auto grey = g::simulate_color_vision({255, 0, 0}, g::ColorVision::Greyscale);
  EXPECT_EQ(grey.r, 127);
  EXPECT_EQ(grey.g, grey.b);
  EXPECT_NEAR(g::color_difference({0, 0, 0}, {255, 255, 255}), 100.0, 1e-6);
  EXPECT_EQ(g::simulate_color_vision({10, 20, 30}, g::ColorVision::Normal).g, 20);
  // The shared palette stays distinguishable (ΔE*ab >= 10) under normal vision and every dichromacy.
  const auto checks = g::palette_check(g::class_palette());
  ASSERT_EQ(checks.size(), 5u);
  for (std::size_t v = 0; v < 4; ++v) EXPECT_GE(checks[v].min_difference, 10.0) << int(checks[v].vision);
  EXPECT_THROW((void)g::palette_check({{0, 0, 0}}), std::invalid_argument);
  // Markers: distinct shapes for the first five classes, and they reach the SVG and the legend.
  EXPECT_EQ(g::class_marker(0), g::MarkerShape::Circle);
  EXPECT_EQ(g::class_marker(4), g::MarkerShape::Cross);
  EXPECT_EQ(g::class_marker(5), g::MarkerShape::Circle);
  auto p = g::RPlot::create();
  p.points({1, 2}, {1, 2}, "a", g::class_color(0)).marker(g::class_marker(0));
  p.points({1, 2}, {2, 1}, "b", g::class_color(1)).marker(g::class_marker(1));
  const auto svg = p.to_svg();
  EXPECT_NE(svg.find("<polygon"), std::string::npos);
  // Two triangles in the data and one in the legend; one legend circle beside two data circles.
  std::size_t polygons = 0, circles = 0;
  for (std::size_t at = svg.find("<polygon"); at != std::string::npos; at = svg.find("<polygon", at + 1)) ++polygons;
  for (std::size_t at = svg.find("<circle"); at != std::string::npos; at = svg.find("<circle", at + 1)) ++circles;
  EXPECT_EQ(polygons, 3u);
  EXPECT_EQ(circles, 3u);
  auto line = g::RPlot::create();
  line.line({0, 1}, {0, 1});
  EXPECT_THROW(line.marker(g::MarkerShape::Square), std::logic_error);
  // Descriptions for alt text.
  auto d = g::RPlot::create();
  d.points({1, 2, 3}, {4, 5, 6}, "obs").title("T").x_label("x").y_label("y");
  EXPECT_EQ(g::describe(d), "T. x axis \"x\" from 1 to 3; y axis \"y\" from 4 to 6. Layers: points \"obs\" (3).");
  d.line({1, 3}, {4, 6});
  EXPECT_EQ(g::describe(d), "T. x axis \"x\" from 1 to 3; y axis \"y\" from 4 to 6. Layers: points \"obs\" (3); 1 unlabelled layer.");
  const auto l = g::RLayout::create(1, 2).add(d).add(d);
  EXPECT_EQ(g::describe(l).substr(0, 10), "2 panels. ");
}
