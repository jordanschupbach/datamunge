/// @file bayes_plots_tests.cpp
/// @brief Checks MCMC and posterior figures against the draws and diagnostics they show.

#include <datamunge/bayes/plots.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <random>
#include <string>

namespace by = datamunge::bayes;
namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;

namespace {

by::ChainDraws ar_chains(std::size_t chains, std::size_t n, double phi, unsigned seed, double shift = 0) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> z;
  by::ChainDraws out(chains);
  for (std::size_t c = 0; c < chains; ++c) {
    double x = 0;
    for (std::size_t i = 0; i < n; ++i) out[c].push_back((x = phi * x + z(rng)) + (c == 0 ? shift : 0.0));
  }
  return out;
}

std::vector<const g::DataSeries*> of_kind(const g::Plot& p, Kind k) {
  std::vector<const g::DataSeries*> out;
  for (const auto& d : p.series())
    if (d.kind == k) out.push_back(&d);
  return out;
}

} // namespace

TEST(BayesPlots, TraceDrawsEveryChainAndShadesWarmup) {
  const auto a = ar_chains(3, 50, 0.5, 1);
  const auto layout = by::plot_trace({a}, {"a"}, 10);
  const auto lines = of_kind(layout.panel(0), Kind::Line);
  ASSERT_EQ(lines.size(), 3u);
  for (std::size_t c = 0; c < 3; ++c) EXPECT_EQ(lines[c]->y, a[c]);
  const auto shade = of_kind(layout.panel(0), Kind::Polygon);
  ASSERT_EQ(shade.size(), 1u);
  EXPECT_DOUBLE_EQ(shade[0]->x[1], 10.5);
  by::ChainDraws kept;
  for (const auto& c : a) kept.emplace_back(c.begin() + 10, c.end());
  EXPECT_NE(layout.panel(0).subtitle_text().find(std::format("R-hat {:.3f}", by::rank_normalized_rhat(kept).maximum)),
            std::string::npos);
  EXPECT_THROW((void)by::plot_trace({a}, {"a"}, 48), std::invalid_argument);
  // NUTS overload prepends warmup draws.
  by::NUTSResult r;
  r.warmup_samples = {{1}, {2}};
  r.samples = {{3}, {4}, {5}, {6}};
  const auto t = by::plot_trace({r, r}, {0}, {"x"});
  EXPECT_EQ(of_kind(t.panel(0), Kind::Line)[0]->y, (std::vector<double>{1, 2, 3, 4, 5, 6}));
}

TEST(BayesPlots, RankHistogramsCountEveryDraw) {
  const auto a = ar_chains(4, 200, 0.3, 2, 1.5);  // chain 1 shifted up
  const auto layout = by::plot_rank({a}, {"a"}, 10);
  const auto lines = of_kind(layout.panel(0), Kind::Line);
  ASSERT_EQ(lines.size(), 4u);
  for (const auto* l : lines) {
    double total = 0;
    for (std::size_t i = 0; i < l->y.size(); i += 2) total += l->y[i];
    EXPECT_DOUBLE_EQ(total, 200);
  }
  // The shifted chain piles into the top bins.
  EXPECT_GT(lines[0]->y.back(), 40);
  EXPECT_LT(lines[1]->y.back(), 25);
}

TEST(BayesPlots, PosteriorIntervalAndRope) {
  std::vector<double> d;
  for (int i = 0; i < 1000; ++i) d.push_back(std::exp(0.004 * i) - 1);  // right-skewed
  const auto hdi = by::highest_density_interval(d, 0.9);
  EXPECT_DOUBLE_EQ(hdi[0], d[0]);  // the shortest 90% window starts at the dense left end
  EXPECT_DOUBLE_EQ(hdi[1], d[899]);
  const auto p = by::plot_posterior(d, "x", {.mass = 0.9, .rope = std::array{0.0, 1.0}});
  const auto inside = std::ranges::count_if(d, [](double v) { return v <= 1.0; });
  EXPECT_NE(p.subtitle_text().find(std::format("= {:.3f}", inside / 1000.0)), std::string::npos);
  const auto segs = of_kind(p, Kind::Segment);
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_DOUBLE_EQ(segs[0]->x[0], hdi[0]);
  EXPECT_DOUBLE_EQ(segs[0]->x[1], hdi[1]);
  EXPECT_THROW((void)by::plot_posterior(d, "x", {.rope = std::array{1.0, 0.0}}), std::invalid_argument);
}

TEST(BayesPlots, IntervalsPairsParallelAndAutocorrelation) {
  const std::vector<double> a{0, 1, 2, 3, 4}, b{10, 11, 12, 13, 14};
  const auto iv = by::plot_posterior_intervals({a, b}, {"a", "b"});
  // First parameter listed at the top: its median 2 is the last point drawn.
  const auto pts = of_kind(iv, Kind::Scatter);
  ASSERT_FALSE(pts.empty());
  EXPECT_DOUBLE_EQ(pts[0]->x.back(), 2);
  EXPECT_DOUBLE_EQ(pts[0]->x.front(), 12);
  const auto pairs = by::plot_pairs({a, b}, {"a", "b"}, {0, 1, 0, 0, 1});
  const auto red = of_kind(pairs.panel(1), Kind::Scatter);
  ASSERT_EQ(red.size(), 2u);
  EXPECT_EQ(red[1]->x, (std::vector<double>{11, 14}));
  EXPECT_EQ(red[1]->y, (std::vector<double>{1, 4}));
  const auto par = by::plot_parallel({a, b}, {"a", "b"}, {0, 1, 0, 0, 1});
  EXPECT_EQ(par.subtitle_text(), "2 of 5 draws divergent (red)");
  EXPECT_THROW((void)by::plot_pairs({a}, {"a"}), std::invalid_argument);
  const auto c = ar_chains(2, 400, 0.8, 3);
  const auto acf = by::plot_chain_autocorrelation({c}, {"c"}, 5);
  const auto lines = of_kind(acf.panel(0), Kind::Line);
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_DOUBLE_EQ(lines[0]->y[0], 1);
  EXPECT_NEAR(lines[0]->y[1], 0.8, 0.1);
}

TEST(BayesPlots, EfficiencyAndConvergenceMatchDiagnostics) {
  const auto c = ar_chains(4, 300, 0.7, 4);
  const auto ess = by::plot_ess(c, "c", 5);
  const g::DataSeries* local = nullptr;
  for (const auto& d : ess.panel(0).series())
    if (d.kind == Kind::Scatter) local = &d;
  ASSERT_NE(local, nullptr);
  EXPECT_DOUBLE_EQ(local->y[2], by::local_effective_sample_size(c, 0.4, 0.6));
  const auto d = ar_chains(4, 300, 0.2, 5);
  const auto conv = by::plot_convergence({c, d}, {"c", "d"});
  const auto r = of_kind(conv.panel(0), Kind::Scatter);
  ASSERT_EQ(r.size(), 1u);
  EXPECT_DOUBLE_EQ(r[0]->x[0], by::rank_normalized_rhat(c).maximum);
  EXPECT_DOUBLE_EQ(r[0]->y[0], 1);  // first parameter at the top
  const auto bulk = of_kind(conv.panel(1), Kind::Scatter);
  EXPECT_DOUBLE_EQ(bulk[0]->x[1], by::bulk_tail_effective_sample_size(d).bulk);
}

TEST(BayesPlots, EnergySamplerAndPriorPosterior) {
  by::NUTSResult r;
  r.energy = {3.0, 4.5, 2.9, 5.1, 4.0, 3.3, 4.8};
  r.samples = std::vector<std::vector<double>>(3, {0.0});
  r.warmup_step_size = {1.0, 0.5};
  r.warmup_tree_depth = {1, 2};
  r.warmup_accept_stat = {0.2, 0.6};
  r.tree_depth = {3, 3, 2};
  r.accept_stat = {0.9, 0.7, 0.8};
  r.divergent = {0, 1, 0};
  r.final_step_size = 0.25;
  EXPECT_NE(by::plot_energy({r}).subtitle_text().find(std::format("{:.2f}", by::energy_bfmi(r.energy))), std::string::npos);
  const auto sp = by::plot_sampler_parameters({r});
  const auto step = of_kind(sp.panel(0), Kind::Line);
  ASSERT_EQ(step.size(), 1u);
  EXPECT_EQ(step[0]->y, (std::vector<double>{0.0, std::log10(0.5), std::log10(0.25), std::log10(0.25), std::log10(0.25)}));
  const auto red = of_kind(sp.panel(1), Kind::Scatter);
  ASSERT_EQ(red.size(), 1u);
  EXPECT_EQ(red[0]->x, (std::vector<double>{4}));  // second post-warmup iteration
  by::NUTSResult bad = r;
  bad.accept_stat.clear();
  EXPECT_THROW((void)by::plot_sampler_parameters({bad}), std::invalid_argument);
  std::vector<double> prior, post;
  for (int i = 0; i < 400; ++i) prior.push_back(0.01 * i), post.push_back(0.0025 * i);
  const auto pp = by::plot_prior_posterior({prior}, {post}, {"x"});
  EXPECT_NE(pp.panel(0).subtitle_text().find("= 0.25"), std::string::npos);
}

TEST(BayesPlots, NutsRecordsWarmupDiagnostics) {
  struct Normal : datamunge::optim::DifferentiableFunction {
    double evaluate(const std::vector<double>& x) override { return -0.5 * x[0] * x[0]; }
    std::vector<double> gradient(const std::vector<double>& x) override { return {-x[0]}; }
  } f;
  by::NUTSOptions o;
  o.num_samples = 30, o.num_warmup = 20;
  const auto r = by::NUTS(o).sample(f, {0.0});
  EXPECT_EQ(r.warmup_samples.size(), 20u);
  EXPECT_EQ(r.warmup_step_size.size(), 20u);
  EXPECT_EQ(r.warmup_accept_stat.size(), 20u);
  EXPECT_EQ(r.warmup_tree_depth.size(), 20u);
  EXPECT_EQ(r.accept_stat.size(), 30u);
  EXPECT_DOUBLE_EQ(r.warmup_step_size[0], o.initial_step_size);
}
