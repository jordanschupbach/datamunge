/// @file stats_multivariate_plots_tests.cpp
/// @brief Checks multivariate figures (PCA, factor analysis) against direct computations.

#include <datamunge/stats/multivariate_plots.hpp>

#include <datamunge/random/distributions.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace s = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;
using datamunge::dstruct::DataFrame;
using datamunge::linalg::DenseMatrix;

namespace {

const datamunge::graphics::DataSeries& nth(const datamunge::graphics::Plot& p, Kind k, std::size_t skip = 0) {
  for (const auto& sr : p.series())
    if (sr.kind == k && skip-- == 0) return sr;
  throw std::runtime_error("series not found");
}

/// Four correlated columns driven by two latent variables, plus independent noise.
DataFrame correlated(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> z;
  std::vector<double> a, b, c, d;
  for (std::size_t i = 0; i < n; ++i) {
    const double u = z(rng), v = z(rng);
    a.push_back(2 * u + 0.3 * z(rng));
    b.push_back(u + 0.4 * z(rng));
    c.push_back(v + 0.3 * z(rng));
    d.push_back(3 * v - u + 0.5 * z(rng));
  }
  DataFrame f;
  f.add_column("a", a);
  f.add_column("b", b);
  f.add_column("c", c);
  f.add_column("d", d);
  return f;
}

double correlation(const std::vector<double>& x, const std::vector<double>& y) {
  const double n = static_cast<double>(x.size());
  const double mx = std::accumulate(x.begin(), x.end(), 0.0) / n, my = std::accumulate(y.begin(), y.end(), 0.0) / n;
  double sxy = 0, sxx = 0, syy = 0;
  for (std::size_t i = 0; i < x.size(); ++i)
    sxy += (x[i] - mx) * (y[i] - my), sxx += (x[i] - mx) * (x[i] - mx), syy += (y[i] - my) * (y[i] - my);
  return sxy / std::sqrt(sxx * syy);
}

} // namespace

TEST(MultivariatePlots, CorrelationsMatchVariableScoreCorrelations) {
  const auto data = correlated(80, 1);
  for (const bool scale : {true, false}) {
    const s::PCA pca(data, {"a", "b", "c", "d"}, {.scale = scale});
    const auto r = s::pca_correlations(pca);
    for (std::size_t j = 0; j < 4; ++j)
      for (std::size_t k = 0; k < 4; ++k)
        EXPECT_NEAR(r(j, k), correlation(data.get_column<double>(pca.feature_names()[j]).values(), pca.component_scores(k)), 1e-9);
  }
}

TEST(MultivariatePlots, BiplotScalings) {
  const auto data = correlated(60, 2);
  const s::PCA pca(data, {"a", "b", "c", "d"});
  const auto corr = s::plot_biplot(pca, {}, s::BiplotScaling::correlation);
  const auto& pts = nth(corr, Kind::Scatter);
  double ss = 0;
  for (double v : pts.x) ss += v * v;
  EXPECT_NEAR(ss / 59.0, 1.0, 1e-9);  // standardized scores
  const auto distance_plot = s::plot_biplot(pca);
  EXPECT_EQ(nth(distance_plot, Kind::Scatter).x, pca.component_scores(0));
}

TEST(MultivariatePlots, ExplainedVarianceReferences) {
  const auto data = correlated(120, 3);
  const s::PCA pca(data, {"a", "b", "c", "d"});
  const auto e = s::explained_variance(pca, 100, 0.95, 4);
  EXPECT_NEAR(std::accumulate(e.broken_stick.begin(), e.broken_stick.end(), 0.0), 1.0, 1e-12);
  EXPECT_NEAR(e.broken_stick[3], 0.25 / 4, 1e-12);
  // Two latent variables: parallel analysis keeps two components; permuted eigenvalues of
  // standardized data stay near one.
  EXPECT_EQ(e.retained_parallel, 2u);
  for (double v : e.parallel) EXPECT_LT(std::abs(v - 1.0), 0.6);
  const auto layout = s::plot_explained_variance(e);
  EXPECT_EQ(nth(layout.panel(1), Kind::Line).y, e.cumulative);
  // Independent columns: nothing exceeds the parallel reference by much.
  std::mt19937_64 rng(5);
  std::normal_distribution<double> z;
  DataFrame noise;
  for (const char* c : {"p", "q", "r", "t"}) {
    std::vector<double> v(200);
    for (auto& x : v) x = z(rng);
    noise.add_column(c, v);
  }
  EXPECT_EQ(s::explained_variance(s::PCA(noise, {"p", "q", "r", "t"}), 100, 0.95, 6).retained_parallel, 0u);
}

TEST(MultivariatePlots, OutlierMapDistances) {
  auto data = correlated(50, 7);
  const s::PCA pca(data, {"a", "b", "c", "d"});
  const auto d = s::pca_distances(pca, 2, 0.975);
  EXPECT_NEAR(d.score_cutoff, std::sqrt(datamunge::random::chi_squared_quantile(0.975, 2)), 1e-12);
  // Score distance is the Mahalanobis distance of the first two scores; the squared total
  // distance splits into the subspace and orthogonal parts.
  const auto& t = pca.scores();
  const auto& ev = pca.explained_variance();
  for (std::size_t i = 0; i < 50; ++i) {
    EXPECT_NEAR(d.score[i] * d.score[i], t(i, 0) * t(i, 0) / ev[0] + t(i, 1) * t(i, 1) / ev[1], 1e-9);
    EXPECT_NEAR(d.orthogonal[i] * d.orthogonal[i], t(i, 2) * t(i, 2) + t(i, 3) * t(i, 3), 1e-9);
  }
  const auto plot = s::plot_pca_outliers(d);
  EXPECT_TRUE(plot.subtitle_text().starts_with("2 components;"));
}

TEST(MultivariatePlots, FactorSolutionsAreStandardized) {
  const DenseMatrix<double> l(6, 2, std::vector<double>{.8, 0, .7, 0, .6, 0, 0, .8, 0, .7, 0, .6});
  const auto data = s::factor_model_sample(l, {.36, .51, .64, .36, .51, .64}, 2000, 11);
  const s::FactorAnalysis fa(data, {"v1", "v2", "v3", "v4", "v5", "v6"});
  const auto sol = s::factor_solution(fa);
  for (std::size_t j = 0; j < 6; ++j) {
    double h = 0;
    for (std::size_t a = 0; a < 2; ++a) h += sol.loadings(j, a) * sol.loadings(j, a);
    EXPECT_NEAR(h + sol.uniquenesses[j], 1.0, 1e-9);
  }
  const auto svg = s::plot_factor_diagram(sol).to_svg();
  EXPECT_NE(svg.find(std::format("{:.2f}", sol.uniquenesses[0])), std::string::npos);
  // Oblique: uniqueness = 1 - diag(P Phi P').
  const auto ob = s::oblimin(fa.loadings());
  const auto os = s::factor_solution(ob, fa.feature_names());
  EXPECT_NEAR(os.uniquenesses[0], sol.uniquenesses[0], 1e-6);  // rotation keeps communalities
  const auto rot = s::plot_rotation_comparison(fa.loadings(), fa.feature_names());
  ASSERT_EQ(rot.panel_count(), 4u);
  EXPECT_TRUE(rot.panel(2).subtitle_text().starts_with("factor correlation"));
  const auto vm = s::varimax_rotation(fa.loadings());
  for (std::size_t j = 0; j < 6; ++j)
    EXPECT_NEAR(vm(j, 0) * vm(j, 0) + vm(j, 1) * vm(j, 1), fa.communalities()[j], 1e-9);
}

namespace {

/// Three groups in two dimensions with shifted means.
struct Groups {
  DenseMatrix<double> x;
  std::vector<std::string> labels;
};

Groups three_groups(std::size_t per, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> z;
  Groups g{DenseMatrix<double>(3 * per, 2), {}};
  const double mx[]{0, 2.5, 1}, my[]{0, 0.5, 2.5};
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t i = 0; i < per; ++i) {
      const std::size_t r = c * per + i;
      const double u = z(rng), v = z(rng);
      g.x(r, 0) = mx[c] + u;
      g.x(r, 1) = my[c] + 0.6 * u + 0.8 * v;
      g.labels.push_back(std::string(1, static_cast<char>('a' + c)));
    }
  return g;
}

} // namespace

TEST(MultivariatePlots, CanonicalCorrelationPanelsUseScores) {
  std::mt19937_64 rng(8);
  std::normal_distribution<double> z;
  DenseMatrix<double> x(60, 3), y(60, 2);
  for (std::size_t i = 0; i < 60; ++i) {
    const double l = z(rng);
    x(i, 0) = l + 0.5 * z(rng), x(i, 1) = z(rng), x(i, 2) = -l + z(rng);
    y(i, 0) = l + 0.7 * z(rng), y(i, 1) = z(rng);
  }
  const auto fit = s::canonical_correlation(x, y);
  const auto layout = s::plot_canonical_correlation(fit, {"x1", "x2", "x3"}, {"y1", "y2"}, 2);
  ASSERT_EQ(layout.panel_count(), 4u);
  const auto& pts = nth(layout.panel(0), Kind::Scatter);
  for (std::size_t i = 0; i < 60; ++i) EXPECT_DOUBLE_EQ(pts.y[i], fit.y_scores(i, 0));
  EXPECT_EQ(layout.panel(1).title_text(), "Canonical pair 2");
}

TEST(MultivariatePlots, DiscriminantRegionsAndGrid) {
  const auto g = three_groups(30, 9);
  const auto lda = s::fit_regularized_discriminant(g.x, g.labels, {.pooling = 1});
  const auto plot = s::plot_discriminant_regions(g.x, g.labels, [&](const DenseMatrix<double>& m) { return lda.predict(m).class_label; }, {"u", "v"});
  const auto fitted = lda.predict(g.x).class_label;
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < 90; ++i) wrong += fitted[i] != g.labels[i];
  EXPECT_TRUE(plot.subtitle_text().starts_with(std::format("training error {:.1f}%", 100.0 * wrong / 90)));
  // The 95% ellipse of class a: (p - m)' S^-1 (p - m) = chi2_2(0.95) on the drawn curve.
  const auto& curve = *std::ranges::find_if(plot.series(), [](const auto& sr) { return sr.kind == Kind::Line; });
  double mx = 0, my = 0, sxx = 0, sxy = 0, syy = 0;
  for (std::size_t i = 0; i < 30; ++i) mx += g.x(i, 0) / 30, my += g.x(i, 1) / 30;
  for (std::size_t i = 0; i < 30; ++i)
    sxx += std::pow(g.x(i, 0) - mx, 2) / 29, syy += std::pow(g.x(i, 1) - my, 2) / 29, sxy += (g.x(i, 0) - mx) * (g.x(i, 1) - my) / 29;
  const double det = sxx * syy - sxy * sxy;
  for (std::size_t k = 0; k < curve.x.size(); k += 17) {
    const double a = curve.x[k] - mx, b = curve.y[k] - my;
    EXPECT_NEAR((syy * a * a - 2 * sxy * a * b + sxx * b * b) / det, datamunge::random::chi_squared_quantile(0.95, 2), 1e-8);
  }
  const auto grid = s::discriminant_grid(g.x, g.labels, {0, 0.5, 1}, {0, 0.5}, 5, 3);
  ASSERT_EQ(grid.error.size(), 3u);
  for (const auto& r : grid.error)
    for (double e : r) EXPECT_TRUE(e >= 0 && e <= 1);
  const double best = grid.error[grid.best_pooling][grid.best_shrinkage];
  for (const auto& r : grid.error)
    for (double e : r) EXPECT_GE(e, best);
  EXPECT_TRUE(s::plot_discriminant_grid(grid).subtitle_text().starts_with("smallest error"));
}

TEST(MultivariatePlots, HeErrorEllipseAndSimultaneousIntervals) {
  const auto g = three_groups(20, 10);
  const auto he = s::plot_he(g.x, g.labels, {"u", "v"});
  const auto& error = nth(he, Kind::Line);
  // Within-group covariance (divisor n - g) defines the error ellipse around the grand mean.
  double gx = 0, gy = 0, m[3][2]{};
  for (std::size_t i = 0; i < 60; ++i) gx += g.x(i, 0) / 60, gy += g.x(i, 1) / 60, m[i / 20][0] += g.x(i, 0) / 20, m[i / 20][1] += g.x(i, 1) / 20;
  double exx = 0, exy = 0, eyy = 0;
  for (std::size_t i = 0; i < 60; ++i) {
    const double a = g.x(i, 0) - m[i / 20][0], b = g.x(i, 1) - m[i / 20][1];
    exx += a * a / 57, exy += a * b / 57, eyy += b * b / 57;
  }
  const double det = exx * eyy - exy * exy;
  for (std::size_t k = 0; k < error.x.size(); k += 13) {
    const double a = error.x[k] - gx, b = error.y[k] - gy;
    EXPECT_NEAR((eyy * a * a - 2 * exy * a * b + exx * b * b) / det, 1.0, 1e-8);
  }
  // Simultaneous T^2 half-width: sqrt(p nu/(nu-p+1) F) * se.
  DenseMatrix<double> a(20, 2), b(20, 2);
  for (std::size_t i = 0; i < 20; ++i)
    for (std::size_t j = 0; j < 2; ++j) a(i, j) = g.x(i, j), b(i, j) = g.x(20 + i, j);
  const auto md = s::plot_mean_differences(a, b, {"u", "v"});
  const auto& t2 = nth(md, Kind::Segment);
  double ma = 0, mb = 0, ss = 0;
  for (std::size_t i = 0; i < 20; ++i) ma += a(i, 0) / 20, mb += b(i, 0) / 20;
  for (std::size_t i = 0; i < 20; ++i) ss += std::pow(a(i, 0) - ma, 2) + std::pow(b(i, 0) - mb, 2);
  const double se = std::sqrt(ss / 38 * (2.0 / 20));
  const double crit = std::sqrt(2.0 * 38 / 37 * datamunge::random::f_quantile(0.95, 2, 37));
  // Variable u is drawn on the top row (index 1 of the reversed rows).
  EXPECT_NEAR(t2.x[2], ma - mb - crit * se, 1e-10);
  EXPECT_NEAR(t2.x[3], ma - mb + crit * se, 1e-10);
}

TEST(MultivariatePlots, MahalanobisAndPcoa) {
  const auto g = three_groups(20, 11);
  const auto layout = s::plot_mahalanobis(g.x);
  const auto& pts = nth(layout.panel(0), Kind::Scatter);
  double sum = 0;
  for (double d : pts.x) sum += d * d;
  EXPECT_NEAR(sum, 59.0 * 2, 1e-8);  // sum of squared Mahalanobis distances = (n-1) p
  // Repeated labels become groups: one scatter series per group covering every row.
  const auto grouped = s::plot_mahalanobis(g.x, g.labels);
  std::size_t series = 0, rows = 0;
  for (const auto& d : grouped.panel(0).series())
    if (d.kind == Kind::Scatter) ++series, rows += d.x.size();
  EXPECT_EQ(series, 3u);
  EXPECT_EQ(rows, 60u);
  DenseMatrix<double> dist(60, 60, 0.0);
  for (std::size_t i = 0; i < 60; ++i)
    for (std::size_t j = 0; j < 60; ++j) dist(i, j) = std::hypot(g.x(i, 0) - g.x(j, 0), g.x(i, 1) - g.x(j, 1));
  const auto disp = s::dispersion_test(dist, g.labels, {.permutations = 99});
  const auto perm = s::permanova(dist, {s::factor_term("group", g.labels)}, {.permutations = 99});
  const auto plot = s::plot_pcoa(disp, g.labels, perm);
  EXPECT_TRUE(plot.subtitle_text().starts_with("PERMANOVA R²"));
  // Spider lines start at each group's centroid in the plane.
  const auto& spider = nth(plot, Kind::Segment);
  double cx = 0;
  for (std::size_t i = 0; i < 20; ++i) cx += disp.coordinates(i, 0) / 20;
  EXPECT_NEAR(spider.x[0], cx, 1e-12);
}
