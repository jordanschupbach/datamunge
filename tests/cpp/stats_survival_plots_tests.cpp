/// @file stats_survival_plots_tests.cpp
/// @brief Checks survival figures against the estimators they draw.

#include <datamunge/stats/survival_plots.hpp>

#include <datamunge/stats/nelson_aalen.hpp>
#include <datamunge/stats/rmst.hpp>
#include <datamunge/stats/survival_accuracy.hpp>
#include <datamunge/stats/survival_tests.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <format>
#include <random>

namespace s = datamunge::stats;
namespace g = datamunge::graphics;
using datamunge::linalg::DenseMatrix;
using Kind = g::DataSeries::Kind;

namespace {

template <class P>
const g::DataSeries& find(const P& p, Kind kind, const std::string& label) {
  for (const auto& d : p.series())
    if (d.kind == kind && d.label == label) return d;
  throw std::runtime_error("series not found: " + label);
}

struct Data {
  std::vector<s::SurvivalObservation> obs;
  std::vector<int> group;
  DenseMatrix<double> x;
};

Data simulate(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::exponential_distribution<double> e(1.0);
  std::normal_distribution<double> z;
  Data d{{}, {}, DenseMatrix<double>(n, 2)};
  for (std::size_t i = 0; i < n; ++i) {
    const int grp = static_cast<int>(i % 2);
    const double age = z(rng);
    d.x(i, 0) = grp, d.x(i, 1) = age;
    const double t = e(rng) / std::exp(0.7 * grp + 0.4 * age), c = 3 * e(rng);
    d.obs.push_back({std::min(t, c), t <= c});
    d.group.push_back(grp);
  }
  return d;
}

std::vector<s::CountingRecord> records(const Data& d) {
  std::vector<s::CountingRecord> r;
  for (const auto& o : d.obs) r.push_back({0, o.time, o.event});
  return r;
}

} // namespace

TEST(SurvivalPlots, KaplanMeierCurvesRiskTableAndLogRank) {
  const auto d = simulate(120, 3);
  const auto plot = s::plot_survival_curves(d.obs, d.group, {"A", "B"});
  std::vector<s::SurvivalObservation> a;
  for (std::size_t i = 0; i < d.obs.size(); ++i)
    if (d.group[i] == 0) a.push_back(d.obs[i]);
  const auto km = s::kaplan_meier(a);
  const auto& line = find(plot, Kind::Line, "A");
  for (std::size_t i = 0; i < km.points.size(); ++i) EXPECT_DOUBLE_EQ(line.y[2 * (i + 1)], km.points[i].survival);
  const auto& at_start = find(plot, Kind::Text, std::to_string(a.size()));
  EXPECT_DOUBLE_EQ(at_start.x[0], 0.0);
  const auto test = s::survival_group_test(d.obs, d.group);
  EXPECT_TRUE(plot.subtitle_text().contains(std::format("χ² = {:.2f}", test.chi_square)));
}

TEST(SurvivalPlots, CumulativeHazardFollowsNelsonAalen) {
  const auto d = simulate(80, 4);
  const auto layout = s::plot_cumulative_hazard(d.obs);
  const auto est = s::nelson_aalen(d.obs);
  const auto& line = find(layout.panel(0), Kind::Line, "All");
  for (std::size_t i = 0; i < est.size(); ++i) EXPECT_DOUBLE_EQ(line.y[2 * (i + 1)], est[i].cumulative_hazard);
  EXPECT_EQ(layout.panel_count(), 2u);
}

TEST(SurvivalPlots, CoxForestSchoenfeldAndResiduals) {
  const auto d = simulate(200, 5);
  const auto r = records(d);
  const auto fit = s::fit_cox_counting(r, d.x);
  const auto forest = s::plot_hazard_ratios(fit.coefficients, fit.standard_errors, {"group", "age"});
  EXPECT_TRUE(forest.to_svg().contains(std::format("{:.2f} (", std::exp(fit.coefficients[0]))));
  const auto zph = s::test_proportional_hazards(r, d.x, fit);
  const auto sch = s::plot_schoenfeld(zph, fit, {"group", "age"});
  EXPECT_TRUE(sch.panel(1).subtitle_text().contains(std::format("χ² = {:.2f}", zph.terms[1].statistic)));
  // Martingale residuals sum to zero (no ties), and the panel draws them.
  const auto res = s::cox_residuals(r, d.x, fit);
  double sum = 0;
  for (double m : res.martingale) sum += m;
  EXPECT_NEAR(sum, 0.0, 1e-8);
  for (std::size_t i = 0; i < r.size(); ++i) {
    EXPECT_LE(res.martingale[i], 1.0);
    EXPECT_EQ(res.deviance[i] >= 0, res.martingale[i] >= 0);
  }
  const auto rp = s::plot_cox_residuals(r, d.x, fit, {"group", "age"});
  EXPECT_EQ(rp.panel_count(), 3u);
  bool drawn = false;
  for (const auto& sr : rp.panel(1).series())
    if (sr.kind == Kind::Scatter && sr.y == res.martingale) drawn = true;
  EXPECT_TRUE(drawn);
  const auto adj = s::plot_adjusted_survival(fit, {{0, 0}, {1, 0}}, {"control", "treated"}, 2.0);
  const auto& tr = find(adj, Kind::Line, "treated");
  const double t1 = fit.baselines[0].event_times[0];
  EXPECT_DOUBLE_EQ(tr.y[2], fit.predict_survival(t1, {1, 0}));
  std::vector<std::vector<double>> rows;
  for (std::size_t i = 0; i < d.x.rows(); ++i) rows.push_back({d.x(i, 0), d.x(i, 1)});
  const auto ph = s::cox_ph(d.obs, rows);
  const auto ph_plot = s::plot_adjusted_survival(ph, {{0, 1}}, {"one"}, 2.0);
  const auto& c = find(ph_plot, Kind::Line, "one");
  EXPECT_DOUBLE_EQ(c.y[4], ph.predict_survival(ph.event_times[1], {0, 1}));
}

TEST(SurvivalPlots, AftCurvesAndResidualCheck) {
  std::mt19937_64 rng(6);
  std::weibull_distribution<double> w(1.5, 1.0);
  std::vector<s::CensoredTime> t;
  DenseMatrix<double> x(400, 1);
  for (std::size_t i = 0; i < 400; ++i) {
    x(i, 0) = static_cast<double>(i % 2);
    const double v = w(rng) * std::exp(0.5 * x(i, 0));
    t.push_back(v < 2.5 ? s::CensoredTime::exact(v) : s::CensoredTime::right(2.5));
  }
  const auto fit = s::fit_aft(t, x);
  const auto curves = s::plot_adjusted_survival(fit, {{0}, {1}}, {"a", "b"}, 4);
  const auto& line = find(curves, Kind::Line, "b");
  EXPECT_NEAR(line.y[100], fit.predict_survival(line.x[100], {1}), 1e-12);
  const auto check = s::plot_aft_check(fit, t, x);
  double worst = 0;
  for (const auto& sr : check.panel(1).series())
    if (sr.kind == Kind::Scatter)
      for (std::size_t i = 0; i < sr.x.size(); ++i)
        if (sr.x[i] > -3) worst = std::max(worst, std::abs(sr.y[i] - sr.x[i]));
  EXPECT_LT(worst, 0.35); // Weibull errors fit Weibull data: points on the identity line
}

TEST(SurvivalPlots, CompetingRisksAndMultistate) {
  std::mt19937_64 rng(7);
  std::exponential_distribution<double> e(1.0);
  std::vector<s::CompetingRiskObservation> o;
  std::vector<int> grp;
  for (int i = 0; i < 200; ++i) {
    const double a = e(rng) / (i % 2 ? 2.0 : 1.0), b = 2 * e(rng), c = 3 * e(rng);
    const double m = std::min({a, b, c});
    o.push_back({m, m == c ? 0 : m == a ? 1 : 2});
    grp.push_back(i % 2);
  }
  const auto layout = s::plot_cumulative_incidence(o, grp, {"relapse", "death"}, {"A", "B"});
  std::vector<s::CompetingRiskObservation> oa;
  for (std::size_t i = 0; i < o.size(); ++i)
    if (grp[i] == 0) oa.push_back(o[i]);
  const auto ci = s::cumulative_incidence(oa);
  const auto& line = find(layout.panel(0), Kind::Line, "A");
  EXPECT_DOUBLE_EQ(line.y[2 * ci.times.size()], ci.probabilities(ci.times.size() - 1, 1));
  const auto gray = s::gray_test(o, grp);
  EXPECT_TRUE(layout.panel(gray[0].cause - 1).subtitle_text().contains(std::format("{:.2f}", gray[0].statistic)));
  EXPECT_EQ(s::plot_cumulative_incidence(o, grp, {"relapse", "death"}, {"A", "B"}, true).panel_count(), 2u);

  const std::vector<s::MultiStateRecord> r{{0, 1, 0, 1, 1}, {1, 2, 1, 2, 1}, {0, 3, 0, 2, 2}, {0, 2, 0, 1, 3}, {2, 4, 1, 1, 3}};
  const auto svg = s::plot_multistate_diagram(r, {"healthy", "ill", "dead"}, {{0, 0}, {5, 2}, {10, 0}}).to_svg();
  EXPECT_TRUE(svg.contains(">2<")); // healthy → ill twice
  const auto aj = s::aalen_johansen(r, 3);
  const auto occ = s::plot_state_occupation(aj, {"healthy", "ill", "dead"});
  // The top band reaches 1 at every time.
  const auto& top = occ.series()[2];
  for (double v : top.y) EXPECT_LE(v, 1.0 + 1e-12);
  EXPECT_NEAR(*std::ranges::max_element(top.y), 1.0, 1e-12);
}

TEST(SurvivalPlots, RestrictedMeanAndTurnbull) {
  const auto d = simulate(160, 8);
  const auto plot = s::plot_rmst(d.obs, d.group, {"A", "B"}, 1.5);
  const auto cmp = s::rmst_compare(d.obs, d.group, 1.5);
  EXPECT_NO_THROW((void)find(plot, Kind::Line, std::format("A: RMST {:.2f}", cmp.arms[0].rmst)));
  EXPECT_TRUE(plot.subtitle_text().contains(std::format("difference {:.2f}", cmp.difference.estimate)));
  EXPECT_THROW((void)s::plot_rmst(d.obs, {}, {"A", "B"}, 1.5), std::invalid_argument);
  // The shaded area under group A's curve is its restricted mean (shoelace formula).
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Polygon) {
      double area = 0;
      for (std::size_t i = 0; i < sr.x.size(); ++i) {
        const std::size_t j = (i + 1) % sr.x.size();
        area += sr.x[i] * sr.y[j] - sr.x[j] * sr.y[i];
      }
      EXPECT_NEAR(std::abs(area) / 2, cmp.arms[0].rmst, 1e-10);
      break;
    }

  using C = s::CensoredTime;
  const auto e = s::turnbull({C::interval(0, 2), C::interval(1, 3), C::right(2), C::interval(2, 4), C::exact(5), C::interval(3, 6)});
  const auto tp = s::plot_turnbull(e);
  std::size_t k = 0;
  for (const auto& sr : tp.series())
    if (sr.kind == Kind::Polygon) {
      const auto [lo, hi] = std::ranges::minmax(sr.y);
      EXPECT_NEAR(hi - lo, e.intervals[k++].mass, 1e-12);
    }
  EXPECT_EQ(k, e.intervals.size());
}

TEST(SurvivalPlots, AccuracyFigures) {
  const auto d = simulate(300, 9);
  std::vector<double> marker(d.obs.size());
  for (std::size_t i = 0; i < marker.size(); ++i) marker[i] = 0.7 * d.x(i, 0) + 0.4 * d.x(i, 1);
  const auto roc = s::plot_time_dependent_roc(d.obs, marker, {0.5, 1.0});
  DenseMatrix<double> risk(marker.size(), 1);
  for (std::size_t i = 0; i < marker.size(); ++i) risk(i, 0) = marker[i];
  const double auc = s::time_dependent_auc(d.obs, risk, {1.0}).auc[0];
  const auto& curve = find(roc.panel(0), Kind::Line, std::format("t = 1: AUC {:.3f}", auc));
  double area = 0; // trapezoid rule; ties give the half credit time_dependent_auc() uses
  for (std::size_t i = 1; i < curve.x.size(); ++i) area += (curve.x[i] - curve.x[i - 1]) * (curve.y[i] + curve.y[i - 1]) / 2;
  EXPECT_NEAR(area, auc, 1e-12);
  EXPECT_DOUBLE_EQ(curve.y.back(), 1.0);

  // Calibration: the lowest group's point is the Kaplan–Meier estimate of its subjects.
  std::vector<double> pred(marker.size());
  for (std::size_t i = 0; i < pred.size(); ++i) pred[i] = std::exp(-std::exp(marker[i]));
  const auto cal = s::plot_survival_calibration(d.obs, pred, 1.0, 5);
  std::vector<std::size_t> order(pred.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::ranges::stable_sort(order, {}, [&](std::size_t i) { return pred[i]; });
  std::vector<s::SurvivalObservation> low;
  for (std::size_t k = 0; k < pred.size() / 5; ++k) low.push_back(d.obs[order[k]]);
  double km = 1;
  for (const auto& p : s::kaplan_meier(low).points)
    if (p.time <= 1.0) km = p.survival;
  EXPECT_DOUBLE_EQ(find(cal, Kind::Scatter, "Kaplan–Meier by group").y[0], km);

  const std::vector<double> grid{0.25, 0.5, 0.75, 1.0};
  DenseMatrix<double> surv(pred.size(), grid.size());
  for (std::size_t i = 0; i < pred.size(); ++i)
    for (std::size_t k = 0; k < grid.size(); ++k) surv(i, k) = std::exp(-grid[k] * std::exp(marker[i]));
  const auto b = s::brier_score(d.obs, surv, grid);
  const auto pe = s::plot_prediction_error(d.obs, {surv}, {"model"}, grid);
  EXPECT_EQ(find(pe, Kind::Line, std::format("model (IBS {:.3f})", b.integrated)).y, b.brier);
}

TEST(SurvivalPlots, RecurrentEvents) {
  std::mt19937_64 rng(10);
  std::vector<s::CountingRecord> r;
  std::vector<int> id, grp;
  std::size_t events = 0;
  for (int i = 0; i < 40; ++i) {
    const double rate = i % 2 ? 0.5 : 1.0, end = 3;
    double t = 0;
    while (true) {
      const double next = t + std::exponential_distribution<double>(rate)(rng);
      const bool ev = next < end;
      r.push_back({t, ev ? next : end, ev});
      id.push_back(i), grp.push_back(i % 2);
      events += ev;
      if (!ev) break;
      t = next;
    }
  }
  const auto fig = s::plot_recurrent_events(r, id, grp, {"high", "low"});
  std::size_t dots = 0;
  for (const auto& sr : fig.panel(0).series())
    if (sr.kind == Kind::Scatter && !sr.label.empty()) dots += sr.x.size();
  EXPECT_EQ(dots, events);
  std::vector<s::SurvivalObservation> obs;
  s::NelsonAalenOptions opt;
  for (std::size_t i = 0; i < r.size(); ++i)
    if (grp[i] == 0) obs.push_back({r[i].stop, r[i].event}), opt.entry.push_back(r[i].start);
  const auto na = s::nelson_aalen(obs, opt);
  const auto& line = find(fig.panel(1), Kind::Line, "high");
  for (std::size_t i = 0; i < na.size(); ++i) EXPECT_DOUBLE_EQ(line.y[2 * (i + 1)], na[i].cumulative_hazard);
  // 20 subjects at rate 1 over (0, 3]: about 3 events each.
  EXPECT_NEAR(na.back().cumulative_hazard, 3.0, 0.8);
}
