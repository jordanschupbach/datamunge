/// @file classifier_plots.cpp
/// @brief Model-agnostic classifier evaluation figures (wrapper over the C API in
///        classifier_plots.h); the label strings, callbacks and RLayout assembly stay C++.

#include <datamunge/stats/classifier_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/classifier_plots.h>

#include <limits>
#include <memory>
#include <stdexcept>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {
namespace {

using graphics::RLayout;
using graphics::RPlot;
using graphics::detail::Builder;
using graphics::detail::TextArray;

/// @brief Releases library-allocated memory.
struct CFree {
  void operator()(void* p) const noexcept { datamunge_free(p); }
};

/// @brief Pointers to and lengths of each vector of @p v.
struct Ragged {
  std::vector<const double*> ptr;
  std::vector<std::size_t> len;
  explicit Ragged(const std::vector<std::vector<double>>& v) {
    ptr.reserve(v.size()), len.reserve(v.size());
    for (const auto& r : v) ptr.push_back(r.data()), len.push_back(r.size());
  }
};

/// @brief Row pointers and lengths of a count matrix.
struct CountRows {
  std::vector<const std::size_t*> ptr;
  std::vector<std::size_t> len;
  explicit CountRows(const std::vector<std::vector<std::size_t>>& v) {
    ptr.reserve(v.size()), len.reserve(v.size());
    for (const auto& r : v) ptr.push_back(r.data()), len.push_back(r.size());
  }
};

std::vector<double> vec(const double* p, std::size_t n) { return n ? std::vector<double>(p, p + n) : std::vector<double>(); }

RocCurve take(datamunge_stats_RocCurve& c) {
  RocCurve r;
  r.fpr = vec(c.fpr, c.size), r.tpr = vec(c.tpr, c.size), r.thresholds = vec(c.thresholds, c.size), r.auc = c.auc;
  return r;
}

datamunge_stats_RocCurveView view(const RocCurve& r) {
  return datamunge_stats_RocCurveView{r.fpr.data(), r.fpr.size(), r.tpr.data(), r.tpr.size(), r.auc};
}

/// @brief Trampoline state for a ProbabilityField (holds the last returned vector).
struct FieldState {
  const ProbabilityField* f;
  std::vector<double> last;
};

datamunge_status field_trampoline(void* user, double x, double y, const double** probs, std::size_t* k) noexcept {
  return base::guard([&] {
    auto& s = *static_cast<FieldState*>(user);
    s.last = (*s.f)(x, y);
    *probs = s.last.data(), *k = s.last.size();
  });
}

/// @brief Trampoline state for a FeatureClassifier (one feature vector reused between calls).
struct FeatureState {
  const FeatureClassifier* f;
  std::vector<double> point;
};

datamunge_status feature_trampoline(void* user, const double* features, std::size_t n, std::size_t* out) noexcept {
  return base::guard([&] {
    auto& s = *static_cast<FeatureState*>(user);
    s.point.assign(features, features + n);
    *out = (*s.f)(s.point);
  });
}

datamunge_status plane_trampoline(void* user, double x, double y, std::size_t* out) noexcept {
  return base::guard([&] { *out = (*static_cast<const PlaneClassifier*>(user))(x, y); });
}

} // namespace

std::vector<std::vector<double>> ConfusionMatrix::row_rates() const {
  const CountRows rows(counts);
  std::size_t total = 0;
  for (const auto l : rows.len) total += l;
  std::vector<double> flat(total);
  datamunge_stats_confusion_row_rates(rows.ptr.data(), rows.len.data(), rows.ptr.size(), flat.data());
  std::vector<std::vector<double>> r(counts.size());
  std::size_t o = 0;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    const auto first = flat.begin() + static_cast<std::ptrdiff_t>(o);
    r[i].assign(first, first + static_cast<std::ptrdiff_t>(rows.len[i]));
    o += rows.len[i];
  }
  return r;
}

double ConfusionMatrix::accuracy() const {
  const CountRows rows(counts);
  return datamunge_stats_confusion_accuracy(rows.ptr.data(), rows.len.data(), rows.ptr.size());
}

ConfusionMatrix confusion_matrix(const std::vector<std::string>& truth, const std::vector<std::string>& predicted,
                                 std::vector<std::string> labels) {
  const TextArray t(truth), p(predicted), l(labels);
  std::size_t k = 0;
  datamunge_text* lab = nullptr;
  std::size_t* cnt = nullptr;
  base::check(datamunge_stats_confusion_matrix(t.data(), t.size(), p.data(), p.size(), l.data(), l.size(), &k, &lab, &cnt));
  const std::unique_ptr<datamunge_text, CFree> lab_owner(lab);
  const std::unique_ptr<std::size_t, CFree> cnt_owner(cnt);
  ConfusionMatrix cm;
  cm.labels.reserve(k);
  for (std::size_t i = 0; i < k; ++i) cm.labels.push_back(graphics::detail::str(lab[i]));
  cm.counts.assign(k, std::vector<std::size_t>(k));
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < k; ++j) cm.counts[i][j] = cnt[i * k + j];
  return cm;
}

RPlot plot_confusion_matrix(const std::vector<std::string>& truth, const std::vector<std::string>& predicted, bool normalize,
                            std::vector<std::string> labels) {
  const TextArray t(truth), p(predicted), l(labels);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_confusion_matrix(b.c(), t.data(), t.size(), p.data(), p.size(), normalize, l.data(), l.size()));
  return plot;
}

RocCurve roc_curve(const std::vector<int>& truth, const std::vector<double>& scores) {
  datamunge_stats_RocCurve c{};
  base::check(datamunge_stats_roc_curve(truth.data(), truth.size(), scores.data(), scores.size(), &c));
  const std::unique_ptr<datamunge_stats_RocCurve, decltype(&datamunge_stats_RocCurve_free)> owner(&c, &datamunge_stats_RocCurve_free);
  return take(c);
}

std::size_t youden_index(const RocCurve& curve) {
  return datamunge_stats_youden_index(curve.fpr.data(), curve.fpr.size(), curve.tpr.data(), curve.tpr.size());
}

RPlot plot_roc(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores, const RocPlotOptions& options) {
  const Ragged s(scores);
  const TextArray names(options.names);
  const datamunge_stats_RocPlotOptions o{options.auc_ci, options.conf_level, options.band, options.mark_youden,
                                         options.operating_threshold.has_value(), options.operating_threshold.value_or(0.0)};
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_roc(b.c(), truth.data(), truth.size(), s.ptr.data(), s.len.data(), scores.size(),
                                       names.data(), names.size(), &o));
  return plot;
}

MulticlassRoc multiclass_roc(const std::vector<std::size_t>& truth, const std::vector<std::vector<double>>& probabilities,
                             const std::vector<std::string>& classes) {
  const Ragged p(probabilities);
  // A row count that differs from the label count reports like an empty input.
  const std::size_t n = truth.size() == probabilities.size() ? truth.size() : 0;
  datamunge_stats_MulticlassRoc c{};
  base::check(datamunge_stats_multiclass_roc(truth.data(), n, p.ptr.data(), p.len.data(), classes.size(), &c));
  const std::unique_ptr<datamunge_stats_MulticlassRoc, decltype(&datamunge_stats_MulticlassRoc_free)> owner(
      &c, &datamunge_stats_MulticlassRoc_free);
  MulticlassRoc out;
  out.classes = classes;
  for (std::size_t k = 0; k < c.classes; ++k) out.per_class.push_back(take(c.per_class[k]));
  out.micro = take(c.micro);
  out.macro_fpr = vec(c.macro_fpr, c.macro_size), out.macro_tpr = vec(c.macro_tpr, c.macro_size);
  out.macro_auc = c.macro_auc;
  return out;
}

RPlot plot_multiclass_roc(const MulticlassRoc& roc) {
  const TextArray classes(roc.classes);
  std::vector<datamunge_stats_RocCurveView> per;
  per.reserve(roc.per_class.size());
  for (const auto& r : roc.per_class) per.push_back(view(r));
  const auto micro = view(roc.micro);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_multiclass_roc(b.c(), classes.data(), classes.size(), per.data(), per.size(), &micro,
                                                  roc.macro_fpr.data(), roc.macro_fpr.size(), roc.macro_tpr.data(),
                                                  roc.macro_tpr.size(), roc.macro_auc));
  return plot;
}

PrCurve pr_curve(const std::vector<int>& truth, const std::vector<double>& scores) {
  datamunge_stats_PrCurve c{};
  base::check(datamunge_stats_pr_curve(truth.data(), truth.size(), scores.data(), scores.size(), &c));
  const std::unique_ptr<datamunge_stats_PrCurve, decltype(&datamunge_stats_PrCurve_free)> owner(&c, &datamunge_stats_PrCurve_free);
  PrCurve r;
  r.recall = vec(c.recall, c.size), r.precision = vec(c.precision, c.size), r.thresholds = vec(c.thresholds, c.size);
  r.average_precision = c.average_precision, r.prevalence = c.prevalence;
  return r;
}

RPlot plot_precision_recall(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                            const std::vector<std::string>& names) {
  const Ragged s(scores);
  const TextArray nm(names);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_precision_recall(b.c(), truth.data(), truth.size(), s.ptr.data(), s.len.data(),
                                                    scores.size(), nm.data(), nm.size()));
  return plot;
}

CalibrationCurve calibration_curve(const std::vector<int>& truth, const std::vector<double>& probability, std::size_t bins) {
  datamunge_stats_CalibrationCurve c{};
  base::check(datamunge_stats_calibration_curve(truth.data(), truth.size(), probability.data(), probability.size(), bins, &c));
  const std::unique_ptr<datamunge_stats_CalibrationCurve, decltype(&datamunge_stats_CalibrationCurve_free)> owner(
      &c, &datamunge_stats_CalibrationCurve_free);
  CalibrationCurve r;
  r.mean_predicted = vec(c.mean_predicted, c.size), r.observed = vec(c.observed, c.size);
  if (c.size) r.count.assign(c.count, c.count + c.size);
  r.lower = vec(c.lower, c.size), r.upper = vec(c.upper, c.size);
  r.ece = c.ece, r.brier = c.brier;
  return r;
}

RPlot plot_calibration(const std::vector<int>& truth, const std::vector<std::vector<double>>& probabilities,
                       const std::vector<std::string>& names, std::size_t bins) {
  const Ragged s(probabilities);
  const TextArray nm(names);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_calibration(b.c(), truth.data(), truth.size(), s.ptr.data(), s.len.data(),
                                               probabilities.size(), nm.data(), nm.size(), bins));
  return plot;
}

ThresholdCurve threshold_curve(const std::vector<int>& truth, const std::vector<double>& scores) {
  datamunge_stats_ThresholdCurve c{};
  base::check(datamunge_stats_threshold_curve(truth.data(), truth.size(), scores.data(), scores.size(), &c));
  const std::unique_ptr<datamunge_stats_ThresholdCurve, decltype(&datamunge_stats_ThresholdCurve_free)> owner(
      &c, &datamunge_stats_ThresholdCurve_free);
  ThresholdCurve t;
  t.thresholds = vec(c.thresholds, c.size), t.sensitivity = vec(c.sensitivity, c.size);
  t.specificity = vec(c.specificity, c.size), t.precision = vec(c.precision, c.size), t.f1 = vec(c.f1, c.size);
  return t;
}

RPlot plot_thresholds(const std::vector<int>& truth, const std::vector<double>& scores) {
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_thresholds(b.c(), truth.data(), truth.size(), scores.data(), scores.size()));
  return plot;
}

GainsCurve gains_curve(const std::vector<int>& truth, const std::vector<double>& scores) {
  datamunge_stats_GainsCurve c{};
  base::check(datamunge_stats_gains_curve(truth.data(), truth.size(), scores.data(), scores.size(), &c));
  const std::unique_ptr<datamunge_stats_GainsCurve, decltype(&datamunge_stats_GainsCurve_free)> owner(
      &c, &datamunge_stats_GainsCurve_free);
  GainsCurve g;
  g.share_targeted = vec(c.share_targeted, c.size), g.share_captured = vec(c.share_captured, c.size);
  g.lift = vec(c.lift, c.size);
  return g;
}

RLayout plot_gains_lift(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                        const std::vector<std::string>& names) {
  const Ragged s(scores);
  const TextArray nm(names);
  auto gains = RPlot::create();
  auto lift = RPlot::create();
  {
    Builder g(gains), l(lift);
    base::check(datamunge_stats_plot_gains_lift(g.c(), l.c(), truth.data(), truth.size(), s.ptr.data(), s.len.data(),
                                                scores.size(), nm.data(), nm.size()));
  }
  auto fig = RLayout::create(1, 2);
  fig.size(1100, 460).add(gains).add(lift).fit_panels();
  return fig;
}

RPlot plot_det(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
               const std::vector<std::string>& names) {
  const Ragged s(scores);
  const TextArray nm(names);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_det(b.c(), truth.data(), truth.size(), s.ptr.data(), s.len.data(), scores.size(),
                                       nm.data(), nm.size()));
  return plot;
}

KsSeparation ks_separation(const std::vector<int>& truth, const std::vector<double>& scores) {
  datamunge_stats_KsSeparation c{};
  base::check(datamunge_stats_ks_separation(truth.data(), truth.size(), scores.data(), scores.size(), &c));
  KsSeparation k;
  k.statistic = c.statistic, k.at_score = c.at_score;
  return k;
}

RPlot plot_ks(const std::vector<int>& truth, const std::vector<double>& scores) {
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_ks(b.c(), truth.data(), truth.size(), scores.data(), scores.size()));
  return plot;
}

RPlot plot_score_histograms(const std::vector<std::size_t>& truth, const std::vector<double>& scores,
                            const std::vector<std::string>& classes, std::size_t bins) {
  const TextArray cl(classes);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_score_histograms(b.c(), truth.data(), truth.size(), scores.data(), scores.size(),
                                                    cl.data(), cl.size(), bins));
  return plot;
}

DecisionCurve decision_curve(const std::vector<int>& truth, const std::vector<double>& probability, std::vector<double> thresholds) {
  datamunge_stats_DecisionCurve c{};
  base::check(datamunge_stats_decision_curve(truth.data(), truth.size(), probability.data(), probability.size(),
                                             thresholds.data(), thresholds.size(), &c));
  const std::unique_ptr<datamunge_stats_DecisionCurve, decltype(&datamunge_stats_DecisionCurve_free)> owner(
      &c, &datamunge_stats_DecisionCurve_free);
  DecisionCurve d;
  d.thresholds = vec(c.thresholds, c.size), d.net_benefit = vec(c.net_benefit, c.size), d.treat_all = vec(c.treat_all, c.size);
  return d;
}

RPlot plot_decision_curve(const std::vector<int>& truth, const std::vector<std::vector<double>>& probabilities,
                          const std::vector<std::string>& names) {
  const Ragged s(probabilities);
  const TextArray nm(names);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_decision_curve(b.c(), truth.data(), truth.size(), s.ptr.data(), s.len.data(),
                                                  probabilities.size(), nm.data(), nm.size()));
  return plot;
}

CostCurve cost_curve(const RocCurve& roc, std::size_t grid) {
  datamunge_stats_CostCurve c{};
  base::check(datamunge_stats_cost_curve(roc.fpr.data(), roc.fpr.size(), roc.tpr.data(), roc.tpr.size(), grid, &c));
  const std::unique_ptr<datamunge_stats_CostCurve, decltype(&datamunge_stats_CostCurve_free)> owner(
      &c, &datamunge_stats_CostCurve_free);
  CostCurve r;
  r.pc = vec(c.pc, c.size), r.envelope = vec(c.envelope, c.size), r.area = c.area;
  return r;
}

RPlot plot_cost_curve(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                      const std::vector<std::string>& names) {
  const Ragged s(scores);
  const TextArray nm(names);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_cost_curve(b.c(), truth.data(), truth.size(), s.ptr.data(), s.len.data(), scores.size(),
                                              nm.data(), nm.size()));
  return plot;
}

std::vector<ClassMetrics> class_metrics(const ConfusionMatrix& cm) {
  const std::size_t k = cm.labels.size();
  // Every row and column index below k is read (out of range was undefined before).
  if (cm.counts.size() < k) throw std::invalid_argument("class_metrics: counts must have a row and column per label");
  for (std::size_t c = 0; c < k; ++c)
    if (cm.counts[c].size() < k) throw std::invalid_argument("class_metrics: counts must have a row and column per label");
  const CountRows rows(cm.counts);
  std::vector<datamunge_stats_ClassMetrics> m(k);
  datamunge_stats_class_metrics(rows.ptr.data(), k, m.data());
  std::vector<ClassMetrics> out;
  out.reserve(k);
  for (std::size_t c = 0; c < k; ++c) out.push_back(ClassMetrics{cm.labels[c], m[c].precision, m[c].recall, m[c].f1, m[c].support});
  return out;
}

RPlot plot_class_metrics(const std::vector<std::string>& truth, const std::vector<std::string>& predicted) {
  const TextArray t(truth), p(predicted);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_class_metrics(b.c(), t.data(), t.size(), p.data(), p.size()));
  return plot;
}

RPlot plot_probability_surface(const ProbabilityField& probability, const std::array<double, 4>& box,
                               const ProbabilitySurfaceOptions& options) {
  FieldState state{&probability, {}};
  const datamunge_stats_ProbabilitySurfaceOptions o{options.class_index, options.resolution, options.levels.data(),
                                                    options.levels.size(), options.boundaries};
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_probability_surface(b.c(), &field_trampoline, &state, box.data(), &o));
  return plot;
}

RPlot plot_decision_regions_slice(const FeatureClassifier& classify, const std::vector<double>& base, std::size_t i,
                                  std::size_t j, const std::array<double, 4>& box,
                                  const std::vector<std::string>& class_names, std::size_t resolution,
                                  const std::vector<std::string>& feature_names) {
  FeatureState state{&classify, {}};
  const TextArray cl(class_names), fn(feature_names);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_decision_regions_slice(b.c(), &feature_trampoline, &state, base.data(), base.size(), i, j,
                                                          box.data(), cl.data(), cl.size(), resolution, fn.data(), fn.size()));
  return plot;
}

RPlot plot_decision_regions_pca(const std::vector<std::vector<double>>& data, const std::vector<std::size_t>& truth,
                                const FeatureClassifier& classify, const std::vector<std::string>& class_names,
                                std::size_t resolution) {
  FeatureState state{&classify, {}};
  const Ragged d(data);
  const TextArray cl(class_names);
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_decision_regions_pca(b.c(), d.ptr.data(), d.len.data(), data.size(), truth.data(),
                                                        truth.size(), &feature_trampoline, &state, cl.data(), cl.size(),
                                                        resolution));
  return plot;
}

RPlot plot_decision_regions(const PlaneClassifier& classify, const std::vector<double>& x, const std::vector<double>& y,
                            const std::vector<std::size_t>& truth, const std::vector<std::string>& class_names,
                            const DecisionRegionOptions& options) {
  const TextArray cl(class_names);
  datamunge_stats_DecisionRegionOptions o{};
  o.has_box = options.box.has_value();
  if (options.box)
    for (int k = 0; k < 4; ++k) o.box[k] = (*options.box)[static_cast<std::size_t>(k)];
  o.resolution = options.resolution;
  o.title = base::text(options.title), o.x_label = base::text(options.x_label), o.y_label = base::text(options.y_label);
  o.legend = options.legend;
  auto plot = RPlot::create();
  Builder b(plot);
  base::check(datamunge_stats_plot_decision_regions(b.c(), &plane_trampoline, const_cast<PlaneClassifier*>(&classify),
                                                    x.data(), x.size(), y.data(), y.size(), truth.data(), truth.size(),
                                                    cl.data(), cl.size(), &o));
  return plot;
}

RLayout plot_classifier_comparison(const std::vector<NamedPlaneClassifier>& classifiers, const std::vector<double>& x,
                                   const std::vector<double>& y, const std::vector<std::size_t>& truth,
                                   const std::vector<std::string>& class_names, const DecisionRegionOptions& options,
                                   std::size_t columns) {
  if (classifiers.empty()) throw std::invalid_argument("plot_classifier_comparison: no classifiers");
  if (columns == 0) throw std::invalid_argument("plot_classifier_comparison: columns must be at least 1");
  if (x.empty()) throw std::invalid_argument("plot_classifier_comparison: no points");
  auto o = options;
  if (!o.box) {
    std::array<double, 4> box{};
    base::check(datamunge_stats_decision_region_box(x.data(), x.size(), y.data(), y.size(), box.data()));
    o.box = box;
  }
  const std::size_t k = classifiers.size(), cols = std::min(k, columns), rows = (k + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t i = 0; i < k; ++i) {
    o.title = classifiers[i].name;
    o.legend = i == 0 && options.legend;
    layout.add(plot_decision_regions(classifiers[i].classify, x, y, truth, class_names, o));
  }
  layout.size(420 * cols, 400 * rows).fit_panels();
  return layout;
}

std::size_t add_misclassifications(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                                   const std::vector<std::size_t>& truth, const std::vector<std::size_t>& predicted) {
  std::size_t wrong = 0;
  Builder b(plot);
  base::check(datamunge_stats_add_misclassifications(b.c(), x.data(), x.size(), y.data(), y.size(), truth.data(), truth.size(),
                                                     predicted.data(), predicted.size(), &wrong));
  return wrong;
}

} // namespace datamunge::stats
