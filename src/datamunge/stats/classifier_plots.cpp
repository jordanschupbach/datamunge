/// @file classifier_plots.cpp
/// @brief Model-agnostic classifier evaluation figures.

#include <datamunge/stats/classifier_plots.hpp>

#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/delong.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {
namespace {

using graphics::RGBA;
using graphics::RPlot;

/// @brief Validates 0/1 labels against finite scores of the same length.
/// @param truth Labels.
/// @param scores Scores.
/// @param who Function name for messages.
/// @param need_both Require both classes to be present.
/// @throws std::invalid_argument On any violation.
void require_binary(const std::vector<int>& truth, const std::vector<double>& scores, const char* who, bool need_both = true) {
  if (truth.size() != scores.size() || truth.empty())
    throw std::invalid_argument(std::string(who) + ": truth and scores must be nonempty and equally long");
  std::size_t pos = 0;
  for (std::size_t i = 0; i < truth.size(); ++i) {
    if (truth[i] != 0 && truth[i] != 1) throw std::invalid_argument(std::string(who) + ": labels must be 0 or 1");
    if (!std::isfinite(scores[i])) throw std::invalid_argument(std::string(who) + ": scores must be finite");
    pos += truth[i] == 1;
  }
  if (need_both && (pos == 0 || pos == truth.size()))
    throw std::invalid_argument(std::string(who) + ": need both positive and negative observations");
  if (!need_both && pos == 0) throw std::invalid_argument(std::string(who) + ": need at least one positive observation");
}

/// @brief Distinct-score groups in decreasing score order with their positive and negative counts.
struct ScoreGroup {
  double score;     ///< Shared score.
  std::size_t pos;  ///< Positives with this score.
  std::size_t neg;  ///< Negatives with this score.
};

/// @brief Groups observations by distinct score, highest first.
/// @param truth Labels 0/1.
/// @param scores Scores.
/// @return Groups in decreasing score order.
std::vector<ScoreGroup> groups_desc(const std::vector<int>& truth, const std::vector<double>& scores) {
  std::vector<std::size_t> idx(truth.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::ranges::sort(idx, [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
  std::vector<ScoreGroup> g;
  for (const auto i : idx) {
    if (g.empty() || g.back().score != scores[i]) g.push_back({scores[i], 0, 0});
    (truth[i] ? g.back().pos : g.back().neg) += 1;
  }
  return g;
}

/// @brief Wilson score interval for a binomial proportion.
/// @param successes Successes.
/// @param n Trials (0 gives [0, 1]).
/// @param z Normal quantile.
/// @return {lower, upper}.
std::array<double, 2> wilson(double successes, double n, double z) {
  if (n <= 0) return {0.0, 1.0};
  const double p = successes / n, z2 = z * z;
  const double centre = (p + z2 / (2 * n)) / (1 + z2 / n);
  const double half   = z * std::sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n);
  return {std::max(0.0, centre - half), std::min(1.0, centre + half)};
}

/// @brief Name of model k, from @p names or its 1-based number.
/// @param names Supplied names.
/// @param k Model index.
/// @return The name.
std::string model_name(const std::vector<std::string>& names, std::size_t k) {
  return k < names.size() ? names[k] : std::to_string(k + 1);
}

/// @brief Throws if @p names is nonempty and not one per model.
/// @param names Supplied names.
/// @param models Number of models.
/// @param who Function name.
/// @throws std::invalid_argument On a mismatch.
void require_names(const std::vector<std::string>& names, std::size_t models, const char* who) {
  if (!names.empty() && names.size() != models) throw std::invalid_argument(std::string(who) + ": one name per model");
  if (models == 0) throw std::invalid_argument(std::string(who) + ": need at least one model");
}

/// @brief A fresh plot on the unit square with the given labels.
/// @param title Title.
/// @param x X label.
/// @param y Y label.
/// @return The plot.
RPlot unit_plot(const std::string& title, const std::string& x, const std::string& y) {
  auto p = RPlot::create();
  p.title(title).x_label(x).y_label(y).x_limits(0, 1).y_limits(0, 1);
  return p;
}

/// @brief Top two eigenvectors of a symmetric matrix by power iteration with deflation.
/// @param a Symmetric p × p matrix.
/// @return {{v1, v2}, {λ1, λ2}}.
std::pair<std::array<std::vector<double>, 2>, std::array<double, 2>> top_two_eigen(std::vector<std::vector<double>> a) {
  const std::size_t p = a.size();
  std::array<std::vector<double>, 2> vecs;
  std::array<double, 2>              vals{0, 0};
  for (int k = 0; k < 2; ++k) {
    std::vector<double> v(p, 0.0);
    for (std::size_t i = 0; i < p; ++i) v[i] = 1.0 + 0.1 * static_cast<double>(i);
    double lambda = 0;
    for (int it = 0; it < 500; ++it) {
      std::vector<double> w(p, 0.0);
      for (std::size_t i = 0; i < p; ++i)
        for (std::size_t j = 0; j < p; ++j) w[i] += a[i][j] * v[j];
      const double nrm = std::sqrt(std::inner_product(w.begin(), w.end(), w.begin(), 0.0));
      if (nrm == 0) break;
      for (auto& x : w) x /= nrm;
      lambda = nrm;
      double diff = 0;
      for (std::size_t i = 0; i < p; ++i) diff = std::max(diff, std::abs(w[i] - v[i]));
      v = w;
      if (diff < 1e-12) break;
    }
    // Sign convention: largest-magnitude entry positive.
    const auto big = std::ranges::max_element(v, {}, [](double x) { return std::abs(x); });
    if (big != v.end() && *big < 0)
      for (auto& x : v) x = -x;
    vecs[k] = v;
    vals[k] = lambda;
    for (std::size_t i = 0; i < p; ++i)
      for (std::size_t j = 0; j < p; ++j) a[i][j] -= lambda * v[i] * v[j];
  }
  return {vecs, vals};
}

} // namespace

std::vector<std::vector<double>> ConfusionMatrix::row_rates() const {
  std::vector<std::vector<double>> r(counts.size());
  for (std::size_t i = 0; i < counts.size(); ++i) {
    const double total = std::accumulate(counts[i].begin(), counts[i].end(), 0.0);
    for (auto c : counts[i]) r[i].push_back(total > 0 ? static_cast<double>(c) / total : 0.0);
  }
  return r;
}

double ConfusionMatrix::accuracy() const {
  double diag = 0, total = 0;
  for (std::size_t i = 0; i < counts.size(); ++i)
    for (std::size_t j = 0; j < counts[i].size(); ++j) total += static_cast<double>(counts[i][j]), diag += i == j ? counts[i][j] : 0;
  return total > 0 ? diag / total : 0.0;
}

ConfusionMatrix confusion_matrix(const std::vector<std::string>& truth, const std::vector<std::string>& predicted,
                                 std::vector<std::string> labels) {
  if (truth.size() != predicted.size()) throw std::invalid_argument("confusion_matrix: truth and predicted differ in length");
  if (labels.empty()) {
    labels = truth;
    labels.insert(labels.end(), predicted.begin(), predicted.end());
    std::ranges::sort(labels);
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
  }
  std::map<std::string, std::size_t> index;
  for (std::size_t k = 0; k < labels.size(); ++k) index[labels[k]] = k;
  ConfusionMatrix cm{labels, std::vector<std::vector<std::size_t>>(labels.size(), std::vector<std::size_t>(labels.size(), 0))};
  for (std::size_t i = 0; i < truth.size(); ++i) {
    const auto t = index.find(truth[i]), p = index.find(predicted[i]);
    if (t == index.end() || p == index.end()) throw std::invalid_argument("confusion_matrix: label not in labels");
    ++cm.counts[t->second][p->second];
  }
  return cm;
}

RPlot plot_confusion_matrix(const std::vector<std::string>& truth, const std::vector<std::string>& predicted, bool normalize,
                            std::vector<std::string> labels) {
  const auto cm    = confusion_matrix(truth, predicted, std::move(labels));
  const auto rates = cm.row_rates();
  const std::size_t k = cm.labels.size();
  std::vector<std::vector<double>>      values(k, std::vector<double>(k));
  std::vector<std::vector<std::string>> text(k, std::vector<std::string>(k));
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < k; ++j) {
      values[i][j] = normalize ? rates[i][j] : static_cast<double>(cm.counts[i][j]);
      text[i][j]   = normalize ? std::format("{} ({})", graphics::format_value(rates[i][j], 2), cm.counts[i][j])
                               : std::to_string(cm.counts[i][j]);
    }
  graphics::HeatmapOptions opt{.row_labels = cm.labels, .col_labels = cm.labels, .cell_text = text,
                               .color_bar_label = normalize ? "rate" : "count"};
  opt.scale = normalize ? graphics::ColorScale::sequential(0.0, 1.0, graphics::viridis_colors(256))
                        : graphics::ColorScale::fit(std::vector<double>{0.0, [&] {
                            double m = 0;
                            for (const auto& r : values) m = std::max(m, *std::ranges::max_element(r));
                            return m > 0 ? m : 1.0;
                          }()});
  auto plot = graphics::heatmap(values, opt);
  plot.title(std::format("Confusion matrix (accuracy {:.1f}%)", 100 * cm.accuracy())).x_label("predicted").y_label("true");
  return plot;
}

RocCurve roc_curve(const std::vector<int>& truth, const std::vector<double>& scores) {
  require_binary(truth, scores, "roc_curve");
  const double P = static_cast<double>(std::count(truth.begin(), truth.end(), 1));
  const double N = static_cast<double>(truth.size()) - P;
  RocCurve     r;
  r.fpr = {0.0}, r.tpr = {0.0}, r.thresholds = {std::numeric_limits<double>::infinity()};
  double tp = 0, fp = 0;
  for (const auto& g : groups_desc(truth, scores)) {
    const double x0 = fp / N, y0 = tp / P;
    tp += static_cast<double>(g.pos), fp += static_cast<double>(g.neg);
    r.fpr.push_back(fp / N), r.tpr.push_back(tp / P), r.thresholds.push_back(g.score);
    r.auc += (fp / N - x0) * (tp / P + y0) / 2;
  }
  return r;
}

std::size_t youden_index(const RocCurve& curve) {
  std::size_t best = 0;
  for (std::size_t k = 1; k < curve.fpr.size(); ++k)
    if (curve.tpr[k] - curve.fpr[k] > curve.tpr[best] - curve.fpr[best] + 1e-15) best = k;
  return best;
}

RPlot plot_roc(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores, const RocPlotOptions& options) {
  require_names(options.names, scores.size(), "plot_roc");
  auto plot = unit_plot("ROC curve", "False positive rate", "True positive rate");
  plot.abline(0.0, 1.0, RGBA{156, 163, 175}, 1.0);
  const double z = random::normal_quantile(0.5 + options.conf_level / 2);
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  std::vector<int>         t = truth;
  DeLongAucCovariance      dl;
  if (options.auc_ci) dl = delong_auc_covariance(t, scores);
  const double P = static_cast<double>(std::count(truth.begin(), truth.end(), 1));
  for (std::size_t m = 0; m < scores.size(); ++m) {
    const auto r = roc_curve(truth, scores[m]);
    const RGBA c = graphics::class_color(m);
    if (m == 0 && options.band) {
      std::vector<double> lo, hi;
      for (double tpr : r.tpr) {
        const auto w = wilson(tpr * P, P, z);
        lo.push_back(w[0]), hi.push_back(w[1]);
      }
      // Bands need increasing x: use the vertical segments' midpoints via a step ribbon over FPR.
      std::vector<double> px, py;
      for (std::size_t k = 0; k < r.fpr.size(); ++k) px.push_back(r.fpr[k]), py.push_back(hi[k]);
      for (std::size_t k = r.fpr.size(); k-- > 0;) px.push_back(r.fpr[k]), py.push_back(lo[k]);
      plot.polygon(px, py, RGBA{c.r, c.g, c.b, 0.15}, true);
    }
    plot.lines(r.fpr, r.tpr, c, 2.0);
    std::size_t mark = youden_index(r);
    if (options.operating_threshold) {
      mark = 0;
      for (std::size_t k = 0; k < r.thresholds.size(); ++k)
        if (r.thresholds[k] >= *options.operating_threshold) mark = k;
    }
    if (options.mark_youden || options.operating_threshold) plot.points({r.fpr[mark]}, {r.tpr[mark]}, c, 5.0);
    std::string label = std::format("{}: AUC {:.3f}", model_name(options.names, m), r.auc);
    if (options.auc_ci) {
      const double se = std::sqrt(std::max(0.0, dl.covariance(m, m)));
      label += std::format(" ({:.3f}–{:.3f})", std::max(0.0, r.auc - z * se), std::min(1.0, r.auc + z * se));
    }
    labels.push_back(label), colors.push_back(c);
  }
  plot.legend(labels, colors);
  return plot;
}

MulticlassRoc multiclass_roc(const std::vector<std::size_t>& truth, const std::vector<std::vector<double>>& probabilities,
                             const std::vector<std::string>& classes) {
  const std::size_t K = classes.size();
  if (truth.size() != probabilities.size() || truth.empty() || K < 2)
    throw std::invalid_argument("multiclass_roc: need one probability row per observation and at least two classes");
  for (std::size_t i = 0; i < truth.size(); ++i)
    if (probabilities[i].size() != K || truth[i] >= K) throw std::invalid_argument("multiclass_roc: shapes do not match");
  MulticlassRoc out;
  out.classes = classes;
  std::vector<int>    pooled_t;
  std::vector<double> pooled_s;
  for (std::size_t k = 0; k < K; ++k) {
    std::vector<int>    t(truth.size());
    std::vector<double> s(truth.size());
    for (std::size_t i = 0; i < truth.size(); ++i) t[i] = truth[i] == k, s[i] = probabilities[i][k];
    out.per_class.push_back(roc_curve(t, s));
    pooled_t.insert(pooled_t.end(), t.begin(), t.end());
    pooled_s.insert(pooled_s.end(), s.begin(), s.end());
    out.macro_auc += out.per_class.back().auc / static_cast<double>(K);
  }
  out.micro = roc_curve(pooled_t, pooled_s);
  for (int g = 0; g <= 200; ++g) out.macro_fpr.push_back(g / 200.0);
  out.macro_tpr.assign(out.macro_fpr.size(), 0.0);
  for (const auto& r : out.per_class) {
    for (std::size_t g = 0; g < out.macro_fpr.size(); ++g) {
      // Largest TPR reached at or before this FPR (the ROC step function, upper value).
      const double f = out.macro_fpr[g];
      double       best = 0;
      for (std::size_t k = 0; k < r.fpr.size(); ++k)
        if (r.fpr[k] <= f + 1e-12) best = std::max(best, r.tpr[k]);
      out.macro_tpr[g] += best / static_cast<double>(K);
    }
  }
  return out;
}

RPlot plot_multiclass_roc(const MulticlassRoc& roc) {
  auto plot = unit_plot("One-vs-rest ROC curves", "False positive rate", "True positive rate");
  plot.abline(0.0, 1.0, RGBA{156, 163, 175}, 1.0);
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  for (std::size_t k = 0; k < roc.per_class.size(); ++k) {
    plot.lines(roc.per_class[k].fpr, roc.per_class[k].tpr, graphics::class_color(k), 1.6);
    labels.push_back(std::format("{}: AUC {:.3f}", roc.classes[k], roc.per_class[k].auc));
    colors.push_back(graphics::class_color(k));
  }
  plot.lines(roc.micro.fpr, roc.micro.tpr, RGBA{107, 114, 128}, 2.6);
  plot.lines(roc.macro_fpr, roc.macro_tpr, RGBA{17, 24, 39}, 2.6);
  labels.push_back(std::format("micro average: AUC {:.3f}", roc.micro.auc)), colors.push_back(RGBA{107, 114, 128});
  labels.push_back(std::format("macro average: AUC {:.3f}", roc.macro_auc)), colors.push_back(RGBA{17, 24, 39});
  plot.legend(labels, colors);
  return plot;
}

PrCurve pr_curve(const std::vector<int>& truth, const std::vector<double>& scores) {
  require_binary(truth, scores, "pr_curve", false);
  const double P = static_cast<double>(std::count(truth.begin(), truth.end(), 1));
  PrCurve      r;
  r.prevalence = P / static_cast<double>(truth.size());
  r.recall = {0.0}, r.precision = {1.0}, r.thresholds = {std::numeric_limits<double>::infinity()};
  double tp = 0, fp = 0;
  for (const auto& g : groups_desc(truth, scores)) {
    tp += static_cast<double>(g.pos), fp += static_cast<double>(g.neg);
    const double rec = tp / P, prec = tp / (tp + fp);
    r.average_precision += (rec - r.recall.back()) * prec;
    r.recall.push_back(rec), r.precision.push_back(prec), r.thresholds.push_back(g.score);
  }
  return r;
}

RPlot plot_precision_recall(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                            const std::vector<std::string>& names) {
  require_names(names, scores.size(), "plot_precision_recall");
  auto plot = unit_plot("Precision–recall curve", "Recall", "Precision");
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  double                   prevalence = 0;
  for (std::size_t m = 0; m < scores.size(); ++m) {
    const auto r = pr_curve(truth, scores[m]);
    prevalence   = r.prevalence;
    // Step curve: precision holds from each recall level to the next.
    std::vector<double> sx, sy;
    for (std::size_t k = 1; k < r.recall.size(); ++k) {
      sx.push_back(r.recall[k - 1]), sy.push_back(r.precision[k]);
      sx.push_back(r.recall[k]), sy.push_back(r.precision[k]);
    }
    plot.lines(sx, sy, graphics::class_color(m), 2.0);
    labels.push_back(std::format("{}: AP {:.3f}", model_name(names, m), r.average_precision));
    colors.push_back(graphics::class_color(m));
  }
  plot.abline_h(prevalence, RGBA{156, 163, 175}, 1.0);
  plot.legend(labels, colors).y_limits(0, 1.02);
  return plot;
}

CalibrationCurve calibration_curve(const std::vector<int>& truth, const std::vector<double>& probability, std::size_t bins) {
  require_binary(truth, probability, "calibration_curve", false);
  bins = std::max<std::size_t>(bins, 1);
  std::vector<double>      sp(bins, 0.0), sy(bins, 0.0);
  std::vector<std::size_t> n(bins, 0);
  CalibrationCurve         c;
  for (std::size_t i = 0; i < truth.size(); ++i) {
    const double p = probability[i];
    if (p < 0 || p > 1) throw std::invalid_argument("calibration_curve: probabilities must lie in [0, 1]");
    const auto b = std::min(bins - 1, static_cast<std::size_t>(p * static_cast<double>(bins)));
    sp[b] += p, sy[b] += truth[i], ++n[b];
    c.brier += (p - truth[i]) * (p - truth[i]) / static_cast<double>(truth.size());
  }
  const double z = random::normal_quantile(0.975);
  for (std::size_t b = 0; b < bins; ++b) {
    if (!n[b]) continue;
    const double nb = static_cast<double>(n[b]);
    c.mean_predicted.push_back(sp[b] / nb), c.observed.push_back(sy[b] / nb), c.count.push_back(n[b]);
    const auto w = wilson(sy[b], nb, z);
    c.lower.push_back(w[0]), c.upper.push_back(w[1]);
    c.ece += nb / static_cast<double>(truth.size()) * std::abs(sy[b] / nb - sp[b] / nb);
  }
  return c;
}

RPlot plot_calibration(const std::vector<int>& truth, const std::vector<std::vector<double>>& probabilities,
                       const std::vector<std::string>& names, std::size_t bins) {
  require_names(names, probabilities.size(), "plot_calibration");
  auto plot = RPlot::create();
  plot.title("Reliability diagram").x_label("Mean predicted probability").y_label("Observed frequency");
  plot.lines({0, 1}, {0, 1}, RGBA{156, 163, 175}, 1.0);
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  // Histogram strip of predictions below y = 0, one band per model.
  const double strip = 0.22;
  for (std::size_t m = 0; m < probabilities.size(); ++m) {
    const auto c   = calibration_curve(truth, probabilities[m], bins);
    const RGBA col = graphics::class_color(m);
    plot.error_bars(c.mean_predicted, c.lower, c.upper, 0.012, col, 1.0);
    plot.lines(c.mean_predicted, c.observed, col, 2.0);
    plot.points(c.mean_predicted, c.observed, col, 4.0);
    labels.push_back(std::format("{}: ECE {:.3f}", model_name(names, m), c.ece));
    colors.push_back(col);
    std::vector<double> h(20, 0.0);
    for (double p : probabilities[m]) h[std::min<std::size_t>(19, static_cast<std::size_t>(p * 20))] += 1;
    const double hmax = *std::ranges::max_element(h);
    const double base = -0.05 - strip * static_cast<double>(m + 1) / static_cast<double>(probabilities.size());
    const double band = strip / static_cast<double>(probabilities.size()) * 0.9;
    for (std::size_t b = 0; b < 20; ++b) {
      if (h[b] <= 0) continue;
      const double top = base + band * h[b] / hmax;
      plot.polygon({b / 20.0, (b + 1) / 20.0, (b + 1) / 20.0, b / 20.0}, {base, base, top, top}, RGBA{col.r, col.g, col.b, 0.6}, true);
    }
  }
  plot.legend(labels, colors).x_limits(0, 1).y_limits(-0.05 - strip - 0.01, 1.0);
  plot.y_ticks({0, 0.2, 0.4, 0.6, 0.8, 1.0}, {"0", "0.2", "0.4", "0.6", "0.8", "1"});
  return plot;
}

ThresholdCurve threshold_curve(const std::vector<int>& truth, const std::vector<double>& scores) {
  require_binary(truth, scores, "threshold_curve");
  const double P = static_cast<double>(std::count(truth.begin(), truth.end(), 1));
  const double N = static_cast<double>(truth.size()) - P;
  auto         g = groups_desc(truth, scores);
  ThresholdCurve t;
  double         tp = 0, fp = 0;
  std::vector<std::array<double, 5>> rows;
  for (const auto& grp : g) {
    tp += static_cast<double>(grp.pos), fp += static_cast<double>(grp.neg);
    const double sens = tp / P, spec = 1 - fp / N, prec = tp + fp > 0 ? tp / (tp + fp) : 1.0;
    const double f1 = prec + sens > 0 ? 2 * prec * sens / (prec + sens) : 0.0;
    rows.push_back({grp.score, sens, spec, prec, f1});
  }
  std::ranges::reverse(rows);
  for (const auto& r : rows) {
    t.thresholds.push_back(r[0]), t.sensitivity.push_back(r[1]), t.specificity.push_back(r[2]);
    t.precision.push_back(r[3]), t.f1.push_back(r[4]);
  }
  return t;
}

RPlot plot_thresholds(const std::vector<int>& truth, const std::vector<double>& scores) {
  const auto t = threshold_curve(truth, scores);
  auto plot = RPlot::create();
  plot.title("Metrics by decision threshold").x_label("Threshold").y_label("Value").y_limits(0, 1.02);
  plot.steps(t.thresholds, t.sensitivity, "sensitivity", graphics::class_color(0), 2.0);
  plot.steps(t.thresholds, t.specificity, "specificity", graphics::class_color(1), 2.0);
  plot.steps(t.thresholds, t.precision, "precision", graphics::class_color(2), 2.0);
  plot.steps(t.thresholds, t.f1, "F1", graphics::class_color(4), 2.5);
  const auto best = static_cast<std::size_t>(std::ranges::max_element(t.f1) - t.f1.begin());
  plot.abline_v(t.thresholds[best], RGBA{107, 114, 128}, 1.0);
  return plot;
}

GainsCurve gains_curve(const std::vector<int>& truth, const std::vector<double>& scores) {
  require_binary(truth, scores, "gains_curve", false);
  const double P = static_cast<double>(std::count(truth.begin(), truth.end(), 1));
  const double n = static_cast<double>(truth.size());
  GainsCurve   g{{0.0}, {0.0}, {std::numeric_limits<double>::quiet_NaN()}};
  double       taken = 0, caught = 0;
  for (const auto& grp : groups_desc(truth, scores)) {
    taken += static_cast<double>(grp.pos + grp.neg), caught += static_cast<double>(grp.pos);
    g.share_targeted.push_back(taken / n), g.share_captured.push_back(caught / P);
    g.lift.push_back((caught / P) / (taken / n));
  }
  return g;
}

graphics::RLayout plot_gains_lift(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                                  const std::vector<std::string>& names) {
  require_names(names, scores.size(), "plot_gains_lift");
  auto gains = unit_plot("Cumulative gains", "Share targeted", "Share of positives captured");
  auto lift  = RPlot::create();
  lift.title("Lift").x_label("Share targeted").y_label("Lift");
  gains.lines({0, 1}, {0, 1}, "random", RGBA{156, 163, 175}, 1.0);
  const double prev = static_cast<double>(std::count(truth.begin(), truth.end(), 1)) / static_cast<double>(truth.size());
  gains.lines({0, prev, 1}, {0, 1, 1}, "perfect", RGBA{107, 114, 128}, 1.0);
  lift.abline_h(1.0, RGBA{156, 163, 175}, 1.0);
  for (std::size_t m = 0; m < scores.size(); ++m) {
    const auto g = gains_curve(truth, scores[m]);
    gains.lines(g.share_targeted, g.share_captured, model_name(names, m), graphics::class_color(m), 2.0);
    lift.lines(std::vector<double>(g.share_targeted.begin() + 1, g.share_targeted.end()),
               std::vector<double>(g.lift.begin() + 1, g.lift.end()), model_name(names, m), graphics::class_color(m), 2.0);
  }
  lift.x_limits(0, 1);
  auto fig = graphics::RLayout::create(1, 2);
  fig.size(1100, 460).add(gains).add(lift).fit_panels();
  return fig;
}

RPlot plot_det(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
               const std::vector<std::string>& names) {
  require_names(names, scores.size(), "plot_det");
  auto plot = RPlot::create();
  plot.title("Detection error trade-off").x_label("False alarm rate").y_label("Miss rate");
  const double lo = 0.001, hi = 0.999;
  auto probit = [&](double p) { return random::normal_quantile(std::clamp(p, lo, hi)); };
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  double                   vmin = probit(0.5), vmax = probit(0.5);
  for (std::size_t m = 0; m < scores.size(); ++m) {
    const auto r = roc_curve(truth, scores[m]);
    std::vector<double> x, y;
    for (std::size_t k = 0; k < r.fpr.size(); ++k) {
      x.push_back(probit(r.fpr[k])), y.push_back(probit(1 - r.tpr[k]));
      vmin = std::min({vmin, x.back(), y.back()}), vmax = std::max({vmax, x.back(), y.back()});
    }
    plot.lines(x, y, graphics::class_color(m), 2.0);
    labels.push_back(model_name(names, m)), colors.push_back(graphics::class_color(m));
  }
  plot.lines({vmin, vmax}, {vmin, vmax}, RGBA{209, 213, 219}, 1.0);  // equal error line
  std::vector<double>      ticks;
  std::vector<std::string> tick_labels;
  for (double p : {0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999}) {
    const double q = probit(p);
    if (q < vmin - 1e-9 || q > vmax + 1e-9) continue;
    ticks.push_back(q), tick_labels.push_back(graphics::format_value(100 * p, 1) + "%");
  }
  plot.x_ticks(ticks, tick_labels).y_ticks(ticks, tick_labels).x_limits(vmin, vmax).y_limits(vmin, vmax);
  plot.legend(labels, colors);
  return plot;
}

KsSeparation ks_separation(const std::vector<int>& truth, const std::vector<double>& scores) {
  require_binary(truth, scores, "ks_separation");
  auto g = groups_desc(truth, scores);
  std::ranges::reverse(g);
  const double P = static_cast<double>(std::count(truth.begin(), truth.end(), 1));
  const double N = static_cast<double>(truth.size()) - P;
  double       f1 = 0, f0 = 0;
  KsSeparation k;
  for (const auto& grp : g) {
    f1 += static_cast<double>(grp.pos) / P, f0 += static_cast<double>(grp.neg) / N;
    if (std::abs(f0 - f1) > k.statistic + 1e-15) k.statistic = std::abs(f0 - f1), k.at_score = grp.score;
  }
  return k;
}

RPlot plot_ks(const std::vector<int>& truth, const std::vector<double>& scores) {
  const auto k = ks_separation(truth, scores);
  std::vector<double> s0, s1;
  for (std::size_t i = 0; i < truth.size(); ++i) (truth[i] ? s1 : s0).push_back(scores[i]);
  auto plot = RPlot::create();
  plot.title("KS separation: D = " + graphics::format_value(k.statistic, 3)).x_label("Score").y_label("Cumulative share");
  plot.ecdf(s0, "negatives", graphics::class_color(0), 2.0).ecdf(s1, "positives", graphics::class_color(1), 2.0);
  const auto cdf = [&](const std::vector<double>& v) {
    return static_cast<double>(std::ranges::count_if(v, [&](double s) { return s <= k.at_score; })) / static_cast<double>(v.size());
  };
  plot.segments({k.at_score}, {cdf(s1)}, {k.at_score}, {cdf(s0)}, RGBA{17, 24, 39}, 2.5);
  return plot;
}

RPlot plot_score_histograms(const std::vector<std::size_t>& truth, const std::vector<double>& scores,
                            const std::vector<std::string>& classes, std::size_t bins) {
  if (truth.size() != scores.size() || truth.empty()) throw std::invalid_argument("plot_score_histograms: sizes differ");
  for (auto t : truth)
    if (t >= classes.size()) throw std::invalid_argument("plot_score_histograms: class index out of range");
  bins                 = std::max<std::size_t>(bins, 1);
  const auto [lo, hi]  = std::ranges::minmax(scores);
  const double width   = hi > lo ? (hi - lo) / static_cast<double>(bins) : 1.0;
  auto         plot    = RPlot::create();
  plot.title("Predicted scores by true class").x_label("Score").y_label("Share of class");
  std::vector<RGBA> colors;
  for (std::size_t c = 0; c < classes.size(); ++c) {
    std::vector<double> h(bins, 0.0);
    double              n = 0;
    for (std::size_t i = 0; i < truth.size(); ++i)
      if (truth[i] == c) h[std::min(bins - 1, static_cast<std::size_t>((scores[i] - lo) / width))] += 1, n += 1;
    const RGBA col = graphics::class_color(c);
    for (std::size_t b = 0; b < bins; ++b) {
      if (h[b] <= 0) continue;
      const double l = lo + width * static_cast<double>(b), top = h[b] / n;
      plot.polygon({l, l + width, l + width, l}, {0, 0, top, top}, RGBA{col.r, col.g, col.b, 0.45}, true);
    }
    colors.push_back(col);
  }
  plot.legend(classes, colors);
  return plot;
}

DecisionCurve decision_curve(const std::vector<int>& truth, const std::vector<double>& probability, std::vector<double> thresholds) {
  require_binary(truth, probability, "decision_curve", false);
  if (thresholds.empty())
    for (int k = 1; k < 100; ++k) thresholds.push_back(k / 100.0);
  const double n = static_cast<double>(truth.size());
  const double prev = static_cast<double>(std::count(truth.begin(), truth.end(), 1)) / n;
  DecisionCurve d;
  for (double pt : thresholds) {
    if (!(pt >= 0 && pt < 1)) throw std::invalid_argument("decision_curve: thresholds must lie in [0, 1)");
    double tp = 0, fp = 0;
    for (std::size_t i = 0; i < truth.size(); ++i)
      if (probability[i] >= pt) (truth[i] ? tp : fp) += 1;
    const double w = pt / (1 - pt);
    d.thresholds.push_back(pt);
    d.net_benefit.push_back(tp / n - fp / n * w);
    d.treat_all.push_back(prev - (1 - prev) * w);
  }
  return d;
}

RPlot plot_decision_curve(const std::vector<int>& truth, const std::vector<std::vector<double>>& probabilities,
                          const std::vector<std::string>& names) {
  require_names(names, probabilities.size(), "plot_decision_curve");
  auto plot = RPlot::create();
  plot.title("Decision curve").x_label("Threshold probability").y_label("Net benefit");
  DecisionCurve first;
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  for (std::size_t m = 0; m < probabilities.size(); ++m) {
    const auto d = decision_curve(truth, probabilities[m]);
    if (m == 0) first = d;
    plot.lines(d.thresholds, d.net_benefit, graphics::class_color(m), 2.0);
    labels.push_back(model_name(names, m)), colors.push_back(graphics::class_color(m));
  }
  const double prev = static_cast<double>(std::count(truth.begin(), truth.end(), 1)) / static_cast<double>(truth.size());
  const double floor = -0.05 * std::max(prev, 0.1);
  // Treat-all falls steeply past the prevalence; draw it only while it stays on the axes.
  std::vector<double> ax, ay;
  for (std::size_t k = 0; k < first.thresholds.size() && first.treat_all[k] >= floor; ++k)
    ax.push_back(first.thresholds[k]), ay.push_back(first.treat_all[k]);
  if (ax.size() >= 2) plot.lines(ax, ay, RGBA{107, 114, 128}, 1.2);
  plot.abline_h(0.0, RGBA{17, 24, 39}, 1.0);
  labels.push_back("treat all"), colors.push_back(RGBA{107, 114, 128});
  labels.push_back("treat none"), colors.push_back(RGBA{17, 24, 39});
  plot.legend(labels, colors).x_limits(0, 1).y_limits(floor, std::max(prev, 0.05) * 1.1);
  return plot;
}

CostCurve cost_curve(const RocCurve& roc, std::size_t grid) {
  grid = std::max<std::size_t>(grid, 2);
  CostCurve c;
  for (std::size_t g = 0; g < grid; ++g) {
    const double pc = static_cast<double>(g) / static_cast<double>(grid - 1);
    double       e  = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < roc.fpr.size(); ++k) e = std::min(e, (1 - roc.tpr[k]) * pc + roc.fpr[k] * (1 - pc));
    c.pc.push_back(pc), c.envelope.push_back(e);
    if (g) c.area += (c.envelope[g] + c.envelope[g - 1]) / 2 * (c.pc[g] - c.pc[g - 1]);
  }
  return c;
}

RPlot plot_cost_curve(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                      const std::vector<std::string>& names) {
  require_names(names, scores.size(), "plot_cost_curve");
  auto plot = unit_plot("Cost curve", "Probability cost PC(+)", "Normalized expected cost");
  const double cost_top = 0.6;
  plot.lines({0, cost_top}, {0, cost_top}, RGBA{156, 163, 175}, 1.0)
      .lines({1 - cost_top, 1}, {cost_top, 0}, RGBA{156, 163, 175}, 1.0);
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  for (std::size_t m = 0; m < scores.size(); ++m) {
    const auto r = roc_curve(truth, scores[m]);
    const RGBA c = graphics::class_color(m);
    // One line per ROC point (at most 80, evenly spaced), clipped to the drawn cost range.
    std::vector<double> x0, y0, x1, y1;
    const std::size_t   stride = std::max<std::size_t>(1, r.fpr.size() / 80);
    for (std::size_t k = 0; k < r.fpr.size(); k += stride) {
      const double a = r.fpr[k], b = 1 - r.tpr[k];  // y(pc) = a + (b - a) pc
      double lo = 0, hi = 1;
      if (b != a) {
        const double t = (cost_top - a) / (b - a);
        if (b > a) hi = std::min(hi, t); else lo = std::max(lo, t);
      } else if (a > cost_top) continue;
      if (hi <= lo) continue;
      x0.push_back(lo), y0.push_back(a + (b - a) * lo), x1.push_back(hi), y1.push_back(a + (b - a) * hi);
    }
    plot.segments(x0, y0, x1, y1, RGBA{c.r, c.g, c.b, 0.25}, 0.8);
    const auto cc = cost_curve(r);
    plot.lines(cc.pc, cc.envelope, c, 2.2);
    labels.push_back(std::format("{}: area {:.3f}", model_name(names, m), cc.area)), colors.push_back(c);
  }
  plot.legend(labels, colors).y_limits(0, cost_top);
  return plot;
}

std::vector<ClassMetrics> class_metrics(const ConfusionMatrix& cm) {
  std::vector<ClassMetrics> out;
  const std::size_t         k = cm.labels.size();
  for (std::size_t c = 0; c < k; ++c) {
    double tp = static_cast<double>(cm.counts[c][c]), col = 0, row = 0;
    for (std::size_t i = 0; i < k; ++i) col += static_cast<double>(cm.counts[i][c]), row += static_cast<double>(cm.counts[c][i]);
    ClassMetrics m{cm.labels[c], col > 0 ? tp / col : 0.0, row > 0 ? tp / row : 0.0, 0.0, static_cast<std::size_t>(row)};
    m.f1 = m.precision + m.recall > 0 ? 2 * m.precision * m.recall / (m.precision + m.recall) : 0.0;
    out.push_back(m);
  }
  return out;
}

RPlot plot_class_metrics(const std::vector<std::string>& truth, const std::vector<std::string>& predicted) {
  const auto m = class_metrics(confusion_matrix(truth, predicted));
  std::vector<double>      x;
  std::vector<std::string> names;
  std::vector<std::vector<double>> v(3);
  for (std::size_t c = 0; c < m.size(); ++c) {
    x.push_back(static_cast<double>(c));
    names.push_back(std::format("{} (n = {})", m[c].label, m[c].support));
    v[0].push_back(m[c].precision), v[1].push_back(m[c].recall), v[2].push_back(m[c].f1);
  }
  auto plot = RPlot::create();
  plot.title("Per-class metrics").x_label("").y_label("Value").y_limits(0, 1.05);
  plot.grouped_bars(x, v, {"precision", "recall", "F1"}, {graphics::class_color(0), graphics::class_color(2), graphics::class_color(4)});
  plot.x_ticks(x, names);
  return plot;
}

RPlot plot_probability_surface(const ProbabilityField& probability, const std::array<double, 4>& box,
                               const ProbabilitySurfaceOptions& options) {
  if (!(box[1] > box[0] && box[3] > box[2])) throw std::invalid_argument("plot_probability_surface: box must be increasing");
  const std::size_t n = std::max<std::size_t>(options.resolution, 4);
  std::vector<double> xs(n), ys(n);
  for (std::size_t k = 0; k < n; ++k) {
    xs[k] = box[0] + (box[1] - box[0]) * static_cast<double>(k) / static_cast<double>(n - 1);
    ys[k] = box[2] + (box[3] - box[2]) * static_cast<double>(k) / static_cast<double>(n - 1);
  }
  std::vector<std::vector<double>> z(n, std::vector<double>(n));
  std::vector<std::vector<std::vector<double>>> all(n, std::vector<std::vector<double>>(n));
  std::size_t K = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      all[i][j] = probability(xs[i], ys[j]);
      K         = all[i][j].size();
      if (options.class_index >= K) throw std::invalid_argument("plot_probability_surface: class_index out of range");
      z[i][j] = all[i][j][options.class_index];
    }
  auto plot = RPlot::create();
  plot.title("Class probability surface").x_label("x").y_label("y");
  graphics::add_filled_contours(plot, xs, ys, z,
                                {.levels = options.levels, .scale = graphics::ColorScale::diverging(0, 1, 0.5),
                                 .draw_lines = false, .color_bar = true,
                                 .color_bar_label = std::format("P(class {})", options.class_index)});
  if (options.boundaries) {
    std::vector<std::vector<double>> zt(n, std::vector<double>(n));
    if (K == 2) {
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) zt[j][i] = z[i][j];
      plot.contour(xs, ys, zt, 0.5, RGBA{17, 24, 39}, 2.0);
    } else {
      for (std::size_t c = 0; c < K; ++c) {
        for (std::size_t i = 0; i < n; ++i)
          for (std::size_t j = 0; j < n; ++j) {
            const auto& p = all[i][j];
            zt[j][i] = static_cast<std::size_t>(std::ranges::max_element(p) - p.begin()) == c ? 1.0 : 0.0;
          }
        plot.contour(xs, ys, zt, 0.5, RGBA{17, 24, 39}, 1.6);
      }
    }
  }
  return plot;
}

RPlot plot_decision_regions_slice(const FeatureClassifier& classify, const std::vector<double>& base, std::size_t i,
                                  std::size_t j, const std::array<double, 4>& box,
                                  const std::vector<std::string>& class_names, std::size_t resolution,
                                  const std::vector<std::string>& feature_names) {
  if (i >= base.size() || j >= base.size() || i == j)
    throw std::invalid_argument("plot_decision_regions_slice: features must be distinct and in range");
  if (!feature_names.empty() && feature_names.size() != base.size())
    throw std::invalid_argument("plot_decision_regions_slice: one feature name per feature");
  auto name = [&](std::size_t k) { return feature_names.empty() ? "x" + std::to_string(k + 1) : feature_names[k]; };
  std::vector<RGBA> fills;
  for (std::size_t c = 0; c < class_names.size(); ++c) fills.push_back(graphics::tint(graphics::class_color(c), 0.75));
  auto plot  = RPlot::create();
  auto point = base;
  graphics::add_class_regions(plot, [&](double x, double y) {
    point[i] = x, point[j] = y;
    return classify(point);
  }, box, resolution, fills);
  std::string held;
  for (std::size_t k = 0; k < base.size(); ++k) {
    if (k == i || k == j) continue;
    held += (held.empty() ? "held: " : ", ") + name(k) + " = " + graphics::format_value(base[k], 3);
  }
  plot.title("Decision regions").subtitle(held).x_label(name(i)).y_label(name(j));
  std::vector<RGBA> colors;
  for (std::size_t c = 0; c < class_names.size(); ++c) colors.push_back(fills[c]);
  if (!class_names.empty()) plot.legend(class_names, colors);
  return plot;
}

RPlot plot_decision_regions_pca(const std::vector<std::vector<double>>& data, const std::vector<std::size_t>& truth,
                                const FeatureClassifier& classify, const std::vector<std::string>& class_names,
                                std::size_t resolution) {
  if (data.empty() || data.size() != truth.size()) throw std::invalid_argument("plot_decision_regions_pca: sizes differ");
  const std::size_t p = data[0].size(), n = data.size();
  if (p < 2) throw std::invalid_argument("plot_decision_regions_pca: need at least two features");
  std::vector<double> mean(p, 0.0);
  for (const auto& r : data) {
    if (r.size() != p) throw std::invalid_argument("plot_decision_regions_pca: ragged data");
    for (std::size_t k = 0; k < p; ++k) mean[k] += r[k] / static_cast<double>(n);
  }
  std::vector<std::vector<double>> cov(p, std::vector<double>(p, 0.0));
  for (const auto& r : data)
    for (std::size_t a = 0; a < p; ++a)
      for (std::size_t b = 0; b < p; ++b) cov[a][b] += (r[a] - mean[a]) * (r[b] - mean[b]) / static_cast<double>(n - (n > 1));
  double total = 0;
  for (std::size_t k = 0; k < p; ++k) total += cov[k][k];
  const auto [v, lambda] = top_two_eigen(cov);
  std::vector<double> s1, s2;
  for (const auto& r : data) {
    double a = 0, b = 0;
    for (std::size_t k = 0; k < p; ++k) a += (r[k] - mean[k]) * v[0][k], b += (r[k] - mean[k]) * v[1][k];
    s1.push_back(a), s2.push_back(b);
  }
  const auto [x0, x1] = std::ranges::minmax(s1);
  const auto [y0, y1] = std::ranges::minmax(s2);
  const double px = std::max(1e-6, 0.06 * (x1 - x0)), py = std::max(1e-6, 0.08 * (y1 - y0));
  std::vector<RGBA> fills;
  for (std::size_t c = 0; c < class_names.size(); ++c) fills.push_back(graphics::tint(graphics::class_color(c), 0.75));
  auto plot = RPlot::create();
  std::vector<double> point(p);
  graphics::add_class_regions(plot, [&](double a, double b) {
    for (std::size_t k = 0; k < p; ++k) point[k] = mean[k] + a * v[0][k] + b * v[1][k];
    return classify(point);
  }, {x0 - px, x1 + px, y0 - py, y1 + py}, resolution, fills);
  for (std::size_t c = 0; c < class_names.size(); ++c) {
    std::vector<double> xs, ys;
    for (std::size_t r = 0; r < n; ++r)
      if (truth[r] == c) xs.push_back(s1[r]), ys.push_back(s2[r]);
    if (!xs.empty()) plot.points(xs, ys, class_names[c], graphics::class_color(c)).marker(graphics::class_marker(c));
  }
  // A point's region is the class of its two-component reconstruction, which can differ from the
  // class of the observation itself.
  std::size_t region_wrong = 0, observation_wrong = 0;
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t k = 0; k < p; ++k) point[k] = mean[k] + s1[r] * v[0][k] + s2[r] * v[1][k];
    region_wrong += classify(point) != truth[r];
    observation_wrong += classify(data[r]) != truth[r];
  }
  plot.subtitle(std::format("{} of {} points lie in another class's region; {} are misclassified", region_wrong, n, observation_wrong));
  plot.title("Decision regions in principal-component coordinates")
      .x_label(std::format("PC1 ({:.1f}% of variance)", total > 0 ? 100 * lambda[0] / total : 0.0))
      .y_label(std::format("PC2 ({:.1f}% of variance)", total > 0 ? 100 * lambda[1] / total : 0.0));
  return plot;
}

RPlot plot_decision_regions(const PlaneClassifier& classify, const std::vector<double>& x, const std::vector<double>& y,
                            const std::vector<std::size_t>& truth, const std::vector<std::string>& class_names,
                            const DecisionRegionOptions& o) {
  if (x.empty() || x.size() != y.size() || x.size() != truth.size())
    throw std::invalid_argument("plot_decision_regions: x, y and truth must be non-empty and the same size");
  for (auto t : truth)
    if (t >= class_names.size()) throw std::invalid_argument("plot_decision_regions: class index out of range");
  auto box = o.box;
  if (!box) {
    const auto [x0, x1] = std::ranges::minmax(x);
    const auto [y0, y1] = std::ranges::minmax(y);
    const double px = std::max(1e-6, 0.06 * (x1 - x0)), py = std::max(1e-6, 0.08 * (y1 - y0));
    box = std::array<double, 4>{x0 - px, x1 + px, y0 - py, y1 + py};
  }
  std::vector<RGBA> fills;
  for (std::size_t c = 0; c < class_names.size(); ++c) fills.push_back(graphics::tint(graphics::class_color(c), 0.75));
  auto plot = RPlot::create();
  graphics::add_class_regions(plot, classify, *box, std::max<std::size_t>(o.resolution, 2), fills);
  std::vector<std::size_t> predicted;
  for (std::size_t r = 0; r < x.size(); ++r) predicted.push_back(classify(x[r], y[r]));
  const std::size_t wrong = add_misclassifications(plot, x, y, truth, predicted);
  std::vector<RGBA> colors;
  for (std::size_t c = 0; c < class_names.size(); ++c) colors.push_back(graphics::class_color(c));
  if (o.legend) plot.legend(class_names, colors);
  plot.title(o.title).subtitle(std::format("{} of {} points misclassified", wrong, x.size())).x_label(o.x_label).y_label(o.y_label);
  return plot;
}

graphics::RLayout plot_classifier_comparison(const std::vector<NamedPlaneClassifier>& classifiers, const std::vector<double>& x,
                                             const std::vector<double>& y, const std::vector<std::size_t>& truth,
                                             const std::vector<std::string>& class_names, const DecisionRegionOptions& options,
                                             std::size_t columns) {
  if (classifiers.empty()) throw std::invalid_argument("plot_classifier_comparison: no classifiers");
  if (columns == 0) throw std::invalid_argument("plot_classifier_comparison: columns must be at least 1");
  if (x.empty()) throw std::invalid_argument("plot_classifier_comparison: no points");
  auto o = options;
  if (!o.box) {
    const auto [x0, x1] = std::ranges::minmax(x);
    const auto [y0, y1] = std::ranges::minmax(y);
    const double px = std::max(1e-6, 0.06 * (x1 - x0)), py = std::max(1e-6, 0.08 * (y1 - y0));
    o.box = std::array<double, 4>{x0 - px, x1 + px, y0 - py, y1 + py};
  }
  const std::size_t k = classifiers.size(), cols = std::min(k, columns), rows = (k + cols - 1) / cols;
  auto layout = graphics::RLayout::create(rows, cols);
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
  if (x.size() != y.size() || x.size() != truth.size() || x.size() != predicted.size())
    throw std::invalid_argument("add_misclassifications: sizes differ");
  std::vector<double> ex, ey, cx, cy;
  std::vector<RGBA>   ec, cc;
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (truth[i] == predicted[i]) cx.push_back(x[i]), cy.push_back(y[i]), cc.push_back(graphics::class_color(truth[i]));
    else ex.push_back(x[i]), ey.push_back(y[i]), ec.push_back(graphics::class_color(truth[i]));
  }
  if (!cx.empty()) plot.points_colored(cx, cy, cc, 3.5);
  if (!ex.empty()) {
    plot.points(ex, ey, RGBA{17, 24, 39}, 7.5);
    plot.points_colored(ex, ey, ec, 5.0);
  }
  return ex.size();
}

} // namespace datamunge::stats
