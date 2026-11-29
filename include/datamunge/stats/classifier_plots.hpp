#pragma once

/// @file classifier_plots.hpp
/// @brief Model-agnostic classifier evaluation: confusion matrices, ROC, precision–recall,
///        calibration, threshold, gains/lift, DET, Kolmogorov–Smirnov, decision and cost curves,
///        per-class metrics, and decision-region views for any classifier given as a function.
///
/// Binary functions take labels coded 0/1 (1 is the positive class) and scores where larger
/// means more likely positive. Each figure has a computation function returning the plotted
/// numbers, so tests and reports can check the picture against the model.

#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Counts of true (rows) against predicted (columns) labels.
/// @par Example
/// See confusion_matrix().
struct ConfusionMatrix {
  std::vector<std::string> labels;               ///< Class labels, row and column order.
  std::vector<std::vector<std::size_t>> counts;  ///< counts[t][p]: true t predicted p.

  /// @brief Row-normalized rates (each row sums to one; empty rows stay zero).
  /// @return Rates with the shape of counts.
  /// @par Example
  /// @code
  /// const auto cm = dm::stats::confusion_matrix({"a", "a", "b"}, {"a", "b", "b"});
  /// std::println("{}", cm.row_rates()[0][1]); // 0.5
  /// @endcode
  std::vector<std::vector<double>> row_rates() const;

  /// @brief Share of all observations on the diagonal.
  /// @return Accuracy in [0, 1] (0 when empty).
  /// @par Example
  /// @code
  /// std::println("{}", dm::stats::confusion_matrix({"a", "b"}, {"a", "a"}).accuracy()); // 0.5
  /// @endcode
  double accuracy() const;
};

/// @brief Tabulates true against predicted labels (R's `table(truth, predicted)`).
/// @param truth True label per observation.
/// @param predicted Predicted label per observation.
/// @param labels Class order; empty uses the sorted union of both label sets.
/// @return The matrix.
/// @throws std::invalid_argument If sizes differ or a label is missing from @p labels.
/// @par Example
/// @code
/// const auto cm = dm::stats::confusion_matrix({"a", "a", "b"}, {"a", "b", "b"});
/// std::println("{} {}", cm.counts[0][0], cm.counts[1][1]); // 1 1
/// @endcode
ConfusionMatrix confusion_matrix(const std::vector<std::string>& truth, const std::vector<std::string>& predicted,
                                 std::vector<std::string> labels = {});

/// @brief Draws a confusion matrix as an annotated heatmap: counts, or row-normalized rates with
///        the counts in brackets.
/// @param truth True labels.
/// @param predicted Predicted labels.
/// @param normalize Colour by row rates (recall per class) instead of counts.
/// @param labels Class order (as confusion_matrix()).
/// @return The plot, rows true classes and columns predicted classes.
/// @throws std::invalid_argument As confusion_matrix().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_confusion_matrix({"a", "a", "b"}, {"a", "b", "b"});
/// std::println("{}", p.x_label_text()); // predicted
/// @endcode
/// @par References
/// - S. V. Stehman (1997). "Selecting and Interpreting Measures of Thematic Classification
///   Accuracy". Remote Sensing of Environment 62(1), 77-89. doi:10.1016/S0034-4257(97)00083-7
graphics::RPlot plot_confusion_matrix(const std::vector<std::string>& truth, const std::vector<std::string>& predicted,
                                      bool normalize = false, std::vector<std::string> labels = {});

/// @brief Receiver operating characteristic of one score vector.
/// @par Example
/// See roc_curve().
struct RocCurve {
  std::vector<double> fpr;         ///< False-positive rate at each threshold, from 0 to 1.
  std::vector<double> tpr;         ///< True-positive rate at each threshold, from 0 to 1.
  std::vector<double> thresholds;  ///< Score threshold (predict positive when score ≥ threshold); +inf first.
  double auc{0};                   ///< Area under the curve (trapezoidal; ties count one half).
};

/// @brief Computes the empirical ROC curve, one point per distinct score.
/// @param truth Labels 0/1 with both classes present.
/// @param scores Finite scores, larger meaning more likely positive.
/// @return The curve and its area.
/// @throws std::invalid_argument If sizes differ, labels are not 0/1, a class is missing, or a
///         score is not finite.
/// @par Example
/// @code
/// const auto r = dm::stats::roc_curve({0, 0, 1, 1}, {0.1, 0.4, 0.35, 0.8});
/// std::println("{} {}", r.auc, r.fpr.size()); // 0.75 5
/// @endcode
/// @par References
/// - T. Fawcett (2006). "An Introduction to ROC Analysis". Pattern Recognition Letters 27(8),
///   861-874. doi:10.1016/j.patrec.2005.10.010
RocCurve roc_curve(const std::vector<int>& truth, const std::vector<double>& scores);

/// @brief Index of the ROC point that maximizes Youden's J = TPR − FPR.
/// @param curve An ROC curve.
/// @return The index into the curve's vectors (first on ties).
/// @par Example
/// @code
/// const auto r = dm::stats::roc_curve({0, 0, 1, 1}, {0.1, 0.4, 0.35, 0.8});
/// std::println("{}", r.thresholds[dm::stats::youden_index(r)]); // 0.8
/// @endcode
/// @par References
/// - W. J. Youden (1950). "Index for Rating Diagnostic Tests". Cancer 3(1), 32-35.
///   doi:10.1002/1097-0142(1950)3:1<32::AID-CNCR2820030106>3.0.CO;2-3
std::size_t youden_index(const RocCurve& curve);

/// @brief Options for plot_roc().
/// @par Example
/// @code
/// dm::stats::RocPlotOptions o{.names = {"model"}, .band = true};
/// std::println("{}", o.band); // true
/// @endcode
struct RocPlotOptions {
  std::vector<std::string> names;  ///< One name per score vector (legend); empty numbers them.
  bool auc_ci{true};               ///< Add DeLong confidence intervals for each AUC to the legend.
  double conf_level{0.95};         ///< Level of the AUC intervals and the band.
  bool band{false};                ///< Pointwise Wilson band for the TPR of the first curve.
  bool mark_youden{true};          ///< Mark the Youden-optimal point of each curve.
  std::optional<double> operating_threshold; ///< Mark the point at this threshold instead.
};

/// @brief Draws one or several ROC curves with their AUCs, a chance line and marked operating
///        points (pROC's `plot.roc()`).
///
/// The legend reads "name: AUC 0.912 (0.861–0.963)" with DeLong intervals. The optional band
/// is a pointwise Wilson score interval for the true-positive rate at each point of the first
/// curve, treating the positives as a binomial sample.
/// @param truth Labels 0/1.
/// @param scores One score vector per model.
/// @param options Names, intervals, band and operating point.
/// @return The plot on [0, 1]² with axes "False positive rate" and "True positive rate".
/// @throws std::invalid_argument As roc_curve(), or if names do not match.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_roc({0, 0, 1, 1, 0, 1}, {{0.1, 0.4, 0.35, 0.8, 0.2, 0.9}});
/// std::println("{}", p.legend_entries()[0].label.substr(0, 12)); // 1: AUC 0.889
/// @endcode
/// @par References
/// - X. Robin et al. (2011). "pROC: an open-source package for R and S+ to analyze and compare ROC
///   curves". BMC Bioinformatics 12, 77. doi:10.1186/1471-2105-12-77
/// - E. R. DeLong, D. M. DeLong and D. L. Clarke-Pearson (1988). "Comparing the Areas under Two or
///   More Correlated ROC Curves". Biometrics 44(3), 837-845. doi:10.2307/2531595
/// - E. B. Wilson (1927). "Probable Inference, the Law of Succession, and Statistical Inference".
///   JASA 22(158), 209-212. doi:10.1080/01621459.1927.10502953
graphics::RPlot plot_roc(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                         const RocPlotOptions& options = {});

/// @brief One-vs-rest ROC curves for a multiclass probability matrix with micro and macro averages.
/// @par Example
/// See multiclass_roc().
struct MulticlassRoc {
  std::vector<std::string> classes;  ///< Class names.
  std::vector<RocCurve> per_class;   ///< Class k against the rest.
  RocCurve micro;                    ///< All (observation, class) pairs pooled.
  std::vector<double> macro_fpr;     ///< Common FPR grid of the macro average.
  std::vector<double> macro_tpr;     ///< Mean of the per-class TPRs interpolated on the grid.
  double macro_auc{0};               ///< Mean of the per-class AUCs.
};

/// @brief Computes one-vs-rest ROC curves for each class, the micro average (pooled indicator
///        and score pairs) and the macro average (mean TPR on a common FPR grid).
/// @param truth True class index per observation (0-based, below the number of classes).
/// @param probabilities n × K scores, row i holding class scores for observation i.
/// @param classes K class names.
/// @return The curves.
/// @throws std::invalid_argument If shapes differ, an index is out of range, or a class has no
///         positives or no negatives.
/// @par Example
/// @code
/// const auto m = dm::stats::multiclass_roc({0, 1, 2}, {{0.8, 0.1, 0.1}, {0.2, 0.7, 0.1}, {0.1, 0.2, 0.7}},
///                                          {"a", "b", "c"});
/// std::println("{} {}", m.per_class.size(), m.macro_auc); // 3 1
/// @endcode
/// @par References
/// - D. J. Hand and R. J. Till (2001). "A Simple Generalisation of the Area Under the ROC Curve for
///   Multiple Class Classification Problems". Machine Learning 45(2), 171-186. doi:10.1023/A:1010920819831
MulticlassRoc multiclass_roc(const std::vector<std::size_t>& truth, const std::vector<std::vector<double>>& probabilities,
                             const std::vector<std::string>& classes);

/// @brief Draws the per-class one-vs-rest curves with the micro (dashed-looking grey) and macro
///        (black) averages and their AUCs in the legend.
/// @param roc Output of multiclass_roc().
/// @return The plot.
/// @par Example
/// @code
/// const auto m = dm::stats::multiclass_roc({0, 1, 2, 0}, {{0.8, 0.1, 0.1}, {0.2, 0.7, 0.1}, {0.1, 0.2, 0.7},
///                                          {0.5, 0.4, 0.1}}, {"a", "b", "c"});
/// std::println("{}", dm::stats::plot_multiclass_roc(m).legend_entries().size()); // 5
/// @endcode
graphics::RPlot plot_multiclass_roc(const MulticlassRoc& roc);

/// @brief Precision–recall curve of one score vector.
/// @par Example
/// See pr_curve().
struct PrCurve {
  std::vector<double> recall;      ///< Recall at each threshold, increasing from 0.
  std::vector<double> precision;   ///< Precision at each threshold (1 at recall 0).
  std::vector<double> thresholds;  ///< Score thresholds (+inf first).
  double average_precision{0};     ///< Σ (R_k − R_{k−1}) P_k, scikit-learn's definition.
  double prevalence{0};            ///< Share of positives: the no-skill precision.
};

/// @brief Computes the precision–recall curve and average precision.
/// @param truth Labels 0/1 with at least one positive.
/// @param scores Finite scores.
/// @return The curve.
/// @throws std::invalid_argument As roc_curve().
/// @par Example
/// @code
/// const auto pr = dm::stats::pr_curve({0, 0, 1, 1}, {0.1, 0.4, 0.35, 0.8});
/// std::println("{:.4f} {}", pr.average_precision, pr.prevalence); // 0.8333 0.5
/// @endcode
/// @par References
/// - J. Davis and M. Goadrich (2006). "The Relationship Between Precision-Recall and ROC Curves".
///   Proc. ICML, 233-240. doi:10.1145/1143844.1143874
PrCurve pr_curve(const std::vector<int>& truth, const std::vector<double>& scores);

/// @brief Draws precision against recall as step curves, with average precision in the legend
///        and the prevalence (no-skill) line.
/// @param truth Labels 0/1.
/// @param scores One score vector per model.
/// @param names One name per model; empty numbers them.
/// @return The plot.
/// @throws std::invalid_argument As pr_curve().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_precision_recall({0, 0, 1, 1}, {{0.1, 0.4, 0.35, 0.8}}, {"m"});
/// std::println("{}", p.legend_entries()[0].label); // m: AP 0.833
/// @endcode
graphics::RPlot plot_precision_recall(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                                      const std::vector<std::string>& names = {});

/// @brief Reliability-diagram bins.
/// @par Example
/// See calibration_curve().
struct CalibrationCurve {
  std::vector<double> mean_predicted;  ///< Mean predicted probability in each nonempty bin.
  std::vector<double> observed;        ///< Observed share of positives in each nonempty bin.
  std::vector<std::size_t> count;      ///< Observations per nonempty bin.
  std::vector<double> lower;           ///< Wilson lower bound for observed.
  std::vector<double> upper;           ///< Wilson upper bound for observed.
  double ece{0};                       ///< Expected calibration error Σ (n_b/n)|obs_b − pred_b|.
  double brier{0};                     ///< Brier score mean (p − y)².
};

/// @brief Bins predicted probabilities into @p bins equal-width bins on [0, 1] and compares the
///        mean prediction with the observed frequency in each.
/// @param truth Labels 0/1.
/// @param probability Predicted probabilities in [0, 1].
/// @param bins Number of bins (at least 1).
/// @return The nonempty bins, ECE and Brier score.
/// @throws std::invalid_argument If sizes differ, labels are not 0/1, or a probability is outside [0, 1].
/// @par Example
/// @code
/// const auto c = dm::stats::calibration_curve({0, 1, 1, 0}, {0.1, 0.9, 0.8, 0.3}, 2);
/// std::println("{} {}", c.observed[0], c.observed[1]); // 0 1
/// @endcode
/// @par References
/// - M. P. Naeini, G. F. Cooper and M. Hauskrecht (2015). "Obtaining Well Calibrated Probabilities
///   Using Bayesian Binning". Proc. AAAI, 2901-2907.
CalibrationCurve calibration_curve(const std::vector<int>& truth, const std::vector<double>& probability,
                                   std::size_t bins = 10);

/// @brief Draws a reliability diagram: observed frequency against mean predicted probability with
///        Wilson intervals and the diagonal, and a histogram of the predictions underneath, with the
///        ECE in the legend.
/// @param truth Labels 0/1.
/// @param probabilities One probability vector per model.
/// @param names One name per model.
/// @param bins Number of bins.
/// @return The plot.
/// @throws std::invalid_argument As calibration_curve().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_calibration({0, 1, 1, 0}, {{0.1, 0.9, 0.8, 0.3}}, {"m"}, 2);
/// std::println("{}", p.legend_entries()[0].label); // m: ECE 0.175
/// @endcode
/// @par References
/// - M. H. DeGroot and S. E. Fienberg (1983). "The Comparison and Evaluation of Forecasters".
///   The Statistician 32(1/2), 12-22. doi:10.2307/2987588
graphics::RPlot plot_calibration(const std::vector<int>& truth, const std::vector<std::vector<double>>& probabilities,
                                 const std::vector<std::string>& names = {}, std::size_t bins = 10);

/// @brief Binary metrics as functions of the decision threshold.
/// @par Example
/// See threshold_curve().
struct ThresholdCurve {
  std::vector<double> thresholds;   ///< Distinct scores, increasing (predict positive when score ≥ t).
  std::vector<double> sensitivity;  ///< TPR at each threshold.
  std::vector<double> specificity;  ///< TNR at each threshold.
  std::vector<double> precision;    ///< PPV at each threshold (1 when nothing is predicted positive).
  std::vector<double> f1;           ///< Harmonic mean of precision and sensitivity.
};

/// @brief Computes sensitivity, specificity, precision and F1 at every distinct score.
/// @param truth Labels 0/1.
/// @param scores Finite scores.
/// @return The curves.
/// @throws std::invalid_argument As roc_curve().
/// @par Example
/// @code
/// const auto t = dm::stats::threshold_curve({0, 1}, {0.2, 0.7});
/// std::println("{} {}", t.sensitivity[1], t.specificity[1]); // 1 1
/// @endcode
ThresholdCurve threshold_curve(const std::vector<int>& truth, const std::vector<double>& scores);

/// @brief Draws sensitivity, specificity, precision and F1 against the threshold, with the
///        F1-optimal threshold marked.
/// @param truth Labels 0/1.
/// @param scores Finite scores.
/// @return The plot.
/// @throws std::invalid_argument As threshold_curve().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_thresholds({0, 0, 1, 1}, {0.1, 0.4, 0.35, 0.8});
/// std::println("{}", p.series().size()); // 4
/// @endcode
graphics::RPlot plot_thresholds(const std::vector<int>& truth, const std::vector<double>& scores);

/// @brief Cumulative gains and lift.
/// @par Example
/// See gains_curve().
struct GainsCurve {
  std::vector<double> share_targeted;  ///< Share of cases targeted (highest scores first), from 0.
  std::vector<double> share_captured;  ///< Share of all positives among them.
  std::vector<double> lift;            ///< share_captured / share_targeted (NaN at 0).
};

/// @brief Computes the cumulative gains (and lift) of targeting cases in decreasing score order;
///        tied scores are targeted together.
/// @param truth Labels 0/1 with at least one positive.
/// @param scores Finite scores.
/// @return The curve.
/// @throws std::invalid_argument As roc_curve().
/// @par Example
/// @code
/// const auto g = dm::stats::gains_curve({1, 0, 1, 0}, {0.9, 0.8, 0.7, 0.1});
/// std::println("{} {}", g.share_captured[1], g.lift[1]); // 0.5 2
/// @endcode
GainsCurve gains_curve(const std::vector<int>& truth, const std::vector<double>& scores);

/// @brief Draws cumulative gains (with the random and perfect references) beside lift.
/// @param truth Labels 0/1.
/// @param scores One score vector per model.
/// @param names One name per model.
/// @return A two-panel layout.
/// @par Example
/// @code
/// const auto f = dm::stats::plot_gains_lift({1, 0, 1, 0}, {{0.9, 0.8, 0.7, 0.1}});
/// std::println("{}", f.panel_count()); // 2
/// @endcode
graphics::RLayout plot_gains_lift(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                                  const std::vector<std::string>& names = {});

/// @brief Draws detection error trade-off curves: miss rate (FNR) against false-alarm rate (FPR)
///        on normal-deviate (probit) axes, where binormal ROC curves become straight lines.
/// @param truth Labels 0/1.
/// @param scores One score vector per model.
/// @param names One name per model.
/// @return The plot; axis ticks are labelled in percent.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_det({0, 0, 1, 1}, {{0.1, 0.4, 0.35, 0.8}});
/// std::println("{}", p.x_label_text()); // False alarm rate
/// @endcode
/// @par References
/// - A. Martin, G. Doddington, T. Kamm, M. Ordowski and M. Przybocki (1997). "The DET Curve in
///   Assessment of Detection Task Performance". Proc. Eurospeech, 1895-1898.
graphics::RPlot plot_det(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                         const std::vector<std::string>& names = {});

/// @brief Kolmogorov–Smirnov separation of the two classes' score distributions.
/// @par Example
/// See ks_separation().
struct KsSeparation {
  double statistic{0};  ///< max |F_1(s) − F_0(s)|.
  double at_score{0};   ///< Score where the gap is largest.
};

/// @brief Computes the two-sample KS statistic between positive and negative scores.
/// @param truth Labels 0/1.
/// @param scores Finite scores.
/// @return The statistic and its location.
/// @throws std::invalid_argument As roc_curve().
/// @par Example
/// @code
/// const auto k = dm::stats::ks_separation({0, 0, 1, 1}, {0.1, 0.2, 0.6, 0.9});
/// std::println("{} {}", k.statistic, k.at_score); // 1 0.2
/// @endcode
KsSeparation ks_separation(const std::vector<int>& truth, const std::vector<double>& scores);

/// @brief Draws both classes' score ECDFs with the maximum vertical gap marked.
/// @param truth Labels 0/1.
/// @param scores Finite scores.
/// @return The plot.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_ks({0, 0, 1, 1}, {0.1, 0.2, 0.6, 0.9});
/// std::println("{}", p.title_text()); // KS separation: D = 1
/// @endcode
/// @par References
/// - N. Smirnov (1948). "Table for Estimating the Goodness of Fit of Empirical Distributions".
///   Annals of Mathematical Statistics 19(2), 279-281. doi:10.1214/aoms/1177730256
graphics::RPlot plot_ks(const std::vector<int>& truth, const std::vector<double>& scores);

/// @brief Draws overlaid histograms of the predicted scores for each true class.
/// @param truth True class index per observation.
/// @param scores Score per observation (for example the probability of one class).
/// @param classes Class names (index order).
/// @param bins Number of bins over the score range.
/// @return The plot.
/// @throws std::invalid_argument If sizes differ or an index is out of range.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_score_histograms({0, 1}, {0.2, 0.8}, {"no", "yes"}, 4);
/// std::println("{}", p.legend_entries().size()); // 2
/// @endcode
graphics::RPlot plot_score_histograms(const std::vector<std::size_t>& truth, const std::vector<double>& scores,
                                      const std::vector<std::string>& classes, std::size_t bins = 20);

/// @brief Net benefit of a model across threshold probabilities.
/// @par Example
/// See decision_curve().
struct DecisionCurve {
  std::vector<double> thresholds;   ///< Threshold probabilities p_t.
  std::vector<double> net_benefit;  ///< TP/n − FP/n · p_t/(1 − p_t) when treating p ≥ p_t.
  std::vector<double> treat_all;    ///< Net benefit of treating everyone.
};

/// @brief Computes the decision curve on a grid of thresholds.
/// @param truth Labels 0/1.
/// @param probability Predicted probabilities.
/// @param thresholds Threshold grid in [0, 1); empty uses 0.01, 0.02, …, 0.99.
/// @return The curve; treat-none is zero everywhere.
/// @throws std::invalid_argument If sizes differ or a threshold is outside [0, 1).
/// @par Example
/// @code
/// const auto d = dm::stats::decision_curve({1, 0}, {0.9, 0.2}, {0.5});
/// std::println("{} {}", d.net_benefit[0], d.treat_all[0]); // 0.5 0
/// @endcode
/// @par References
/// - A. J. Vickers and E. B. Elkin (2006). "Decision Curve Analysis: A Novel Method for Evaluating
///   Prediction Models". Medical Decision Making 26(6), 565-574. doi:10.1177/0272989X06295361
DecisionCurve decision_curve(const std::vector<int>& truth, const std::vector<double>& probability,
                             std::vector<double> thresholds = {});

/// @brief Draws net benefit against threshold probability for each model, with treat-all and
///        treat-none references.
/// @param truth Labels 0/1.
/// @param probabilities One probability vector per model.
/// @param names One name per model.
/// @return The plot.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_decision_curve({1, 0, 1}, {{0.9, 0.2, 0.6}}, {"m"});
/// std::println("{}", p.legend_entries().size()); // 3
/// @endcode
graphics::RPlot plot_decision_curve(const std::vector<int>& truth, const std::vector<std::vector<double>>& probabilities,
                                    const std::vector<std::string>& names = {});

/// @brief Drummond–Holte cost curve: normalized expected cost against the probability-cost of
///        the positive class, as the lower envelope of one line per ROC point.
/// @par Example
/// See cost_curve().
struct CostCurve {
  std::vector<double> pc;        ///< Probability-cost values on a grid from 0 to 1.
  std::vector<double> envelope;  ///< Minimum normalized expected cost over the ROC points.
  double area{0};                ///< Area under the envelope (expected cost over uniform pc).
};

/// @brief Computes the cost-curve lower envelope of an ROC curve on @p grid points.
/// @param roc ROC curve.
/// @param grid Number of pc values (at least 2).
/// @return The envelope; for each ROC point (FPR, TPR) the line is (1 − TPR)·pc + FPR·(1 − pc).
/// @par Example
/// @code
/// const auto c = dm::stats::cost_curve(dm::stats::roc_curve({0, 1}, {0.2, 0.7}), 3);
/// std::println("{} {}", c.envelope[1], c.area); // 0 0
/// @endcode
/// @par References
/// - C. Drummond and R. C. Holte (2006). "Cost Curves: An Improved Method for Visualizing
///   Classifier Performance". Machine Learning 65(1), 95-130. doi:10.1007/s10994-006-8199-5
CostCurve cost_curve(const RocCurve& roc, std::size_t grid = 201);

/// @brief Draws each model's cost-curve envelope with the trivial classifiers (always negative,
///        always positive) as references, and the lines of individual ROC points faintly.
/// @param truth Labels 0/1.
/// @param scores One score vector per model.
/// @param names One name per model.
/// @return The plot.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_cost_curve({0, 0, 1, 1}, {{0.1, 0.4, 0.35, 0.8}});
/// std::println("{}", p.x_label_text()); // Probability cost PC(+)
/// @endcode
graphics::RPlot plot_cost_curve(const std::vector<int>& truth, const std::vector<std::vector<double>>& scores,
                                const std::vector<std::string>& names = {});

/// @brief Precision, recall and F1 for one class.
struct ClassMetrics {
  std::string label;       ///< Class.
  double precision{0};     ///< TP / (TP + FP); 0 when nothing is predicted as the class.
  double recall{0};        ///< TP / (TP + FN); 0 when the class is absent.
  double f1{0};            ///< Harmonic mean (0 when both are 0).
  std::size_t support{0};  ///< True members of the class.
};

/// @brief Per-class precision, recall, F1 and support from a confusion matrix
///        (scikit-learn's `classification_report`).
/// @param cm Confusion matrix.
/// @return One entry per class, in the matrix's label order.
/// @par Example
/// @code
/// const auto m = dm::stats::class_metrics(dm::stats::confusion_matrix({"a", "a", "b"}, {"a", "b", "b"}));
/// std::println("{} {} {}", m[1].precision, m[1].recall, m[0].support); // 0.5 1 2
/// @endcode
std::vector<ClassMetrics> class_metrics(const ConfusionMatrix& cm);

/// @brief Draws grouped bars of precision, recall and F1 per class with the support in each label.
/// @param truth True labels.
/// @param predicted Predicted labels.
/// @return The plot.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_class_metrics({"a", "a", "b"}, {"a", "b", "b"});
/// std::println("{} {}", p.series().size(), p.series()[2].label); // 3 F1
/// @endcode
graphics::RPlot plot_class_metrics(const std::vector<std::string>& truth, const std::vector<std::string>& predicted);

/// @brief Class-probability function for two plotted coordinates.
using ProbabilityField = std::function<std::vector<double>(double x, double y)>;

/// @brief Options for plot_probability_surface().
/// @par Example
/// @code
/// dm::stats::ProbabilitySurfaceOptions o{.class_index = 1};
/// std::println("{}", o.class_index); // 1
/// @endcode
struct ProbabilitySurfaceOptions {
  std::size_t class_index{1};       ///< Class whose probability is shaded.
  std::size_t resolution{80};       ///< Grid points per axis.
  std::vector<double> levels{0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}; ///< Band edges.
  bool boundaries{true};            ///< Draw the 0.5 contour (two classes) or the argmax boundaries.
};

/// @brief Shades a plane by one class's predicted probability (filled contours with a colour bar)
///        and draws the decision boundary, for any classifier given as a probability function.
///
/// With two classes the boundary is the 0.5 contour of the shaded class; with more it is where
/// the most probable class changes, traced as the 0.5 contour of each class's "is the argmax"
/// indicator.
/// @param probability Function returning class probabilities at (x, y).
/// @param box {x_min, x_max, y_min, y_max}.
/// @param options Class, resolution, levels and boundaries.
/// @return The plot.
/// @throws std::invalid_argument If the box is not increasing or class_index is out of range.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_probability_surface(
///     [](double x, double) { const double q = 1 / (1 + std::exp(-4 * x)); return std::vector<double>{1 - q, q}; },
///     {-1, 1, -1, 1}, {.resolution = 20});
/// std::println("{}", p.x_max() > 1); // true
/// @endcode
graphics::RPlot plot_probability_surface(const ProbabilityField& probability, const std::array<double, 4>& box,
                                         const ProbabilitySurfaceOptions& options = {});

/// @brief A classifier as a function from a full feature vector to a class index.
using FeatureClassifier = std::function<std::size_t(const std::vector<double>& features)>;

/// @brief Draws a classifier's decision regions over two chosen features while every other
///        feature is held at the value in @p base (for example the training means).
/// @param classify Classifier on full feature vectors.
/// @param base Values of all features; entries i and j are replaced on the grid.
/// @param i Feature on the x axis.
/// @param j Feature on the y axis.
/// @param box {x_min, x_max, y_min, y_max}.
/// @param class_names Class names (legend), index order.
/// @param resolution Cells per axis.
/// @return The plot, with a subtitle listing the held values.
/// @throws std::invalid_argument If i or j is out of range or equal, or the box is not increasing.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_decision_regions_slice(
///     [](const std::vector<double>& f) { return f[0] + f[2] > 1 ? std::size_t{1} : std::size_t{0}; },
///     {0, 0, 0.5}, 0, 1, {0, 1, 0, 1}, {"low", "high"}, 20);
/// std::println("{}", p.subtitle_text()); // held: x3 = 0.5
/// @endcode
graphics::RPlot plot_decision_regions_slice(const FeatureClassifier& classify, const std::vector<double>& base,
                                            std::size_t i, std::size_t j, const std::array<double, 4>& box,
                                            const std::vector<std::string>& class_names, std::size_t resolution = 150,
                                            const std::vector<std::string>& feature_names = {});

/// @brief Draws a high-dimensional classifier's decision regions in the plane of the first two
///        principal components of @p data: each grid point (s₁, s₂) is mapped back to feature
///        space as mean + s₁v₁ + s₂v₂ and classified there, and the observations are drawn at
///        their scores coloured by true class.
/// @param data Observations (rows) of the features the classifier takes.
/// @param truth True class index per observation.
/// @param classify Classifier on full feature vectors.
/// @param class_names Class names.
/// @param resolution Cells per axis.
/// @return The plot, with axis labels giving each component's share of variance. The subtitle
///         compares "K of N points lie in another class's region" (the class of each point's
///         two-component reconstruction) with how many observations are misclassified, because
///         the map shows reconstructions, not the observations.
/// @throws std::invalid_argument If data are empty or ragged or sizes differ.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_decision_regions_pca({{0, 0, 0}, {1, 1, 0}, {2, 2, 1}, {3, 3, 1}}, {0, 0, 1, 1},
///     [](const std::vector<double>& f) { return f[0] > 1.5 ? std::size_t{1} : std::size_t{0}; }, {"a", "b"}, 20);
/// std::println("{}", p.x_label_text().substr(0, 3)); // PC1
/// std::println("{}", p.subtitle_text()); // 0 of 4 points lie in another class's region; 0 are misclassified
/// @endcode
/// @par References
/// - I. T. Jolliffe (2002). Principal Component Analysis, 2nd ed. Springer. doi:10.1007/b98835
graphics::RPlot plot_decision_regions_pca(const std::vector<std::vector<double>>& data,
                                          const std::vector<std::size_t>& truth, const FeatureClassifier& classify,
                                          const std::vector<std::string>& class_names, std::size_t resolution = 150);

/// @brief A two-predictor classifier as a function from (x, y) to a class index.
using PlaneClassifier = std::function<std::size_t(double x, double y)>;

/// @brief Options for plot_decision_regions().
struct DecisionRegionOptions {
  std::optional<std::array<double, 4>> box;      ///< {x_min, x_max, y_min, y_max}; default: the data range padded 6% in x and 8% in y.
  std::size_t resolution{150};                   ///< Cells per axis (at least 2).
  std::string title{"Decision regions"};         ///< Plot title.
  std::string x_label{"x1"};                     ///< X-axis label.
  std::string y_label{"x2"};                     ///< Y-axis label.
  bool legend{true};                             ///< Draw the class legend.
};

/// @brief Draws any two-predictor classifier's decision regions with its training points on top,
///        coloured by true class, and rings the points it misclassifies.
///
/// The plane is shaded by the class @p classify returns at each cell centre (see
/// graphics::add_class_regions()); the points are then classified by @p classify too, so the
/// rings and the subtitle "K of N points misclassified" agree with the shading.
/// @param classify Classifier on the plane.
/// @param x Horizontal coordinates of the points.
/// @param y Vertical coordinates.
/// @param truth True class index per point (into @p class_names).
/// @param class_names Class names, index order (legend).
/// @param options Box, resolution and labels.
/// @return The plot.
/// @throws std::invalid_argument If sizes differ, there are no points, a class index is out of range, or the box is not increasing.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_decision_regions([](double x, double) { return x > 0.5 ? std::size_t{1} : std::size_t{0}; },
///     {0.1, 0.4, 0.6, 0.9}, {0, 1, 0, 1}, {0, 1, 1, 1}, {"a", "b"}, {.resolution = 20});
/// std::println("{}", p.subtitle_text()); // 1 of 4 points misclassified
/// @endcode
/// @see graphics::add_class_regions(), plot_decision_regions_slice(), plot_probability_surface()
graphics::RPlot plot_decision_regions(const PlaneClassifier& classify, const std::vector<double>& x, const std::vector<double>& y,
                                      const std::vector<std::size_t>& truth, const std::vector<std::string>& class_names,
                                      const DecisionRegionOptions& options = {});

/// @brief One named classifier for plot_classifier_comparison().
struct NamedPlaneClassifier {
  std::string name;          ///< Panel title.
  PlaneClassifier classify;  ///< The classifier.
};

/// @brief Draws several classifiers' decision regions on the same points, one panel each, on one
///        shared box, so their boundaries can be compared directly.
///
/// Each panel is plot_decision_regions() with the panel's name as title and its own error count
/// as subtitle; only the first panel keeps the legend. The box is options.box, or the padded data
/// range, for every panel.
/// @param classifiers The classifiers, in panel order (at least one).
/// @param x Horizontal coordinates of the points.
/// @param y Vertical coordinates.
/// @param truth True class index per point.
/// @param class_names Class names.
/// @param options Shared box, resolution and axis labels (the title is ignored).
/// @param columns Panels per row (at least 1).
/// @return The layout, ⌈k / columns⌉ rows by min(k, columns) columns.
/// @throws std::invalid_argument If there are no classifiers or columns is 0, or as plot_decision_regions().
/// @par Example
/// @code
/// const auto l = dm::stats::plot_classifier_comparison(
///     {{"x > 0.5", [](double x, double) { return x > 0.5 ? std::size_t{1} : std::size_t{0}; }},
///      {"y > 0.5", [](double, double y) { return y > 0.5 ? std::size_t{1} : std::size_t{0}; }}},
///     {0.1, 0.4, 0.6, 0.9}, {0, 1, 0, 1}, {0, 1, 1, 1}, {"a", "b"}, {.resolution = 20});
/// std::println("{} | {}", l.panel(0).subtitle_text(), l.panel(1).subtitle_text()); // 1 of 4 points misclassified | 1 of 4 points misclassified
/// @endcode
/// @see plot_decision_regions()
graphics::RLayout plot_classifier_comparison(const std::vector<NamedPlaneClassifier>& classifiers, const std::vector<double>& x,
                                             const std::vector<double>& y, const std::vector<std::size_t>& truth,
                                             const std::vector<std::string>& class_names, const DecisionRegionOptions& options = {},
                                             std::size_t columns = 3);

/// @brief Marks misclassified observations on an existing region plot: every point is drawn in its
///        true class's colour, and errors get a black ring and a larger marker.
/// @param plot Plot to draw on (usually from a plot_decision_regions() method).
/// @param x Horizontal coordinates.
/// @param y Vertical coordinates.
/// @param truth True class index per point.
/// @param predicted Predicted class index per point.
/// @return Number of misclassified points.
/// @throws std::invalid_argument If sizes differ.
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// std::println("{}", dm::stats::add_misclassifications(plt, {0, 1}, {0, 1}, {0, 1}, {0, 0})); // 1
/// @endcode
std::size_t add_misclassifications(graphics::RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                                   const std::vector<std::size_t>& truth, const std::vector<std::size_t>& predicted);

} // namespace datamunge::stats
