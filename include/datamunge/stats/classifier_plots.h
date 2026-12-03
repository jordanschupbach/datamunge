/** @file classifier_plots.h
 *  @brief Model-agnostic classifier evaluation (C API): confusion matrices, ROC, multiclass
 *         ROC, precision-recall, calibration, threshold, gains, KS, decision and cost curves,
 *         per-class metrics, and their plots; probability surfaces and decision regions for any
 *         classifier given as a callback.
 *
 *  Plot functions write onto a datamunge_plot_PlotBuilder (normally an empty plot). Curves are
 *  library-allocated: each curve struct owns one block (released with its `_free` function).
 *  Binary labels are ints 0/1; several score vectors are passed as pointers + lengths.
 *
 *  Errors keep the C++ types and messages: DATAMUNGE_INVALID_ARGUMENT ("<fn>: truth and scores
 *  must be nonempty and equally long", "<fn>: labels must be 0 or 1", "<fn>: scores must be
 *  finite", "<fn>: need both positive and negative observations", "<fn>: one name per model",
 *  "confusion_matrix: label not in labels", ...), errors of the plot verbs, of the DeLong
 *  covariance and of the normal quantile, the status of a failing callback, and
 *  DATAMUNGE_NO_MEMORY.
 *
 *  Callbacks run on the calling thread, in the order the C++ API called its std::function
 *  arguments; a failing callback stops the call and its status is returned.
 *
 *  C++: datamunge/stats/classifier_plots.hpp wraps this API (string labels, the result
 *  structs, the panel layouts of plot_gains_lift() and plot_classifier_comparison() stay C++).
 */
#ifndef DATAMUNGE_STATS_CLASSIFIER_PLOTS_H
#define DATAMUNGE_STATS_CLASSIFIER_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ confusion matrix */

/** @brief Confusion counts of string labels (C++ confusion_matrix()).
 *  @param truth True labels.  @param n_truth Their number.
 *  @param predicted Predicted labels.  @param n_predicted Their number (must equal n_truth).
 *  @param labels Label order; NULL / 0 uses the sorted distinct labels of truth and predicted.
 *         With duplicates, the last occurrence of a label receives its counts.
 *  @param n_labels Number of labels.
 *  @param k Receives the number of labels.
 *  @param labels_out Receives the k labels (views into the inputs), library-allocated.
 *  @param counts Receives k x k row-major counts (row = true, column = predicted),
 *         library-allocated.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("confusion_matrix: truth and predicted
 *          differ in length", "confusion_matrix: label not in labels") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_confusion_matrix(const datamunge_text* truth, size_t n_truth,
                                                                 const datamunge_text* predicted, size_t n_predicted,
                                                                 const datamunge_text* labels, size_t n_labels,
                                                                 size_t* k, datamunge_text** labels_out,
                                                                 size_t** counts);

/** @brief Row shares of confusion counts given as (possibly ragged) rows (C++
 *         ConfusionMatrix::row_rates()): each count over its row total, 0 for an empty row.
 *  @param out Receives the shares row after row (sum of @p lengths values). */
DATAMUNGE_C_API void datamunge_stats_confusion_row_rates(const size_t* const* rows, const size_t* lengths,
                                                        size_t n_rows, double* out);

/** @brief Share of the diagonal in all counts, 0 when there are none (C++
 *         ConfusionMatrix::accuracy()). */
DATAMUNGE_C_API double datamunge_stats_confusion_accuracy(const size_t* const* rows, const size_t* lengths,
                                                         size_t n_rows);

/** @brief Per-class precision, recall and F1 of a k x k confusion matrix (C++ ClassMetrics
 *         without the label). */
typedef struct datamunge_stats_ClassMetrics {
  double precision; /**< TP / (TP + FP); 0 when nothing is predicted as the class. */
  double recall;    /**< TP / (TP + FN); 0 when the class is absent. */
  double f1;        /**< Harmonic mean (0 when both are 0). */
  size_t support;   /**< True members of the class. */
} datamunge_stats_ClassMetrics;

/** @brief Metrics of each class of the k x k matrix given as row pointers (C++ class_metrics()).
 *  @param out Receives k metrics. */
DATAMUNGE_C_API void datamunge_stats_class_metrics(const size_t* const* rows, size_t k,
                                                  datamunge_stats_ClassMetrics* out);

/* ------------------------------------------------------------------ curves */

/** @brief ROC curve (C++ RocCurve); @p fpr owns the block of the three arrays. */
typedef struct datamunge_stats_RocCurve {
  double* fpr;        /**< False-positive rate at each threshold, from 0 to 1. */
  double* tpr;        /**< True-positive rate at each threshold. */
  double* thresholds; /**< Score thresholds, +inf first. */
  size_t size;        /**< Number of points. */
  double auc;         /**< Trapezoidal area (ties count one half). */
} datamunge_stats_RocCurve;

/** @brief Releases a curve's arrays (NULL accepted). */
DATAMUNGE_C_API void datamunge_stats_RocCurve_free(datamunge_stats_RocCurve* curve);

/** @brief ROC curve of 0/1 labels against finite scores (C++ roc_curve()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (both classes required) or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_roc_curve(const int* truth, size_t n, const double* scores,
                                                          size_t n_scores, datamunge_stats_RocCurve* out);

/** @brief Index of the Youden-optimal point (largest tpr - fpr, first within 1e-15) over the
 *         first min(n_fpr, n_tpr) points (C++ youden_index()). */
DATAMUNGE_C_API size_t datamunge_stats_youden_index(const double* fpr, size_t n_fpr, const double* tpr, size_t n_tpr);

/** @brief One-vs-rest ROC curves with micro and macro averages (C++ MulticlassRoc). */
typedef struct datamunge_stats_MulticlassRoc {
  datamunge_stats_RocCurve* per_class; /**< One curve per class (library-allocated array). */
  size_t classes;                      /**< Number of classes. */
  datamunge_stats_RocCurve micro;      /**< All (observation, class) pairs pooled. */
  double* macro_fpr;                   /**< Common FPR grid (201 points); owns macro_tpr too. */
  double* macro_tpr;                   /**< Mean interpolated TPR on the grid. */
  size_t macro_size;                   /**< Grid size. */
  double macro_auc;                    /**< Mean of the per-class AUCs. */
} datamunge_stats_MulticlassRoc;

/** @brief Releases a multiclass ROC (NULL accepted). */
DATAMUNGE_C_API void datamunge_stats_MulticlassRoc_free(datamunge_stats_MulticlassRoc* roc);

/** @brief One-vs-rest ROC (C++ multiclass_roc()).
 *  @param truth Class index per observation.  @param n Observations.
 *  @param probabilities @p n row pointers.  @param lengths Row lengths (each must be k).
 *  @param k Number of classes (at least two).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("multiclass_roc: ..." or a per-class
 *          roc_curve error) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_multiclass_roc(const size_t* truth, size_t n,
                                                               const double* const* probabilities,
                                                               const size_t* lengths, size_t k,
                                                               datamunge_stats_MulticlassRoc* out);

/** @brief Borrowed view of one ROC curve for plotting (arrays may differ in length). */
typedef struct datamunge_stats_RocCurveView {
  const double* fpr; /**< False-positive rates. */
  size_t n_fpr;      /**< Their number. */
  const double* tpr; /**< True-positive rates. */
  size_t n_tpr;      /**< Their number. */
  double auc;        /**< Area. */
} datamunge_stats_RocCurveView;

/** @brief Precision-recall curve (C++ PrCurve); @p recall owns the block. */
typedef struct datamunge_stats_PrCurve {
  double* recall;           /**< Recall at each threshold, increasing from 0. */
  double* precision;        /**< Precision at each threshold (1 at recall 0). */
  double* thresholds;       /**< Score thresholds, +inf first. */
  size_t size;              /**< Number of points. */
  double average_precision; /**< Sum of (R_k - R_k-1) P_k. */
  double prevalence;        /**< Share of positives. */
} datamunge_stats_PrCurve;

/** @brief Releases a curve (NULL accepted). */
DATAMUNGE_C_API void datamunge_stats_PrCurve_free(datamunge_stats_PrCurve* curve);

/** @brief Precision-recall curve (C++ pr_curve()); at least one positive required. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pr_curve(const int* truth, size_t n, const double* scores,
                                                         size_t n_scores, datamunge_stats_PrCurve* out);

/** @brief Reliability curve (C++ CalibrationCurve); @p mean_predicted owns the doubles, @p count
 *         is a second allocation. */
typedef struct datamunge_stats_CalibrationCurve {
  double* mean_predicted; /**< Mean predicted probability per nonempty bin. */
  double* observed;       /**< Observed share of positives per nonempty bin. */
  double* lower;          /**< Wilson lower bound. */
  double* upper;          /**< Wilson upper bound. */
  size_t* count;          /**< Observations per nonempty bin. */
  size_t size;            /**< Number of nonempty bins. */
  double ece;             /**< Expected calibration error. */
  double brier;           /**< Brier score. */
} datamunge_stats_CalibrationCurve;

/** @brief Releases a curve (NULL accepted). */
DATAMUNGE_C_API void datamunge_stats_CalibrationCurve_free(datamunge_stats_CalibrationCurve* curve);

/** @brief Reliability curve over @p bins equal bins (C++ calibration_curve()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (labels, finiteness, a positive required,
 *          "calibration_curve: probabilities must lie in [0, 1]") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_calibration_curve(const int* truth, size_t n,
                                                                  const double* probability, size_t n_probability,
                                                                  size_t bins,
                                                                  datamunge_stats_CalibrationCurve* out);

/** @brief Metrics against the decision threshold (C++ ThresholdCurve); @p thresholds owns the
 *         block. */
typedef struct datamunge_stats_ThresholdCurve {
  double* thresholds;  /**< Distinct scores, increasing. */
  double* sensitivity; /**< TPR. */
  double* specificity; /**< TNR. */
  double* precision;   /**< PPV (1 when nothing is predicted positive). */
  double* f1;          /**< F1. */
  size_t size;         /**< Number of thresholds. */
} datamunge_stats_ThresholdCurve;

/** @brief Releases a curve (NULL accepted). */
DATAMUNGE_C_API void datamunge_stats_ThresholdCurve_free(datamunge_stats_ThresholdCurve* curve);

/** @brief Threshold curve (C++ threshold_curve()); both classes required. */
DATAMUNGE_C_API datamunge_status datamunge_stats_threshold_curve(const int* truth, size_t n, const double* scores,
                                                                size_t n_scores,
                                                                datamunge_stats_ThresholdCurve* out);

/** @brief Cumulative gains and lift (C++ GainsCurve); @p share_targeted owns the block. */
typedef struct datamunge_stats_GainsCurve {
  double* share_targeted; /**< Share targeted (highest scores first), from 0. */
  double* share_captured; /**< Share of all positives among them. */
  double* lift;           /**< share_captured / share_targeted (NaN at 0). */
  size_t size;            /**< Number of points. */
} datamunge_stats_GainsCurve;

/** @brief Releases a curve (NULL accepted). */
DATAMUNGE_C_API void datamunge_stats_GainsCurve_free(datamunge_stats_GainsCurve* curve);

/** @brief Gains curve (C++ gains_curve()); at least one positive required. */
DATAMUNGE_C_API datamunge_status datamunge_stats_gains_curve(const int* truth, size_t n, const double* scores,
                                                            size_t n_scores, datamunge_stats_GainsCurve* out);

/** @brief Kolmogorov-Smirnov separation of the class score distributions (C++ KsSeparation). */
typedef struct datamunge_stats_KsSeparation {
  double statistic; /**< max |F_1(s) - F_0(s)|. */
  double at_score;  /**< Score where the gap is largest. */
} datamunge_stats_KsSeparation;

/** @brief KS separation (C++ ks_separation()); both classes required. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ks_separation(const int* truth, size_t n, const double* scores,
                                                              size_t n_scores, datamunge_stats_KsSeparation* out);

/** @brief Net benefit against threshold probability (C++ DecisionCurve); @p thresholds owns the
 *         block. */
typedef struct datamunge_stats_DecisionCurve {
  double* thresholds;  /**< Threshold probabilities. */
  double* net_benefit; /**< TP/n - FP/n p_t/(1 - p_t). */
  double* treat_all;   /**< Net benefit of treating everyone. */
  size_t size;         /**< Number of thresholds. */
} datamunge_stats_DecisionCurve;

/** @brief Releases a curve (NULL accepted). */
DATAMUNGE_C_API void datamunge_stats_DecisionCurve_free(datamunge_stats_DecisionCurve* curve);

/** @brief Decision curve (C++ decision_curve()).
 *  @param thresholds Thresholds in [0, 1); NULL / 0 uses 0.01, ..., 0.99.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("decision_curve: thresholds must lie in
 *          [0, 1)", label errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_decision_curve(const int* truth, size_t n, const double* probability,
                                                               size_t n_probability, const double* thresholds,
                                                               size_t n_thresholds,
                                                               datamunge_stats_DecisionCurve* out);

/** @brief Cost curve (C++ CostCurve); @p pc owns the block. */
typedef struct datamunge_stats_CostCurve {
  double* pc;       /**< Probability-cost grid from 0 to 1. */
  double* envelope; /**< Minimum normalized expected cost over the ROC points. */
  size_t size;      /**< Grid size. */
  double area;      /**< Area under the envelope. */
} datamunge_stats_CostCurve;

/** @brief Releases a curve (NULL accepted). */
DATAMUNGE_C_API void datamunge_stats_CostCurve_free(datamunge_stats_CostCurve* curve);

/** @brief Lower envelope of the cost lines of the ROC points over a grid of max(grid, 2)
 *         probability costs (C++ cost_curve()); uses the first min(n_fpr, n_tpr) points.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cost_curve(const double* fpr, size_t n_fpr, const double* tpr,
                                                           size_t n_tpr, size_t grid, datamunge_stats_CostCurve* out);

/* ------------------------------------------------------------------ plots */

/** @brief Confusion-matrix heatmap with counts or row rates (C++ plot_confusion_matrix()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_confusion_matrix(datamunge_plot_PlotBuilder* p,
                                                                      const datamunge_text* truth, size_t n_truth,
                                                                      const datamunge_text* predicted,
                                                                      size_t n_predicted, bool normalize,
                                                                      const datamunge_text* labels, size_t n_labels);

/** @brief Options of datamunge_stats_plot_roc() (C++ RocPlotOptions without the names). */
typedef struct datamunge_stats_RocPlotOptions {
  bool auc_ci;                    /**< DeLong intervals for each AUC in the legend. */
  double conf_level;              /**< Level of the intervals and the band. */
  bool band;                      /**< Pointwise Wilson band for the first curve's TPR. */
  bool mark_youden;               /**< Mark the Youden-optimal point. */
  bool has_operating_threshold;   /**< Mark the point at operating_threshold instead. */
  double operating_threshold;     /**< Threshold to mark. */
} datamunge_stats_RocPlotOptions;

/** @brief ROC curves of several score vectors with AUCs (C++ plot_roc()).
 *  @param scores @p models score vectors.  @param lengths Their lengths.
 *  @param names Legend names (NULL / 0 numbers the models). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_roc(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                                         const double* const* scores, const size_t* lengths,
                                                         size_t models, const datamunge_text* names, size_t n_names,
                                                         const datamunge_stats_RocPlotOptions* options);

/** @brief One-vs-rest ROC curves with micro and macro averages (C++ plot_multiclass_roc()).
 *  @param classes Class names (at least one per curve).
 *  @return DATAMUNGE_INVALID_ARGUMENT when there are fewer class names than curves, or a plot
 *          verb error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_multiclass_roc(
    datamunge_plot_PlotBuilder* p, const datamunge_text* classes, size_t n_classes,
    const datamunge_stats_RocCurveView* per_class, size_t n_curves, const datamunge_stats_RocCurveView* micro,
    const double* macro_fpr, size_t n_macro_fpr, const double* macro_tpr, size_t n_macro_tpr, double macro_auc);

/** @brief Precision-recall step curves with average precision (C++ plot_precision_recall()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_precision_recall(datamunge_plot_PlotBuilder* p, const int* truth,
                                                                      size_t n, const double* const* scores,
                                                                      const size_t* lengths, size_t models,
                                                                      const datamunge_text* names, size_t n_names);

/** @brief Reliability diagram with Wilson bars and prediction histograms (C++ plot_calibration()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_calibration(datamunge_plot_PlotBuilder* p, const int* truth,
                                                                 size_t n, const double* const* probabilities,
                                                                 const size_t* lengths, size_t models,
                                                                 const datamunge_text* names, size_t n_names,
                                                                 size_t bins);

/** @brief Sensitivity, specificity, precision and F1 against the threshold (C++ plot_thresholds()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_thresholds(datamunge_plot_PlotBuilder* p, const int* truth,
                                                                size_t n, const double* scores, size_t n_scores);

/** @brief Cumulative gains (onto @p gains) and lift (onto @p lift) panels (C++ plot_gains_lift();
 *         the layout stays C++). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_gains_lift(datamunge_plot_PlotBuilder* gains,
                                                                datamunge_plot_PlotBuilder* lift, const int* truth,
                                                                size_t n, const double* const* scores,
                                                                const size_t* lengths, size_t models,
                                                                const datamunge_text* names, size_t n_names);

/** @brief Detection error trade-off curves on probit axes (C++ plot_det()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_det(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                                         const double* const* scores, const size_t* lengths,
                                                         size_t models, const datamunge_text* names, size_t n_names);

/** @brief Class-conditional ECDFs of the score with the KS gap (C++ plot_ks()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_ks(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                                        const double* scores, size_t n_scores);

/** @brief Score histograms by true class (C++ plot_score_histograms()).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("plot_score_histograms: sizes differ", "... class index
 *          out of range"), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_score_histograms(datamunge_plot_PlotBuilder* p,
                                                                      const size_t* truth, size_t n,
                                                                      const double* scores, size_t n_scores,
                                                                      const datamunge_text* classes, size_t n_classes,
                                                                      size_t bins);

/** @brief Net-benefit curves with treat-all and treat-none references (C++ plot_decision_curve()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_decision_curve(datamunge_plot_PlotBuilder* p, const int* truth,
                                                                    size_t n, const double* const* probabilities,
                                                                    const size_t* lengths, size_t models,
                                                                    const datamunge_text* names, size_t n_names);

/** @brief Cost lines of the ROC points and their lower envelope (C++ plot_cost_curve()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_cost_curve(datamunge_plot_PlotBuilder* p, const int* truth,
                                                                size_t n, const double* const* scores,
                                                                const size_t* lengths, size_t models,
                                                                const datamunge_text* names, size_t n_names);

/** @brief Grouped precision / recall / F1 bars per class (C++ plot_class_metrics()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_class_metrics(datamunge_plot_PlotBuilder* p,
                                                                   const datamunge_text* truth, size_t n_truth,
                                                                   const datamunge_text* predicted,
                                                                   size_t n_predicted);

/** @brief Class probabilities at a point: sets *probs to @p k values that stay valid until the
 *         next call (C++ ProbabilityField). */
typedef datamunge_status (*datamunge_stats_ProbabilityFieldFn)(void* user, double x, double y, const double** probs,
                                                              size_t* k);

/** @brief Options of datamunge_stats_plot_probability_surface() (C++ ProbabilitySurfaceOptions). */
typedef struct datamunge_stats_ProbabilitySurfaceOptions {
  size_t class_index;   /**< Class whose probability is shaded. */
  size_t resolution;    /**< Grid points per axis (at least 4 are used). */
  const double* levels; /**< Band edges. */
  size_t n_levels;      /**< Number of band edges. */
  bool boundaries;      /**< Draw the 0.5 contour (two classes) or the argmax boundaries. */
} datamunge_stats_ProbabilitySurfaceOptions;

/** @brief Filled probability bands of one class over the box, with class boundaries
 *         (C++ plot_probability_surface()).
 *  @param box {x_min, x_max, y_min, y_max}.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("plot_probability_surface: box must be increasing",
 *          "plot_probability_surface: class_index out of range"), the callback's status, a plot
 *          error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_probability_surface(
    datamunge_plot_PlotBuilder* p, datamunge_stats_ProbabilityFieldFn probability, void* user, const double box[4],
    const datamunge_stats_ProbabilitySurfaceOptions* options);

/** @brief Class of a feature vector (C++ FeatureClassifier). */
typedef datamunge_status (*datamunge_stats_FeatureClassifierFn)(void* user, const double* features, size_t n,
                                                               size_t* out);

/** @brief Decision regions on the plane of features i and j, the others held at @p base
 *         (C++ plot_decision_regions_slice()).
 *  @param feature_names Names (NULL / 0 for x1, x2, ...). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_decision_regions_slice(
    datamunge_plot_PlotBuilder* p, datamunge_stats_FeatureClassifierFn classify, void* user, const double* base,
    size_t n_base, size_t i, size_t j, const double box[4], const datamunge_text* class_names, size_t n_classes,
    size_t resolution, const datamunge_text* feature_names, size_t n_feature_names);

/** @brief Decision regions in the plane of the first two principal components of @p data
 *         (C++ plot_decision_regions_pca()).
 *  @param data @p n row pointers.  @param lengths Row lengths (all equal, at least two). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_decision_regions_pca(
    datamunge_plot_PlotBuilder* p, const double* const* data, const size_t* lengths, size_t n, const size_t* truth,
    size_t n_truth, datamunge_stats_FeatureClassifierFn classify, void* user, const datamunge_text* class_names,
    size_t n_classes, size_t resolution);

/** @brief Class at a point of the plane (C++ PlaneClassifier). */
typedef datamunge_status (*datamunge_stats_PlaneClassifierFn)(void* user, double x, double y, size_t* out);

/** @brief Options of datamunge_stats_plot_decision_regions() (C++ DecisionRegionOptions). */
typedef struct datamunge_stats_DecisionRegionOptions {
  bool has_box;           /**< Use @ref box; otherwise the padded data range. */
  double box[4];          /**< {x_min, x_max, y_min, y_max}. */
  size_t resolution;      /**< Cells per axis (at least 2 are used). */
  datamunge_text title;   /**< Plot title. */
  datamunge_text x_label; /**< X-axis label. */
  datamunge_text y_label; /**< Y-axis label. */
  bool legend;            /**< Draw the class legend. */
} datamunge_stats_DecisionRegionOptions;

/** @brief The default box of a decision-region plot: the data range padded by 6% in x and 8%
 *         in y (at least 1e-6).
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT when x or y is empty. */
DATAMUNGE_C_API datamunge_status datamunge_stats_decision_region_box(const double* x, size_t nx, const double* y,
                                                                    size_t ny, double box[4]);

/** @brief Shaded decision regions of a plane classifier with the points, misclassified ones
 *         ringed (C++ plot_decision_regions()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_decision_regions(
    datamunge_plot_PlotBuilder* p, datamunge_stats_PlaneClassifierFn classify, void* user, const double* x, size_t nx,
    const double* y, size_t ny, const size_t* truth, size_t n_truth, const datamunge_text* class_names,
    size_t n_classes, const datamunge_stats_DecisionRegionOptions* options);

/** @brief Draws the points coloured by true class, misclassified ones as larger dots with a dark
 *         ring (C++ add_misclassifications()).
 *  @param wrong Receives the number of misclassified points.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("add_misclassifications: sizes differ"), a
 *          plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_add_misclassifications(datamunge_plot_PlotBuilder* p, const double* x,
                                                                       size_t nx, const double* y, size_t ny,
                                                                       const size_t* truth, size_t n_truth,
                                                                       const size_t* predicted, size_t n_predicted,
                                                                       size_t* wrong);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CLASSIFIER_PLOTS_H */
