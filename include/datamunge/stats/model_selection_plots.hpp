#pragma once

/// @file model_selection_plots.hpp
/// @brief Model selection and resampling figures: learning and validation curves, fold scores,
///        hyperparameter grids and search histories, nested cross-validation, corrected model
///        comparisons, bootstrap and permutation distributions, jackknife-after-bootstrap,
///        stability-selection paths and bias–variance decompositions.
///
/// Models enter as callbacks that fit on given training rows and score given evaluation rows, so
/// every function works with any model. Scores are "higher is better" unless an option says otherwise.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/bootstrap.hpp>
#include <datamunge/stats/hypothesis_test_result.hpp>
#include <datamunge/stats/permutation_test.hpp>
#include <datamunge/stats/stability_selection.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Splits rows 0..n−1 into k shuffled folds of near-equal size.
/// @param n Number of rows.
/// @param k Number of folds (2 ≤ k ≤ n).
/// @param seed Shuffle seed.
/// @return k sorted index lists that partition the rows.
/// @throws std::invalid_argument If k is out of range.
/// @par Example
/// @code
/// const auto f = dm::stats::kfold_indices(10, 3, 1);
/// std::println("{} {}", f.size(), f[0].size() + f[1].size() + f[2].size()); // 3 10
/// @endcode
std::vector<std::vector<std::size_t>> kfold_indices(std::size_t n, std::size_t k, std::uint64_t seed = 1);

/// @brief Fits on @p train rows and returns {training score, evaluation score} on @p test rows.
using FitScore = std::function<std::array<double, 2>(const std::vector<std::size_t>& train,
                                                    const std::vector<std::size_t>& test)>;

/// @brief Scores of a model as the training set grows.
/// @par Example
/// See learning_curve().
struct LearningCurve {
  std::vector<double> sizes;            ///< Training-set sizes.
  std::vector<std::vector<double>> train; ///< train[s][f]: training score at size s in fold f.
  std::vector<std::vector<double>> valid; ///< valid[s][f]: validation score at size s in fold f.
  std::vector<double> train_mean;       ///< Mean over folds.
  std::vector<double> train_sd;         ///< Standard deviation over folds.
  std::vector<double> valid_mean;       ///< Mean over folds.
  std::vector<double> valid_sd;         ///< Standard deviation over folds.
};

/// @brief Computes a learning curve: for each fold, the first ⌈fraction·|train|⌉ of its shuffled
///        training rows are fitted and scored on themselves and on the held-out fold.
/// @param n Number of rows.
/// @param fit_score Model callback.
/// @param fractions Training fractions in (0, 1]; empty uses 0.1, 0.2, …, 1.
/// @param folds Number of folds.
/// @param seed Fold and subset seed.
/// @return The curve.
/// @throws std::invalid_argument If a fraction is outside (0, 1] or folds is out of range.
/// @par Example
/// @code
/// const auto lc = dm::stats::learning_curve(20, [](const auto& tr, const auto&) {
///   return std::array<double, 2>{1.0, 1.0 - 1.0 / static_cast<double>(tr.size())}; }, {0.5, 1.0}, 4);
/// std::println("{} {:.3f}", lc.sizes[1], lc.valid_mean[1]); // 15 0.933
/// @endcode
/// @par References
/// - T. Hastie, R. Tibshirani and J. Friedman (2009). The Elements of Statistical Learning, 2nd ed.,
///   section 7.10. Springer. doi:10.1007/978-0-387-84858-7
LearningCurve learning_curve(std::size_t n, const FitScore& fit_score, std::vector<double> fractions = {},
                             std::size_t folds = 5, std::uint64_t seed = 1);

/// @brief Draws training and validation means against training-set size with ±1 SD ribbons.
/// @param curve Output of learning_curve().
/// @param score_name Y-axis label.
/// @return The plot.
/// @par Example
/// @code
/// const auto lc = dm::stats::learning_curve(20, [](const auto&, const auto&) {
///   return std::array<double, 2>{1.0, 0.8}; }, {0.5, 1.0}, 4);
/// std::println("{}", dm::stats::plot_learning_curve(lc).legend_entries().size()); // 2
/// @endcode
graphics::RPlot plot_learning_curve(const LearningCurve& curve, const std::string& score_name = "Score");

/// @brief Fits with hyperparameter value @p param on @p train and returns {training, validation} scores.
using ParamFitScore = std::function<std::array<double, 2>(double param, const std::vector<std::size_t>& train,
                                                         const std::vector<std::size_t>& test)>;

/// @brief Options for validation_curve().
/// @par Example
/// @code
/// dm::stats::ValidationCurveOptions o{.lower_is_better = true};
/// std::println("{}", o.folds); // 5
/// @endcode
struct ValidationCurveOptions {
  std::size_t   folds{5};              ///< Cross-validation folds.
  std::uint64_t seed{1};               ///< Fold seed.
  bool          lower_is_better{false}; ///< Scores are losses.
  bool          larger_is_simpler{true}; ///< Direction of model simplicity in the parameter (e.g. a penalty).
};

/// @brief Cross-validated scores across one hyperparameter.
/// @par Example
/// See validation_curve().
struct ValidationCurve {
  std::vector<double> params;      ///< Hyperparameter values as supplied.
  std::vector<double> train_mean;  ///< Mean training score.
  std::vector<double> train_sd;    ///< Training score SD over folds.
  std::vector<double> valid_mean;  ///< Mean validation score.
  std::vector<double> valid_se;    ///< Standard error of the validation mean (SD/√folds).
  std::size_t best{0};             ///< Index of the best mean validation score.
  std::size_t one_se{0};           ///< Simplest value within one standard error of the best.
};

/// @brief Computes a validation curve and the one-standard-error choice.
/// @param n Number of rows.
/// @param params Hyperparameter values.
/// @param fit_score Model callback.
/// @param options Folds, seed and directions.
/// @return The curve.
/// @throws std::invalid_argument If params is empty.
/// @par Example
/// @code
/// const auto vc = dm::stats::validation_curve(20, {1, 2, 3}, [](double p, const auto&, const auto& te) {
///   return std::array<double, 2>{1.0, (p == 2 ? 0.9 : 0.895) + 0.05 * static_cast<double>(te[0] % 2)}; });
/// std::println("{} {}", vc.params[vc.best], vc.params[vc.one_se]); // 2 3
/// @endcode
/// @par References
/// - L. Breiman, J. Friedman, R. Olshen and C. Stone (1984). Classification and Regression Trees,
///   section 3.4.3 (the one-standard-error rule). Wadsworth.
ValidationCurve validation_curve(std::size_t n, const std::vector<double>& params, const ParamFitScore& fit_score,
                                 const ValidationCurveOptions& options = {});

/// @brief Draws training and validation scores against the hyperparameter with validation
///        standard-error bars, and marks the best and one-standard-error values.
/// @param curve Output of validation_curve().
/// @param param_name X-axis label.
/// @param log_x Plot log10 of the parameter.
/// @return The plot.
/// @par Example
/// @code
/// const dm::stats::ValidationCurve vc{{1, 2}, {1, 1}, {0, 0}, {0.8, 0.9}, {0.01, 0.01}, 1, 1};
/// std::println("{}", dm::stats::plot_validation_curve(vc, "k").x_label_text()); // k
/// @endcode
graphics::RPlot plot_validation_curve(const ValidationCurve& curve, const std::string& param_name, bool log_x = false);

/// @brief Draws per-fold scores of several models as boxes with the fold points on top, joining
///        each fold's scores across models (the folds are paired).
/// @param scores scores[m][f]: model m on fold f.
/// @param names Model names.
/// @param score_name Y-axis label.
/// @return The plot.
/// @throws std::invalid_argument If models have different fold counts or names do not match.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_fold_scores({{0.8, 0.9}, {0.7, 0.85}}, {"a", "b"});
/// std::println("{}", p.title_text()); // Cross-validation scores by fold
/// @endcode
graphics::RPlot plot_fold_scores(const std::vector<std::vector<double>>& scores, const std::vector<std::string>& names,
                                 const std::string& score_name = "Score");

/// @brief Draws validation scores over a two-hyperparameter grid as an annotated heatmap with the
///        best cell outlined in red (the first in row-major order) and any cells tied with it in
///        orange; the subtitle counts ties.
/// @param x_values First hyperparameter (columns).
/// @param y_values Second hyperparameter (rows, first at the top).
/// @param scores scores[i][j] at (y_values[i], x_values[j]).
/// @param x_name First hyperparameter name.
/// @param y_name Second hyperparameter name.
/// @param lower_is_better Scores are losses.
/// @return The plot.
/// @throws std::invalid_argument If the score matrix does not match the grids.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_hyperparameter_grid({1, 2}, {0.1, 1}, {{0.7, 0.8}, {0.75, 0.9}}, "depth", "rate");
/// std::println("{}", p.subtitle_text()); // best 0.9 at depth = 2, rate = 1
/// @endcode
graphics::RPlot plot_hyperparameter_grid(const std::vector<double>& x_values, const std::vector<double>& y_values,
                                         const std::vector<std::vector<double>>& scores, const std::string& x_name,
                                         const std::string& y_name, bool lower_is_better = false);

/// @brief Draws each trial's score and the best-so-far step curve against the trial number.
/// @param scores Score of each trial in order.
/// @param lower_is_better Scores are losses.
/// @return The plot.
/// @throws std::invalid_argument If scores is empty.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_search_history({0.5, 0.7, 0.6, 0.8});
/// std::println("{}", p.series()[1].y.back()); // 0.8
/// @endcode
/// @par References
/// - J. Bergstra and Y. Bengio (2012). "Random Search for Hyper-Parameter Optimization". JMLR 13, 281-305.
graphics::RPlot plot_search_history(const std::vector<double>& scores, bool lower_is_better = false);

/// @brief Draws search trials in parallel coordinates: one polyline per trial across the
///        hyperparameter axes (each rescaled to [0, 1] and labelled with its range) and a final
///        score axis, coloured by score with a colour bar.
/// @param params params[t][k]: hyperparameter k of trial t.
/// @param names Hyperparameter names.
/// @param scores Score of each trial.
/// @return The plot.
/// @throws std::invalid_argument If shapes differ.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_trials_parallel({{1, 0.1}, {3, 0.5}}, {"depth", "rate"}, {0.7, 0.9});
/// std::println("{}", p.series().size() >= 2); // true
/// @endcode
/// @par References
/// - A. Inselberg (1985). "The Plane with Parallel Coordinates". The Visual Computer 1(2), 69-91.
///   doi:10.1007/BF01898350
graphics::RPlot plot_trials_parallel(const std::vector<std::vector<double>>& params, const std::vector<std::string>& names,
                                     const std::vector<double>& scores);

/// @brief Outer-fold results of nested cross-validation.
/// @par Example
/// See nested_cross_validation().
struct NestedCv {
  std::vector<double> outer_score;    ///< Score on each outer test fold.
  std::vector<double> selected;       ///< Hyperparameter chosen by the inner loop for each outer fold.
  std::vector<std::vector<double>> inner_mean; ///< inner_mean[o][p]: inner CV mean of parameter p.
  std::vector<double> params;         ///< Candidate values.
};

/// @brief Runs nested cross-validation: in each outer fold an inner cross-validation on the
///        outer training rows selects the parameter, which is refitted on them and scored on the
///        outer test fold.
/// @param n Number of rows.
/// @param params Candidate values.
/// @param fit_score Model callback ({training, evaluation} scores).
/// @param outer Outer folds.
/// @param inner Inner folds.
/// @param lower_is_better Scores are losses.
/// @param seed Fold seed.
/// @return The outer results.
/// @par Example
/// @code
/// const auto r = dm::stats::nested_cross_validation(12, {1, 2}, [](double p, const auto&, const auto&) {
///   return std::array<double, 2>{1.0, p}; }, 3, 2);
/// std::println("{} {}", r.selected[0], r.outer_score[0]); // 2 2
/// @endcode
/// @par References
/// - S. Varma and R. Simon (2006). "Bias in Error Estimation When Using Cross-Validation for Model
///   Selection". BMC Bioinformatics 7, 91. doi:10.1186/1471-2105-7-91
NestedCv nested_cross_validation(std::size_t n, const std::vector<double>& params, const ParamFitScore& fit_score,
                                 std::size_t outer = 5, std::size_t inner = 5, bool lower_is_better = false,
                                 std::uint64_t seed = 1);

/// @brief Draws nested cross-validation: left, each outer fold's score with the mean and its
///        standard error; right, the inner CV curves of every outer fold with the selected value marked.
/// @param result Output of nested_cross_validation().
/// @param param_name Hyperparameter name.
/// @param log_x Plot log10 of the parameter on the right.
/// @return A two-panel layout.
/// @par Example
/// @code
/// const auto r = dm::stats::nested_cross_validation(12, {1, 2}, [](double p, const auto&, const auto&) {
///   return std::array<double, 2>{1.0, p}; }, 3, 2);
/// std::println("{}", dm::stats::plot_nested_cv(r, "p").panel_count()); // 2
/// @endcode
graphics::RLayout plot_nested_cv(const NestedCv& result, const std::string& param_name, bool log_x = false);

/// @brief Corrected resampled-t comparison of two models' paired fold scores.
/// @par Example
/// See corrected_comparison().
struct ModelComparison {
  double mean_difference{0};  ///< Mean of (a − b) over folds.
  double standard_error{0};   ///< √((1/J + n_test/n_train)·s²).
  double lower{0};            ///< Lower confidence limit.
  double upper{0};            ///< Upper confidence limit.
  double p_value{0};          ///< Two-sided t-test p-value on J − 1 degrees of freedom.
};

/// @brief Compares paired fold scores with the Nadeau–Bengio corrected variance, which inflates
///        the naive variance for the overlap between training sets.
/// @param a Scores of model A per fold.
/// @param b Scores of model B per fold.
/// @param test_train_ratio n_test / n_train of each split (1/(k−1) for k-fold).
/// @param level Confidence level.
/// @return The comparison.
/// @throws std::invalid_argument If lengths differ or fewer than two folds.
/// @par Example
/// @code
/// const auto c = dm::stats::corrected_comparison({0.9, 0.8, 0.85}, {0.8, 0.8, 0.75}, 0.5);
/// std::println("{:.4f} {:.4f}", c.mean_difference, c.standard_error); // 0.0667 0.0527
/// @endcode
/// @par References
/// - C. Nadeau and Y. Bengio (2003). "Inference for the Generalization Error". Machine Learning 52(3),
///   239-281. doi:10.1023/A:1024068626366
ModelComparison corrected_comparison(const std::vector<double>& a, const std::vector<double>& b, double test_train_ratio,
                                     double level = 0.95);

/// @brief Draws corrected confidence intervals for each model's score difference from a reference model.
/// @param scores scores[m][f] per model and fold.
/// @param names Model names.
/// @param reference Index of the reference model.
/// @param test_train_ratio n_test / n_train of each split.
/// @return The plot, with p-values in the row labels.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_model_comparison({{0.9, 0.8, 0.85}, {0.8, 0.8, 0.75}}, {"a", "b"}, 0, 0.5);
/// std::println("{}", p.x_label_text()); // Score difference from a
/// @endcode
graphics::RPlot plot_model_comparison(const std::vector<std::vector<double>>& scores, const std::vector<std::string>& names,
                                      std::size_t reference, double test_train_ratio);

/// @brief Draws bootstrap replicates as a histogram with the estimate and the percentile, basic,
///        normal and BCa intervals (and optionally the studentized interval) as labelled bars above it.
/// @param result Bootstrap result.
/// @param studentized Optional studentized result (nullptr to omit).
/// @param statistic_name X-axis label.
/// @return The plot.
/// @par Example
/// @code
/// const auto r = dm::stats::bootstrap_summary(2.5, {1, 2, 3, 4}, {}, 0.5);
/// std::println("{}", dm::stats::plot_bootstrap(r).title_text()); // Bootstrap distribution (B = 4)
/// @endcode
/// @par References
/// - B. Efron and R. J. Tibshirani (1993). An Introduction to the Bootstrap. Chapman & Hall.
///   doi:10.1007/978-1-4899-4541-9
graphics::RPlot plot_bootstrap(const BootstrapResult& result, const StudentizedBootstrapResult* studentized = nullptr,
                               const std::string& statistic_name = "Statistic");

/// @brief Draws the permutation distribution with the region at least as extreme as the observed
///        statistic shaded and the observed value marked.
/// @param result Permutation test result.
/// @param alternative Tail(s) that count as extreme.
/// @param statistic_name X-axis label.
/// @return The plot; the subtitle gives the p-value.
/// @throws std::invalid_argument If the null distribution is empty.
/// @par Example
/// @code
/// const auto r = dm::stats::permutation_test_two_sample({1, 2, 3}, {4, 5, 6}, {}, {999, dm::stats::Alternative::TwoSided, 1});
/// std::println("{}", dm::stats::plot_permutation_null(r, dm::stats::Alternative::TwoSided).title_text()); // Permutation null distribution
/// @endcode
/// @par References
/// - P. Good (2005). Permutation, Parametric and Bootstrap Tests of Hypotheses, 3rd ed. Springer.
///   doi:10.1007/b138696
graphics::RPlot plot_permutation_null(const PermutationTestResult& result, Alternative alternative,
                                      const std::string& statistic_name = "Statistic");

/// @brief Jackknife-after-bootstrap: quantiles of the centred bootstrap replicates computed from the
///        replicates that omit each observation, against that observation's jackknife influence.
/// @par Example
/// See jackknife_after_bootstrap().
struct JackAfterBoot {
  std::vector<double> probabilities;             ///< Quantile levels.
  std::vector<double> influence;                 ///< Standardized jackknife influence of each observation.
  std::vector<std::vector<double>> quantiles;    ///< quantiles[q][i]: level q without observation i.
  std::vector<double> overall;                   ///< Quantiles of all centred replicates.
};

/// @brief Runs a bootstrap recording which observations each replicate uses, then for each
///        observation computes quantiles of (replicate − estimate) over the replicates that do not
///        contain it, and its standardized jackknife influence (n − 1)(θ̄₍.₎ − θ₍ᵢ₎) / SE.
/// @param data Sample.
/// @param statistic Statistic of a sample.
/// @param resamples Bootstrap replicates (at least 100 so each observation is omitted often enough).
/// @param seed Seed.
/// @param probabilities Quantile levels.
/// @return The quantile curves.
/// @throws std::invalid_argument If data has fewer than three values.
/// @par Example
/// @code
/// const auto j = dm::stats::jackknife_after_bootstrap({1, 2, 3, 4, 10}, [](const std::vector<double>& v) {
///   return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); }, 500);
/// std::println("{}", std::ranges::max_element(j.influence) - j.influence.begin()); // 4
/// @endcode
/// @par References
/// - B. Efron (1992). "Jackknife-after-Bootstrap Standard Errors and Influence Functions". JRSS B 54(1),
///   83-127. doi:10.1111/j.2517-6161.1992.tb01866.x
JackAfterBoot jackknife_after_bootstrap(const std::vector<double>& data,
                                        const std::function<double(const std::vector<double>&)>& statistic,
                                        std::size_t resamples = 1000, std::uint64_t seed = 1,
                                        std::vector<double> probabilities = {0.05, 0.1, 0.16, 0.5, 0.84, 0.9, 0.95});

/// @brief Draws jackknife-after-bootstrap quantile curves against influence, with the overall
///        quantiles as horizontal reference lines and the numbers of observations with |influence| > 1 at the bottom.
/// @param result Output of jackknife_after_bootstrap().
/// @return The plot.
/// @par Example
/// @code
/// const auto j = dm::stats::jackknife_after_bootstrap({1, 2, 3, 4, 10}, [](const std::vector<double>& v) {
///   return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); }, 300);
/// std::println("{}", dm::stats::plot_jackknife_after_bootstrap(j).x_label_text()); // Standardized jackknife influence
/// @endcode
graphics::RPlot plot_jackknife_after_bootstrap(const JackAfterBoot& result);

/// @brief Draws each feature's selection frequency against the regularization level, stable
///        features in colour and the rest grey, with the selection threshold.
/// @param result Stability-selection result.
/// @param names Feature names (empty numbers them).
/// @param threshold Selection threshold.
/// @param log_x Plot log10 of the level.
/// @return The plot.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(4, 2);
/// for (std::size_t i = 0; i < 4; ++i) x(i, 0) = i, x(i, 1) = 1.0 * (i % 2);
/// const auto r = dm::stats::stability_selection(x, {0, 1, 0, 1}, {0.1, 1},
///     [](const auto&, const auto&, double) { return std::vector<std::size_t>{1}; }, {.subsamples = 5});
/// std::println("{}", dm::stats::plot_stability_path(r, {"a", "b"}).legend_entries()[0].label); // b
/// @endcode
/// @par References
/// - N. Meinshausen and P. Bühlmann (2010). "Stability Selection". JRSS B 72(4), 417-473.
///   doi:10.1111/j.1467-9868.2010.00740.x
graphics::RPlot plot_stability_path(const StabilitySelectionResult& result, const std::vector<std::string>& names = {},
                                    double threshold = 0.8, bool log_x = false);

/// @brief Squared bias, variance and expected error at each model complexity.
/// @par Example
/// See bias_variance().
struct BiasVariance {
  std::vector<double> bias2;     ///< Mean over test points of (mean prediction − truth)².
  std::vector<double> variance;  ///< Mean over test points of the prediction variance across replicates.
  std::vector<double> error;     ///< bias2 + variance + noise variance.
  double noise{0};               ///< Irreducible noise variance.
};

/// @brief Decomposes the expected squared error of repeated fits at test points with known truth.
/// @param truth True regression function at the test points.
/// @param predictions predictions[c][r][i]: complexity c, replicate training set r, test point i.
/// @param noise_variance Variance of the observation noise.
/// @return The decomposition per complexity.
/// @throws std::invalid_argument If shapes differ or a complexity has fewer than two replicates.
/// @par Example
/// @code
/// const auto bv = dm::stats::bias_variance({0, 0}, {{{1, 1}, {1, 1}}, {{-1, 1}, {1, -1}}}, 0.5);
/// std::println("{} {} {} {}", bv.bias2[0], bv.variance[0], bv.bias2[1], bv.variance[1]); // 1 0 0 1
/// @endcode
/// @par References
/// - S. Geman, E. Bienenstock and R. Doursat (1992). "Neural Networks and the Bias/Variance Dilemma".
///   Neural Computation 4(1), 1-58. doi:10.1162/neco.1992.4.1.1
BiasVariance bias_variance(const std::vector<double>& truth,
                           const std::vector<std::vector<std::vector<double>>>& predictions, double noise_variance);

/// @brief Draws squared bias, variance, noise and expected error against complexity, marking the
///        complexity with the smallest expected error.
/// @param complexity Complexity values (x axis).
/// @param result Output of bias_variance().
/// @param complexity_name X-axis label.
/// @return The plot.
/// @par Example
/// @code
/// const auto bv = dm::stats::bias_variance({0, 0}, {{{1, 1}, {1, 1}}, {{-1, 1}, {1, -1}}}, 0.5);
/// std::println("{}", dm::stats::plot_bias_variance({1, 2}, bv, "degree").series().size()); // 4
/// @endcode
graphics::RPlot plot_bias_variance(const std::vector<double>& complexity, const BiasVariance& result,
                                   const std::string& complexity_name = "Complexity");

} // namespace datamunge::stats
