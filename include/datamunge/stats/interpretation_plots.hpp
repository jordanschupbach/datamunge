#pragma once

/// @file interpretation_plots.hpp
/// @brief Model-agnostic interpretation for tabular models: feature and permutation importance,
///        partial dependence, ICE, accumulated local effects, Shapley values and their plots,
///        local and global surrogates, Friedman's H-statistic, ceteris-paribus profiles and
///        prediction breakdowns by group.
///
/// A model enters as a batch prediction function over rows of numeric features, returning one
/// number per row (a regression prediction, or the probability or score of one class), so every
/// function works with any model.

#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Batch prediction: one output per row of features.
using RowPredictor = std::function<std::vector<double>(const std::vector<std::vector<double>>& rows)>;

/// @brief Draws importances as sorted horizontal bars, largest at the top, with optional interval whiskers.
/// @param importance One value per feature.
/// @param names Feature names.
/// @param lower Optional lower interval bounds (empty to omit).
/// @param upper Optional upper interval bounds.
/// @param top Show at most this many features (0 shows all).
/// @return The plot.
/// @throws std::invalid_argument If lengths differ.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_feature_importance({0.2, 0.7, 0.1}, {"a", "b", "c"});
/// std::println("{} {}", p.series().size(), p.series()[0].x[1]); // 3 0.7
/// @endcode
graphics::RPlot plot_feature_importance(const std::vector<double>& importance, const std::vector<std::string>& names,
                                        const std::vector<double>& lower = {}, const std::vector<double>& upper = {},
                                        std::size_t top = 0);

/// @brief The uniform name for plot_feature_importance(): the same figure and arguments.
/// @param importance One importance per predictor.
/// @param names Predictor names.
/// @param lower Optional lower interval bounds.
/// @param upper Optional upper interval bounds.
/// @param top Draw only the @p top largest; 0 draws all.
/// @return The importance bar chart.
/// @par Example
/// See plot_feature_importance().
/// @see plot_feature_importance()
inline graphics::RPlot plot_importance(const std::vector<double>& importance, const std::vector<std::string>& names,
                                      const std::vector<double>& lower = {}, const std::vector<double>& upper = {},
                                      std::size_t top = 0) {
  return plot_feature_importance(importance, names, lower, upper, top);
}

/// @brief Score drops from permuting each feature.
/// @par Example
/// See permutation_importance().
struct PermutationImportance {
  double baseline{0};                       ///< Score with no feature permuted.
  std::vector<std::vector<double>> drops;   ///< drops[f][r]: score loss in repeat r of feature f.
  std::vector<double> mean;                 ///< Mean loss per feature.
  std::vector<double> sd;                   ///< SD of the loss over repeats.
};

/// @brief Permutation importance: the loss in score when one feature's column is shuffled,
///        breaking its link to the response while keeping its distribution.
/// @param data Rows of features.
/// @param truth Response per row.
/// @param predict Model.
/// @param score Score of predictions against truth (higher is better unless @p lower_is_better).
/// @param repeats Shuffles per feature.
/// @param lower_is_better Score is a loss; drops are then increases in the loss.
/// @param seed Shuffle seed.
/// @return The importances.
/// @throws std::invalid_argument If data are empty or ragged or sizes differ.
/// @par Example
/// @code
/// const std::vector<std::vector<double>> x{{0, 5}, {1, 3}, {2, 9}, {3, 1}};
/// const auto imp = dm::stats::permutation_importance(x, {0, 1, 2, 3},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0]); return o; },
///     [](const auto& y, const auto& p) { double e = 0; for (std::size_t i = 0; i < y.size(); ++i) e += std::abs(y[i] - p[i]); return -e; },
///     5);
/// std::println("{} {}", imp.mean[0] > 0, imp.mean[1]); // true 0
/// @endcode
/// @par References
/// - L. Breiman (2001). "Random Forests". Machine Learning 45(1), 5-32. doi:10.1023/A:1010933404324
/// - A. Fisher, C. Rudin and F. Dominici (2019). "All Models are Wrong, but Many are Useful". JMLR 20(177), 1-81.
PermutationImportance permutation_importance(
    const std::vector<std::vector<double>>& data, const std::vector<double>& truth, const RowPredictor& predict,
    const std::function<double(const std::vector<double>& truth, const std::vector<double>& predicted)>& score,
    std::size_t repeats = 10, bool lower_is_better = false, std::uint64_t seed = 1);

/// @brief Draws permutation importances as bars of the mean drop with ±1 SD whiskers and every
///        repeat as a point.
/// @param importance Output of permutation_importance().
/// @param names Feature names.
/// @return The plot.
/// @par Example
/// @code
/// const dm::stats::PermutationImportance imp{1, {{0.5, 0.7}, {0, 0}}, {0.6, 0}, {0.14, 0}};
/// std::println("{}", dm::stats::plot_permutation_importance(imp, {"a", "b"}).title_text()); // Permutation importance
/// @endcode
graphics::RPlot plot_permutation_importance(const PermutationImportance& importance, const std::vector<std::string>& names);

/// @brief Partial dependence and individual conditional expectation of one feature.
/// @par Example
/// See partial_dependence().
struct PartialDependence {
  std::size_t feature{0};               ///< Feature index.
  std::vector<double> grid;             ///< Values the feature is set to.
  std::vector<double> average;          ///< Mean prediction at each grid value (the PD curve).
  std::vector<std::vector<double>> ice; ///< ice[i][g]: prediction of row i with the feature at grid[g].
  std::vector<double> observed;         ///< The feature's observed values (for the rug).
};

/// @brief Evenly spaced grid between quantiles of one column.
/// @param data Rows.
/// @param feature Column.
/// @param points Grid size (at least 2).
/// @param trim Quantile trimmed at each end (0 uses min to max).
/// @return The grid.
/// @throws std::invalid_argument If the column is out of range.
/// @par Example
/// @code
/// std::println("{}", dm::stats::feature_grid({{0}, {10}}, 0, 3)[1]); // 5
/// @endcode
std::vector<double> feature_grid(const std::vector<std::vector<double>>& data, std::size_t feature, std::size_t points = 40,
                                 double trim = 0.0);

/// @brief Computes partial dependence and ICE curves by setting @p feature to each grid value in
///        every row and predicting.
/// @param data Rows of features.
/// @param predict Model.
/// @param feature Feature index.
/// @param grid Values; empty uses feature_grid(data, feature).
/// @return The curves.
/// @throws std::invalid_argument If data are empty or the feature is out of range.
/// @par Example
/// @code
/// const auto pd = dm::stats::partial_dependence({{0, 1}, {0, 3}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] * v[1]); return o; }, 0, {0, 1});
/// std::println("{} {}", pd.average[1], pd.ice[1][1]); // 2 3
/// @endcode
/// @par References
/// - J. H. Friedman (2001). "Greedy Function Approximation: A Gradient Boosting Machine". Annals of
///   Statistics 29(5), 1189-1232. doi:10.1214/aos/1013203451
/// - A. Goldstein, A. Kapelner, J. Bleich and E. Pitkin (2015). "Peeking Inside the Black Box". JCGS
///   24(1), 44-65. doi:10.1080/10618600.2014.907095
PartialDependence partial_dependence(const std::vector<std::vector<double>>& data, const RowPredictor& predict,
                                     std::size_t feature, std::vector<double> grid = {});

/// @brief Options for plot_partial_dependence().
/// @par Example
/// @code
/// dm::stats::PartialDependenceOptions o{.ice = true, .centered = true};
/// std::println("{}", o.max_curves); // 100
/// @endcode
struct PartialDependenceOptions {
  bool        ice{false};       ///< Draw the ICE curves behind the PD line.
  bool        centered{false};  ///< Centre every curve at the first grid value (c-ICE).
  std::size_t max_curves{100};  ///< Draw at most this many ICE curves (evenly spaced rows).
  bool        rug{true};        ///< Draw a rug of observed values along the bottom.
};

/// @brief Draws the partial dependence line, optionally over (centred) ICE curves, with a rug.
/// @param pd Output of partial_dependence().
/// @param name Feature name.
/// @param options ICE, centring and rug.
/// @return The plot.
/// @par Example
/// @code
/// const auto pd = dm::stats::partial_dependence({{0, 1}, {0, 3}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] * v[1]); return o; }, 0, {0, 1});
/// std::println("{}", dm::stats::plot_partial_dependence(pd, "x").x_label_text()); // x
/// @endcode
graphics::RPlot plot_partial_dependence(const PartialDependence& pd, const std::string& name,
                                        const PartialDependenceOptions& options = {});

/// @brief Two-feature partial dependence on a grid.
/// @par Example
/// See partial_dependence_2d().
struct PartialDependence2D {
  std::vector<double> x;               ///< Grid of the first feature.
  std::vector<double> y;               ///< Grid of the second feature.
  std::vector<std::vector<double>> z;  ///< z[i][j]: mean prediction at (x[i], y[j]).
};

/// @brief Computes the average prediction with two features set to every pair of grid values.
/// @param data Rows of features.
/// @param predict Model.
/// @param f1 First feature.
/// @param f2 Second feature.
/// @param points Grid points per feature.
/// @return The grid of averages.
/// @throws std::invalid_argument If features are equal or out of range.
/// @par Example
/// @code
/// const auto pd = dm::stats::partial_dependence_2d({{0, 0}, {1, 1}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] + v[1]); return o; }, 0, 1, 2);
/// std::println("{}", pd.z[1][1]); // 2
/// @endcode
PartialDependence2D partial_dependence_2d(const std::vector<std::vector<double>>& data, const RowPredictor& predict,
                                          std::size_t f1, std::size_t f2, std::size_t points = 25);

/// @brief Draws two-feature partial dependence as filled contours with the data overlaid.
/// @param pd Output of partial_dependence_2d().
/// @param data Rows (for the overlay; empty to omit).
/// @param f1 First feature index (x axis).
/// @param f2 Second feature index (y axis).
/// @param x_name First feature name.
/// @param y_name Second feature name.
/// @return The plot.
/// @par Example
/// @code
/// const auto pd = dm::stats::partial_dependence_2d({{0, 0}, {1, 1}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] + v[1]); return o; }, 0, 1, 5);
/// std::println("{}", dm::stats::plot_partial_dependence_2d(pd, {}, 0, 1, "a", "b").y_label_text()); // b
/// @endcode
graphics::RPlot plot_partial_dependence_2d(const PartialDependence2D& pd, const std::vector<std::vector<double>>& data,
                                           std::size_t f1, std::size_t f2, const std::string& x_name,
                                           const std::string& y_name);

/// @brief First-order accumulated local effect of one feature.
/// @par Example
/// See accumulated_local_effects().
struct AccumulatedEffects {
  std::vector<double> edges;   ///< Interval edges (quantiles of the feature).
  std::vector<double> effect;  ///< Centred accumulated effect at each edge.
  std::vector<std::size_t> count; ///< Rows in each interval (one fewer entry than edges).
  std::vector<double> observed;   ///< Observed values (for the rug).
};

/// @brief Accumulated local effects: within each quantile interval, the mean change in prediction
///        when the feature moves from the lower to the upper edge for the rows inside the
///        interval, accumulated and centred to mean zero over the data. Unlike partial dependence
///        it never extrapolates to unlikely feature combinations.
/// @param data Rows of features.
/// @param predict Model.
/// @param feature Feature index.
/// @param intervals Number of quantile intervals.
/// @return The effect curve.
/// @throws std::invalid_argument If data are empty or the feature is out of range.
/// @par Example
/// @code
/// const auto ale = dm::stats::accumulated_local_effects({{0}, {1}, {2}, {3}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(2 * v[0]); return o; }, 0, 3);
/// std::println("{}", ale.effect.back() - ale.effect.front()); // 6
/// @endcode
/// @par References
/// - D. W. Apley and J. Zhu (2020). "Visualizing the Effects of Predictor Variables in Black Box
///   Supervised Learning Models". JRSS B 82(4), 1059-1086. doi:10.1111/rssb.12377
AccumulatedEffects accumulated_local_effects(const std::vector<std::vector<double>>& data, const RowPredictor& predict,
                                             std::size_t feature, std::size_t intervals = 20);

/// @brief Second-order accumulated local effect of two features (the interaction beyond both main effects).
/// @par Example
/// See accumulated_local_effects_2d().
struct AccumulatedEffects2D {
  std::vector<double> x_edges;         ///< Edges of the first feature.
  std::vector<double> y_edges;         ///< Edges of the second feature.
  std::vector<std::vector<double>> z;  ///< z[i][j]: centred interaction effect at (x_edges[i], y_edges[j]).
};

/// @brief Computes the second-order ALE: second differences of the prediction over the corners of
///        each cell, averaged over the rows in the cell (empty cells contribute zero), accumulated in
///        both directions, then double-centred with the cell counts as weights so that what remains
///        is the interaction beyond both first-order effects.
/// @param data Rows of features.
/// @param predict Model.
/// @param f1 First feature.
/// @param f2 Second feature.
/// @param intervals Quantile intervals per feature.
/// @return The interaction surface.
/// @throws std::invalid_argument If features are equal or out of range.
/// @par Example
/// @code
/// const std::vector<std::vector<double>> x{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {0.5, 0.5}};
/// const auto a = dm::stats::accumulated_local_effects_2d(x, [](const auto& r) {
///   std::vector<double> o; for (const auto& v : r) o.push_back(v[0] + v[1]); return o; }, 0, 1, 2);
/// std::println("{}", std::abs(a.z[2][2]) < 1e-12); // true
/// @endcode
AccumulatedEffects2D accumulated_local_effects_2d(const std::vector<std::vector<double>>& data, const RowPredictor& predict,
                                                  std::size_t f1, std::size_t f2, std::size_t intervals = 10);

/// @brief Draws a first-order ALE curve with a rug.
/// @param ale Output of accumulated_local_effects().
/// @param name Feature name.
/// @return The plot.
/// @par Example
/// @code
/// const auto ale = dm::stats::accumulated_local_effects({{0}, {1}, {2}, {3}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(2 * v[0]); return o; }, 0, 3);
/// std::println("{}", dm::stats::plot_ale(ale, "x").y_label_text()); // Accumulated local effect
/// @endcode
graphics::RPlot plot_ale(const AccumulatedEffects& ale, const std::string& name);

/// @brief Draws a second-order ALE surface as filled contours on a diverging scale centred at zero.
/// @param ale Output of accumulated_local_effects_2d().
/// @param x_name First feature name.
/// @param y_name Second feature name.
/// @return The plot.
/// @par Example
/// @code
/// const std::vector<std::vector<double>> x{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {0.5, 0.5}};
/// const auto a = dm::stats::accumulated_local_effects_2d(x, [](const auto& r) {
///   std::vector<double> o; for (const auto& v : r) o.push_back(v[0] * v[1]); return o; }, 0, 1, 2);
/// std::println("{}", dm::stats::plot_ale_2d(a, "u", "v").title_text()); // Second-order accumulated local effect
/// @endcode
graphics::RPlot plot_ale_2d(const AccumulatedEffects2D& ale, const std::string& x_name, const std::string& y_name);

/// @brief Shapley attributions of a set of predictions.
/// @par Example
/// See shapley_values().
struct ShapleyValues {
  double baseline{0};                     ///< Mean prediction over the background rows.
  std::vector<std::vector<double>> values; ///< values[i][f]: attribution of feature f for explained row i.
  std::vector<std::vector<double>> rows;   ///< The explained rows (feature values).
  bool exact{false};                       ///< Whether all coalitions were enumerated.
};

/// @brief Interventional Shapley values: the value of a coalition S for row x is the mean
///        prediction over the background rows with the features in S set to x's values. With
///        @p samples = 0 and at most 12 features every coalition is enumerated, so attributions
///        sum exactly to f(x) − baseline; otherwise @p samples random feature orderings are used
///        (antithetic pairs), which keeps the sum exact for each ordering.
/// @param explain Rows to explain.
/// @param background Background rows defining "absent" features.
/// @param predict Model.
/// @param samples Orderings per row (0 for exact enumeration when possible).
/// @param seed Seed for sampled orderings.
/// @return The attributions.
/// @throws std::invalid_argument If rows are empty or ragged.
/// @par Example
/// @code
/// const auto s = dm::stats::shapley_values({{1, 2}}, {{0, 0}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] + 3 * v[1]); return o; });
/// std::println("{} {} {}", s.baseline, s.values[0][0], s.values[0][1]); // 0 1 6
/// @endcode
/// @par References
/// - L. S. Shapley (1953). "A Value for n-Person Games". In Contributions to the Theory of Games II,
///   307-317. Princeton University Press.
/// - E. Štrumbelj and I. Kononenko (2014). "Explaining Prediction Models and Individual Predictions
///   with Feature Contributions". Knowledge and Information Systems 41(3), 647-665. doi:10.1007/s10115-013-0679-x
/// - S. M. Lundberg and S.-I. Lee (2017). "A Unified Approach to Interpreting Model Predictions".
///   NeurIPS 30, 4765-4774.
ShapleyValues shapley_values(const std::vector<std::vector<double>>& explain,
                             const std::vector<std::vector<double>>& background, const RowPredictor& predict,
                             std::size_t samples = 0, std::uint64_t seed = 1);

/// @brief Draws a Shapley summary (beeswarm): one row per feature ordered by mean |attribution|,
///        each explained observation a point at its attribution, spread vertically by local
///        density and coloured from low (blue) to high (red) feature value.
/// @param shap Output of shapley_values().
/// @param names Feature names.
/// @return The plot.
/// @par Example
/// @code
/// const auto s = dm::stats::shapley_values({{1, 2}, {0, 1}}, {{0, 0}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] + 3 * v[1]); return o; });
/// std::println("{}", dm::stats::plot_shap_summary(s, {"a", "b"}).x_label_text()); // Shapley value
/// @endcode
graphics::RPlot plot_shap_summary(const ShapleyValues& shap, const std::vector<std::string>& names);

/// @brief Draws one prediction as a waterfall: from the baseline, one horizontal bar per feature
///        (largest |attribution| at the top, the rest pooled as "other features"), ending at the prediction.
/// @param shap Output of shapley_values().
/// @param row Explained row index.
/// @param names Feature names.
/// @param max_features Features shown before pooling.
/// @return The plot.
/// @throws std::out_of_range If @p row is out of range.
/// @par Example
/// @code
/// const auto s = dm::stats::shapley_values({{1, 2}}, {{0, 0}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] + 3 * v[1]); return o; });
/// std::println("{}", dm::stats::plot_shap_waterfall(s, 0, {"a", "b"}).subtitle_text()); // baseline 0 → prediction 7
/// @endcode
graphics::RPlot plot_shap_waterfall(const ShapleyValues& shap, std::size_t row, const std::vector<std::string>& names,
                                    std::size_t max_features = 10);

/// @brief Draws one prediction as a force plot: positive attributions push right from the baseline
///        in red, negative ones push left in blue, stacked along one axis and labelled.
/// @param shap Output of shapley_values().
/// @param row Explained row index.
/// @param names Feature names.
/// @return The plot.
/// @par Example
/// @code
/// const auto s = dm::stats::shapley_values({{1, -2}}, {{0, 0}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] + 3 * v[1]); return o; });
/// std::println("{}", dm::stats::plot_shap_force(s, 0, {"a", "b"}).subtitle_text()); // baseline 0 → prediction -5
/// @endcode
graphics::RPlot plot_shap_force(const ShapleyValues& shap, std::size_t row, const std::vector<std::string>& names);

/// @brief Draws one feature's attribution against its value, coloured by another feature's value.
/// @param shap Output of shapley_values().
/// @param feature Feature index.
/// @param names Feature names.
/// @param color_feature Colouring feature; SIZE_MAX picks the feature whose values correlate most
///        strongly with the attribution's departure from its linear trend.
/// @return The plot.
/// @par Example
/// @code
/// const auto s = dm::stats::shapley_values({{1, 2}, {0, 1}, {2, 0}}, {{0, 0}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] * v[1]); return o; });
/// std::println("{}", dm::stats::plot_shap_dependence(s, 0, {"a", "b"}).subtitle_text()); // coloured by b
/// @endcode
graphics::RPlot plot_shap_dependence(const ShapleyValues& shap, std::size_t feature, const std::vector<std::string>& names,
                                     std::size_t color_feature = std::numeric_limits<std::size_t>::max());

/// @brief A weighted linear surrogate of a model around one observation.
/// @par Example
/// See local_surrogate().
struct LocalSurrogate {
  double intercept{0};             ///< Surrogate intercept (standardized features).
  std::vector<double> coefficients; ///< Effect of one standard deviation of each feature.
  double prediction{0};            ///< Model prediction at the observation.
  double local_r2{0};              ///< Weighted R² of the surrogate on the perturbed samples.
};

/// @brief Tabular LIME: perturbs the observation with Gaussian noise of each feature's standard
///        deviation, weights samples by an exponential kernel of their standardized distance,
///        and fits weighted least squares (with a small ridge) on the standardized features.
/// @param x Observation to explain.
/// @param data Rows used for the feature scales.
/// @param predict Model.
/// @param samples Perturbed samples.
/// @param kernel_width Kernel width in standardized units (0 uses 0.75·√p).
/// @param seed Seed.
/// @return The surrogate.
/// @throws std::invalid_argument If sizes differ.
/// @par Example
/// @code
/// const auto l = dm::stats::local_surrogate({1, 1}, {{0, 0}, {2, 2}, {1, 3}, {3, 1}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(2 * v[0] - v[1]); return o; }, 500);
/// std::println("{:.2f} {:.2f}", l.local_r2, l.prediction); // 1.00 1.00
/// @endcode
/// @par References
/// - M. T. Ribeiro, S. Singh and C. Guestrin (2016). "Why Should I Trust You?: Explaining the Predictions
///   of Any Classifier". Proc. KDD, 1135-1144. doi:10.1145/2939672.2939778
LocalSurrogate local_surrogate(const std::vector<double>& x, const std::vector<std::vector<double>>& data,
                               const RowPredictor& predict, std::size_t samples = 2000, double kernel_width = 0,
                               std::uint64_t seed = 1);

/// @brief Draws a local surrogate's coefficients as signed horizontal bars, largest |effect| at the top.
/// @param surrogate Output of local_surrogate().
/// @param names Feature names.
/// @param x The explained observation (shown in the labels; empty to omit).
/// @return The plot.
/// @par Example
/// @code
/// const dm::stats::LocalSurrogate l{0, {0.5, -1}, 2, 0.9};
/// std::println("{}", dm::stats::plot_local_surrogate(l, {"a", "b"}).subtitle_text()); // prediction 2, local R² 0.900
/// @endcode
graphics::RPlot plot_local_surrogate(const LocalSurrogate& surrogate, const std::vector<std::string>& names,
                                     const std::vector<double>& x = {});

/// @brief A shallow regression tree fitted to a model's predictions.
/// @par Example
/// See global_surrogate().
struct GlobalSurrogate {
  graphics::Diagram tree;  ///< The drawn tree.
  double fidelity{0};      ///< R² of the tree's predictions against the model's.
  std::size_t depth{0};    ///< Maximum depth used.
};

/// @brief Fits a regression tree of depth @p max_depth to the model's predictions on @p data and
///        draws it, reporting how much of the model's variation it reproduces.
/// @param data Rows of features.
/// @param names Feature names (used in the split labels).
/// @param predict Model.
/// @param max_depth Tree depth.
/// @return The tree diagram and fidelity.
/// @throws std::invalid_argument If names and columns differ.
/// @par Example
/// @code
/// const auto g = dm::stats::global_surrogate({{0}, {1}, {2}, {3}}, {"x"},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] > 1.5); return o; }, 1);
/// std::println("{}", g.fidelity); // 1
/// @endcode
/// @par References
/// - M. W. Craven and J. W. Shavlik (1996). "Extracting Tree-Structured Representations of Trained
///   Networks". NeurIPS 8, 24-30.
GlobalSurrogate global_surrogate(const std::vector<std::vector<double>>& data, const std::vector<std::string>& names,
                                 const RowPredictor& predict, std::size_t max_depth = 3);

/// @brief Computes Friedman's pairwise H² statistic: the share of the variance of the centred
///        two-feature partial dependence not explained by the sum of the two one-feature ones,
///        evaluated at (up to @p max_rows) data rows.
/// @param data Rows of features.
/// @param predict Model.
/// @param max_rows Rows used (evenly spaced subsample).
/// @return Symmetric p × p matrix with zero diagonal.
/// @par Example
/// @code
/// const std::vector<std::vector<double>> x{{0, 0}, {0, 1}, {1, 0}, {1, 1}};
/// const auto h = dm::stats::friedman_h(x, [](const auto& r) {
///   std::vector<double> o; for (const auto& v : r) o.push_back(v[0] + v[1]); return o; });
/// std::println("{}", h[0][1]); // 0
/// @endcode
/// @par References
/// - J. H. Friedman and B. E. Popescu (2008). "Predictive Learning via Rule Ensembles". Annals of
///   Applied Statistics 2(3), 916-954. doi:10.1214/07-AOAS148
std::vector<std::vector<double>> friedman_h(const std::vector<std::vector<double>>& data, const RowPredictor& predict,
                                            std::size_t max_rows = 60);

/// @brief Draws pairwise H² as a lower-triangular annotated heatmap.
/// @param h Output of friedman_h().
/// @param names Feature names.
/// @return The plot.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_interaction_strength({{0, 0.3}, {0.3, 0}}, {"a", "b"});
/// std::println("{}", p.title_text()); // Pairwise interaction strength (Friedman H²)
/// @endcode
graphics::RPlot plot_interaction_strength(const std::vector<std::vector<double>>& h, const std::vector<std::string>& names);

/// @brief Draws a ceteris-paribus profile: one panel per feature showing how one observation's
///        prediction changes as that feature varies over its observed range with the others held,
///        and the observation's own value marked.
/// @param x Observation.
/// @param data Rows (for ranges).
/// @param predict Model.
/// @param names Feature names.
/// @param columns Panels per row.
/// @return The layout.
/// @throws std::invalid_argument If sizes differ.
/// @par Example
/// @code
/// const auto f = dm::stats::plot_ceteris_paribus({1, 1}, {{0, 0}, {2, 2}},
///     [](const auto& r) { std::vector<double> o; for (const auto& v : r) o.push_back(v[0] - v[1]); return o; }, {"a", "b"});
/// std::println("{}", f.panel_count()); // 2
/// @endcode
/// @par References
/// - P. Biecek and T. Burzykowski (2021). Explanatory Model Analysis, chapter 10. Chapman & Hall/CRC.
///   doi:10.1201/9780429027192
graphics::RLayout plot_ceteris_paribus(const std::vector<double>& x, const std::vector<std::vector<double>>& data,
                                       const RowPredictor& predict, const std::vector<std::string>& names,
                                       std::size_t columns = 3);

/// @brief Draws, for each level of a factor, the mean prediction beside the mean outcome with a
///        ±1.96 SE interval, so subgroup miscalibration shows.
/// @param group Factor level per row.
/// @param predicted Prediction per row.
/// @param observed Outcome per row.
/// @return The plot.
/// @throws std::invalid_argument If sizes differ or are zero.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_group_breakdown({"a", "a", "b"}, {1, 2, 3}, {1, 3, 2});
/// std::println("{}", p.legend_entries().size()); // 2
/// @endcode
graphics::RPlot plot_group_breakdown(const std::vector<std::string>& group, const std::vector<double>& predicted,
                                     const std::vector<double>& observed);

} // namespace datamunge::stats
