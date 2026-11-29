#pragma once
/// @file ensemble_plots.hpp
/// @brief Model-agnostic plots for tree ensembles: error paths, proximities and outlyingness.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/interpretation_plots.hpp>
#include <datamunge/stats/tree_structure.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_error_path().
struct ErrorPathOptions {
    std::string title{"Out-of-bag error"}; ///< Plot title.
    std::string x_label{"Number of trees"}; ///< X-axis label.
    std::string y_label{"Error"};           ///< Y-axis label.
    double tolerance{0.0};                  ///< If positive, mark where the first curve stays within this of its final value.
    bool zero_based{false};                 ///< Element 0 is "0 trees" (staged boosting) instead of "1 tree".
};

/// @brief Error against the number of trees: the first curve drawn heavily (usually the overall
/// out-of-bag error), further curves thinner (per-class errors, or a test-set curve).
///
/// A thin grey line marks the first curve's final value. With a positive tolerance, a vertical
/// line marks the first number of trees after which the first curve never again leaves the
/// band final ± tolerance, and the subtitle reports it. NaN values (no out-of-bag rows yet) are
/// skipped.
/// @param curves Error paths; curve \f$j\f$ element \f$t\f$ is the error after \f$t+1\f$ trees
/// (\f$t\f$ with zero_based).
/// @param names One legend name per curve.
/// @param options Labels and tolerance.
/// @return The plot.
/// @throws std::invalid_argument For no curves, a name count mismatch, or a first curve with no finite value.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_error_path({{0.3, 0.2, 0.11, 0.1, 0.1}}, {"OOB"}, {.tolerance = 0.02});
/// std::println("{}", p.subtitle_text()); // final 0.1; within ±0.02 from 3 trees on
/// @endcode
/// @par References
/// Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32. Liaw, A. and Wiener, M. (2002).
/// Classification and regression by randomForest. R News, 2(3), 18–22.
/// @see RandomForestClassifier::oob_accuracy_path(), RandomForestClassifier::oob_class_error_paths(),
///      RandomForestRegressor::oob_rmse_path()
[[nodiscard]] graphics::RPlot plot_error_path(const std::vector<std::vector<double>>& curves,
                                              const std::vector<std::string>& names,
                                              const ErrorPathOptions& options = {});

/// @brief Random-forest proximity: the share of trees in which two rows reach the same leaf.
///
/// With @p in_bag given and @p oob_only set, the pair \f$(i,j)\f$ counts only trees for which
/// both rows were out of bag (R's `oob.prox`), which avoids the inflated proximities of rows that
/// trained the same leaf. Pairs never jointly out of bag get proximity 0. The diagonal is 1.
/// @param leaves Leaf index of each row in each tree, [tree][row] (RandomForestClassifier::training_leaves()).
/// @param in_bag Times each row was drawn for each tree, [tree][row]; may be empty unless @p oob_only.
/// @param oob_only Count only trees where both rows are out of bag.
/// @return The symmetric n × n proximity matrix.
/// @throws std::invalid_argument For no trees, ragged input, or @p oob_only without in-bag counts.
/// @par Example
/// @code
/// const auto p = dm::stats::forest_proximity({{1, 1, 2}, {3, 4, 4}});
/// std::println("{} {} {}", p(0, 1), p(1, 2), p(0, 2)); // 0.5 0.5 0
/// @endcode
/// @par References
/// Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32. Liaw, A. and Wiener, M. (2002).
/// Classification and regression by randomForest. R News, 2(3), 18–22.
/// @see forest_outlyingness(), plot_forest_proximity()
[[nodiscard]] linalg::DenseMatrix<double> forest_proximity(const std::vector<std::vector<std::size_t>>& leaves,
                                                           const std::vector<std::vector<int>>& in_bag = {},
                                                           bool oob_only = false);

/// @brief Breiman's outlier measure from a proximity matrix: \f$n/\sum_{j}P_{ij}^2\f$ over the other
/// rows \f$j\f$ of the same class, then centred by the class median and divided by the class median
/// absolute deviation, as R's `outlier()`.
/// @param proximity The n × n proximity matrix.
/// @param labels Class of each row.
/// @return One standardised outlyingness per row; large values (above about 10) are unusual.
/// @throws std::invalid_argument For a size mismatch.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> p(4, 4, 0.0);
/// for (std::size_t i = 0; i < 4; ++i) p(i, i) = 1;
/// p(0, 1) = p(1, 0) = 0.9, p(0, 2) = p(2, 0) = 0.8, p(1, 2) = p(2, 1) = 0.85, p(3, 0) = p(0, 3) = 0.1;
/// const auto o = dm::stats::forest_outlyingness(p, {"a", "a", "a", "a"});
/// std::println("{}", o[3] > 10 * o[0]); // true
/// @endcode
/// @see forest_proximity(), plot_forest_proximity()
[[nodiscard]] std::vector<double> forest_outlyingness(const linalg::DenseMatrix<double>& proximity,
                                                      const std::vector<std::string>& labels);

/// @brief Two panels from a forest's proximities: a classical MDS of \f$1-P\f$ coloured by class
/// (R's `MDSplot`), and the outlier measure of every row by class, with the most outlying labelled.
/// @param proximity The n × n proximity matrix.
/// @param labels Class of each row.
/// @param row_names Point labels for the outliers (empty: 1-based row numbers).
/// @param label_top Number of most outlying rows to label.
/// @return The 1 × 2 layout.
/// @throws std::invalid_argument For a size mismatch or fewer than three rows.
/// @par Example
/// @code
/// const dm::stats::RandomForestClassifier f(dm::datasets::iris(), "Species ~ .", {.n_trees = 30});
/// const auto p = dm::stats::forest_proximity(f.training_leaves());
/// std::println("{}", dm::stats::plot_forest_proximity(p, dm::datasets::iris().get_column<std::string>("Species").values()).panel_count()); // 2
/// @endcode
/// @see forest_proximity(), forest_outlyingness(), MDS::from_distances()
[[nodiscard]] graphics::RLayout plot_forest_proximity(const linalg::DenseMatrix<double>& proximity,
                                                      const std::vector<std::string>& labels,
                                                      const std::vector<std::string>& row_names = {},
                                                      std::size_t label_top = 5);

/// @brief One set of prediction intervals for plot_prediction_intervals().
struct IntervalSet {
    std::string name;          ///< Method name (panel title).
    std::vector<double> lower; ///< Lower limit per row.
    std::vector<double> upper; ///< Upper limit per row.
};

/// @brief Options for plot_prediction_intervals().
struct PredictionIntervalOptions {
    double nominal{0.9};               ///< Nominal coverage, quoted in the subtitles.
    std::string x_label{"Rows, ordered by prediction"}; ///< X-axis label.
    std::string y_label{"Response"};   ///< Y-axis label.
};

/// @brief Side-by-side panels comparing interval methods on the same held-out rows.
///
/// Each panel (one per set, at most four) orders the rows by their point prediction and draws
/// the interval as a vertical bar, the prediction as a dark tick and the observed response as a
/// point: blue inside its interval, red outside. Its subtitle gives the empirical coverage
/// against the nominal level and the mean width. All panels share the y range.
/// @param truth Observed responses.
/// @param prediction Point predictions (the ordering key).
/// @param sets Interval methods.
/// @param options Nominal level and labels.
/// @return One-row layout.
/// @throws std::invalid_argument For no sets, more than four, or length mismatches.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_prediction_intervals({1, 2, 3}, {1.1, 2.2, 2.6}, {{"A", {0.5, 1.5, 2.0}, {1.5, 2.5, 2.9}}});
/// std::println("{}", l.panel(0).subtitle_text()); // coverage 2/3 = 67% (nominal 90%), mean width 0.967
/// @endcode
/// @see RandomForestRegressor::predict_quantiles(), RandomForestRegressor::tree_predictions(), plot_conformal_intervals()
[[nodiscard]] graphics::RLayout plot_prediction_intervals(const std::vector<double>& truth, const std::vector<double>& prediction,
                                                          const std::vector<IntervalSet>& sets,
                                                          const PredictionIntervalOptions& options = {});

/// @brief How one predictor is used across the trees of an ensemble.
struct PredictorUsage {
    std::string name;                         ///< Predictor name.
    std::vector<std::size_t> min_depth_count; ///< Element d: trees whose shallowest split on it is at depth d (root 0).
    std::size_t trees_used{};                 ///< Trees with at least one split on it.
    double mean_min_depth{};                  ///< Mean shallowest split depth; a tree not using it counts its own depth.
    std::size_t splits{};                     ///< Total splits on it, all trees.
    std::size_t root_splits{};                ///< Trees whose root splits on it.
};

/// @brief Minimal depth and split counts of every predictor over a set of trees.
///
/// The minimal depth of a predictor in a tree is the depth of its shallowest split there (root 0);
/// predictors that matter tend to be split on near the root of many trees (Ishwaran et al. 2010).
/// A tree that never splits on the predictor contributes its own depth to the mean, a lower bound
/// on the depth the predictor would have needed.
/// @param trees Tree nodes, one vector per tree.
/// @param feature_names Predictor names for each tree's feature indices: one vector per tree, or a single vector shared by all.
/// @return One entry per distinct predictor name, sorted by mean minimal depth (shallowest first).
/// @throws std::invalid_argument For no trees, a names count other than 1 or the tree count, or a malformed tree.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 1, .threshold = 0.5, .left = 1, .right = 2};
/// t[1].depth = t[2].depth = 1;
/// const auto u = dm::stats::tree_usage({t, t}, {{"a", "b"}});
/// std::println("{} {} {}", u[0].name, u[0].root_splits, u[1].mean_min_depth); // b 2 1
/// @endcode
/// @par References
/// Ishwaran, H., Kogalur, U. B., Gorodeski, E. Z., Minn, A. J. and Lauer, M. S. (2010). High-dimensional
/// variable selection for survival data. JASA, 105, 205–217.
/// @see plot_tree_usage()
[[nodiscard]] std::vector<PredictorUsage> tree_usage(const std::vector<std::vector<BinaryTreeNode>>& trees,
                                                     const std::vector<std::vector<std::string>>& feature_names);

/// @brief Two panels from tree_usage(): for each predictor, a horizontal bar split by the depth of
/// its shallowest split (root darkest, unused trees grey) with the mean minimal depth written beside
/// it; and its total split count with the root-split count marked.
/// @param usage Output of tree_usage().
/// @param top Show at most this many predictors (0 shows all).
/// @return The 1 × 2 layout.
/// @throws std::invalid_argument For empty usage.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 1, .threshold = 0.5, .left = 1, .right = 2};
/// t[1].depth = t[2].depth = 1;
/// std::println("{}", dm::stats::plot_tree_usage(dm::stats::tree_usage({t}, {{"a", "b"}})).panel_count()); // 2
/// @endcode
/// @see tree_usage()
[[nodiscard]] graphics::RLayout plot_tree_usage(const std::vector<PredictorUsage>& usage, std::size_t top = 0);

/// @brief Result of early_stopping().
struct EarlyStopping {
    std::size_t best{};     ///< Index of the lowest validation loss up to the stopping point.
    std::size_t stop{};     ///< Index at which training stops: patience rounds without improvement, or the last index.
    double best_value{};    ///< Validation loss at @ref best.
    bool triggered{};       ///< True when the patience rule stopped before the last index.
};

/// @brief The patience rule for early stopping on a validation curve (lower is better).
///
/// Walking forward, a round improves when its loss is below the best so far by more than
/// @p min_delta. Training stops at the first index that is @p patience rounds past the last
/// improvement; the returned model is the one at the best index.
/// @param validation Validation loss per round (index 0 is the first stage).
/// @param patience Rounds without improvement before stopping (at least 1).
/// @param min_delta Minimum decrease that counts as an improvement.
/// @return Best and stopping indices.
/// @throws std::invalid_argument For an empty curve, zero patience, a negative delta or a non-finite loss.
/// @par Example
/// @code
/// const auto e = dm::stats::early_stopping({1.0, 0.6, 0.5, 0.52, 0.51, 0.55, 0.4}, 3);
/// std::println("{} {} {}", e.best, e.stop, e.triggered); // 2 5 true
/// @endcode
/// @see plot_boosting_curves()
[[nodiscard]] EarlyStopping early_stopping(const std::vector<double>& validation, std::size_t patience, double min_delta = 0.0);

/// @brief Options for plot_boosting_curves().
struct BoostingCurveOptions {
    std::size_t patience{10};             ///< Early-stopping patience (0: mark only the minimum).
    double min_delta{0.0};                ///< Minimum improvement for early_stopping().
    bool zero_based{true};                ///< Element 0 is round 0 (the prior-only model).
    std::string metric{"Loss"};           ///< Y-axis label.
    std::string title{"Training and validation loss"}; ///< Plot title.
};

/// @brief Training and validation loss against boosting round, with the validation minimum and the
/// round at which a patience rule would stop.
///
/// The training curve is blue and the validation curve red. A green vertical line marks the best
/// validation round and, when the rule triggers, a grey one marks where training stops; the
/// subtitle states both. Any number of rounds is accepted; the curves must have equal length.
/// @param training Training loss per round.
/// @param validation Validation loss per round.
/// @param options Patience, indexing and labels.
/// @return The plot.
/// @throws std::invalid_argument For empty or unequal curves, or as early_stopping().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_boosting_curves({1, 0.6, 0.4, 0.3, 0.2, 0.15, 0.1}, {1.0, 0.6, 0.5, 0.52, 0.51, 0.55, 0.4},
///                                                {.patience = 3});
/// std::println("{}", p.subtitle_text()); // best validation 0.5 at round 2; patience 3 stops at round 5
/// @endcode
/// @see early_stopping(), XGBoostClassifier::staged_evaluation(), plot_error_path()
[[nodiscard]] graphics::RPlot plot_boosting_curves(const std::vector<double>& training, const std::vector<double>& validation,
                                                   const BoostingCurveOptions& options = {});

/// @brief One stage for plot_staged_fit(): a label and the fitted curve on the grid.
struct StagedFit {
    std::string label;       ///< Panel title, such as "after 5 rounds".
    std::vector<double> fit; ///< Fitted values at the grid points.
};

/// @brief Options for plot_staged_fit().
struct StagedFitOptions {
    std::string x_label{"x"}; ///< X-axis label.
    std::string y_label{"y"}; ///< Y-axis label.
    std::size_t columns{0};   ///< Panels per row (0: up to three).
};

/// @brief Small multiples of a one-predictor fit as an ensemble grows: each panel shows the data
/// in grey, the previous stage's curve faintly and the current stage's curve in blue, with the
/// training RMSE of the stage interpolated at the data from the grid curve.
/// @param x Predictor values of the data.
/// @param y Responses of the data.
/// @param grid Increasing grid of predictor values.
/// @param stages Fits on the grid (one to nine).
/// @param options Labels and columns.
/// @return The layout.
/// @throws std::invalid_argument For length mismatches, a non-increasing grid, or no or too many stages.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_staged_fit({0, 1, 2}, {0, 1, 2}, {0, 2}, {{"start", {1, 1}}, {"end", {0, 2}}});
/// std::println("{}", l.panel(1).subtitle_text()); // RMSE 0
/// @endcode
/// @see GBMRegressor::staged_predict(), XGBoostRegressor::staged_predict()
[[nodiscard]] graphics::RLayout plot_staged_fit(const std::vector<double>& x, const std::vector<double>& y,
                                                const std::vector<double>& grid, const std::vector<StagedFit>& stages,
                                                const StagedFitOptions& options = {});

/// @brief Observation weights and margins of a ±1 boosting run (AdaBoost), round by round.
struct BoostingWeights {
    std::vector<std::vector<double>> weights; ///< [t][i]: weight of row i entering round t+1 (t = 0..T; t = T is after the last round); each sums to 1.
    std::vector<std::vector<double>> margins; ///< [t][i]: normalised margin \f$y_i\sum_{s\le t+1}\alpha_s h_s(x_i)/\sum_{s\le t+1}\alpha_s\f$.
    std::vector<double> alpha;                ///< Vote weights, as given.
    std::vector<double> weak_error;           ///< Weighted error \f$\varepsilon_t\f$ of each round's learner under its weights.
};

/// @brief Replays AdaBoost's reweighting from the weak learners' predictions and votes:
/// \f$D_1=1/n\f$, \f$D_{t+1}(i)\propto D_t(i)\exp(-\alpha_t y_i h_t(x_i))\f$.
/// @param labels ±1 labels.
/// @param weak Each round's ±1 predictions, [round][row].
/// @param alpha Each round's vote weight.
/// @return Weights, margins and weighted errors.
/// @throws std::invalid_argument For mismatched sizes or labels other than ±1.
/// @par Example
/// @code
/// const auto w = dm::stats::boosting_weights({1, 1, -1, -1}, {{1, -1, -1, -1}}, {0.5 * std::log(3.0)});
/// std::println("{:.3f} {:.3f}", w.weak_error[0], w.weights[1][1]); // 0.250 0.500
/// @endcode
/// @par References
/// Freund, Y. and Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an
/// application to boosting. JCSS, 55, 119–139. Schapire, R. E., Freund, Y., Bartlett, P. and Lee, W. S.
/// (1998). Boosting the margin. Annals of Statistics, 26, 1651–1686.
/// @see AdaBoostClassifier::round_predictions(), plot_boosting_weights()
[[nodiscard]] BoostingWeights boosting_weights(const std::vector<int>& labels, const std::vector<std::vector<int>>& weak,
                                               const std::vector<double>& alpha);

/// @brief Three panels from boosting_weights(): the spread of the observation weights across rounds
/// (median, 90th percentile and maximum of \f$nD_t\f$ on a log10 scale, with the rows that end up
/// heaviest), the vote weights \f$\alpha_t\f$, and the cumulative distribution of the normalised
/// training margins after selected rounds.
/// @param w Output of boosting_weights().
/// @param margin_rounds Round counts for the margin curves (empty: 5, 50 and the last, where available).
/// @param highlight Number of heaviest rows to trace.
/// @return The 1 × 3 layout.
/// @throws std::invalid_argument For no rounds or a margin round out of range.
/// @par Example
/// @code
/// const auto w = dm::stats::boosting_weights({1, 1, -1, -1}, {{1, -1, -1, -1}, {1, 1, 1, -1}}, {0.55, 0.5});
/// std::println("{}", dm::stats::plot_boosting_weights(w).panel_count()); // 3
/// @endcode
/// @see boosting_weights()
[[nodiscard]] graphics::RLayout plot_boosting_weights(const BoostingWeights& w, const std::vector<std::size_t>& margin_rounds = {},
                                                      std::size_t highlight = 3);

/// @brief One importance measure for plot_importance_comparison().
struct ImportanceMeasure {
    std::string name;            ///< Panel title, such as "Gain" or "Permutation".
    std::vector<double> values;  ///< One value per predictor (any scale; drawn as a share of the panel maximum).
    std::vector<double> error;   ///< Optional ± whisker per predictor, on the same scale (empty: none).
};

/// @brief Importance measures side by side: one panel per measure with the predictors in the same
/// order (by the first measure), each bar scaled to that measure's largest value, and each
/// subtitle giving the rank of every predictor and the Spearman correlation with the first measure.
/// @param names Predictor names.
/// @param measures Two to six measures, each with one value per predictor.
/// @return The one-row layout.
/// @throws std::invalid_argument For fewer than two or more than six measures, or size mismatches.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_importance_comparison({"a", "b", "c"}, {{"gain", {3, 2, 1}, {}}, {"splits", {1, 2, 3}, {}}});
/// std::println("{}", l.panel(1).subtitle_text()); // Spearman with gain: -1
/// @endcode
/// @see XGBoostRegressor::importance_table(), permutation_importance()
[[nodiscard]] graphics::RLayout plot_importance_comparison(const std::vector<std::string>& names,
                                                           const std::vector<ImportanceMeasure>& measures);

/// @brief Result of monotone_check().
struct MonotoneCheck {
    int direction{};          ///< Declared direction: +1 non-decreasing, -1 non-increasing, 0 none.
    std::size_t curves{};     ///< ICE curves examined.
    std::size_t violating{};  ///< ICE curves with a step against the direction larger than the tolerance.
    double worst{};           ///< Largest step against the direction over all ICE curves (0 if none).
    double pd_change{};       ///< PD at the last grid value minus PD at the first.
};

/// @brief Checks every ICE curve of a partial-dependence result against a declared monotone direction.
/// @param pd Output of partial_dependence() (with ICE curves).
/// @param direction +1, −1 or 0 (0 reports the largest step either way as `worst`, with no violations).
/// @param tolerance Steps against the direction up to this size are ignored.
/// @return Counts and the worst step.
/// @throws std::invalid_argument For a direction outside {−1, 0, 1}.
/// @par Example
/// @code
/// dm::stats::PartialDependence pd;
/// pd.grid = {0, 1, 2}, pd.average = {0, 1, 1.5}, pd.ice = {{0, 1, 2}, {0, 1, 0.9}};
/// const auto c = dm::stats::monotone_check(pd, 1);
/// std::println("{} {:.1f}", c.violating, c.worst); // 1 0.1
/// @endcode
/// @see plot_constraint_check(), XGBoostRegressorOptions::monotone_constraints
[[nodiscard]] MonotoneCheck monotone_check(const PartialDependence& pd, int direction, double tolerance = 1e-9);

/// @brief Interaction statistics with the pairs a model was allowed to use, for plot_constraint_check().
struct InteractionCheck {
    std::vector<std::string> names;          ///< Predictor names, in the order of @ref h.
    std::vector<std::vector<double>> h;      ///< Pairwise H² (friedman_h()).
    std::vector<std::vector<char>> allowed;  ///< allowed[i][j] non-zero when i and j may interact.
};

/// @brief Partial dependence with the declared constraints: one panel per predictor showing its ICE
/// curves (grey, or red when they break the declared direction) and the PD curve, titled with the
/// declared constraint and subtitled with the check; optionally a final panel of pairwise H² with
/// forbidden pairs in red, which should be near zero.
/// @param pds Partial dependence of each constrained predictor.
/// @param names One name per entry of @p pds.
/// @param directions Declared direction per entry (+1, −1 or 0).
/// @param interactions Optional interaction check (empty names: no panel).
/// @return The layout.
/// @throws std::invalid_argument For size mismatches, no predictors, or more than eight panels.
/// @par Example
/// @code
/// dm::stats::PartialDependence pd;
/// pd.grid = {0, 1}, pd.average = {0, 1}, pd.ice = {{0, 1}};
/// std::println("{}", dm::stats::plot_constraint_check({pd}, {"x"}, {1}).panel(0).subtitle_text()); // 0 of 1 curves decrease; PD change +1
/// @endcode
/// @see monotone_check(), partial_dependence(), friedman_h()
[[nodiscard]] graphics::RLayout plot_constraint_check(const std::vector<PartialDependence>& pds, const std::vector<std::string>& names,
                                                      const std::vector<int>& directions, const InteractionCheck& interactions = {});

/// @brief One stump's additive contribution: @ref left when x[feature] ≤ threshold, else @ref right.
struct StumpTerm {
    std::size_t feature{}; ///< Zero-based predictor index.
    double threshold{};    ///< Split point; equality goes left.
    double left{};         ///< Contribution at or below the threshold.
    double right{};        ///< Contribution above the threshold.
};

/// @brief The per-predictor shape functions of an additive stump ensemble (LogitBoost, AdaBoost, …).
///
/// Summing the stumps that split on predictor j gives a step function f_j(x_j), and the model's
/// score is Σ_j f_j(x_j) (plus any constant). Each predictor with at least one stump gets a panel
/// showing f_j centred to mean zero over the rows of @p X, with a rug of those rows; the subtitle
/// gives the number of stumps and the range of f_j (its influence on the score). Predictors with
/// no stump are omitted.
/// @param terms The stumps, already scaled to their contribution (e.g. 0.5 × stump for LogitBoost, α·h for AdaBoost).
/// @param names Predictor names.
/// @param X Training rows (row-major), for the centring, the x range and the rug.
/// @param score_name Y-axis label.
/// @return One panel per used predictor, in predictor order.
/// @throws std::invalid_argument For no rows, ragged rows, a feature index out of range or no terms.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_stump_shapes({{0, 1.5, -1, 1}, {0, 2.5, 0, 0.5}}, {"x"}, {{1}, {2}, {3}});
/// std::println("{}", l.panel(0).subtitle_text()); // 2 stumps; range 2.5
/// @endcode
/// @par References
/// Friedman, J., Hastie, T. and Tibshirani, R. (2000). Additive logistic regression: a statistical view of boosting. Annals of Statistics, 28(2), 337–407.
/// @see algorithms::logitboost_train()
[[nodiscard]] graphics::RLayout plot_stump_shapes(const std::vector<StumpTerm>& terms, const std::vector<std::string>& names,
                                                  const std::vector<std::vector<double>>& X, const std::string& score_name = "contribution to F");

} // namespace datamunge::stats
