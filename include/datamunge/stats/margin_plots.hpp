#pragma once
/// @file margin_plots.hpp
/// @brief Model-agnostic plots for margin, kernel and neighbour classifiers.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/knn_classifier.hpp>
#include <datamunge/stats/model_selection_plots.hpp>
#include <datamunge/stats/svm.hpp>

#include <cstdint>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_margin().
struct MarginPlotOptions {
    std::string negative_name{"-1"}; ///< Class for f < 0.
    std::string positive_name{"+1"}; ///< Class for f > 0.
    std::string x_label{"x"};        ///< X-axis label.
    std::string y_label{"y"};        ///< Y-axis label.
    std::string title{"Decision function and margins"}; ///< Plot title.
    std::vector<double> extra_levels{-2, 2};             ///< Further faint contour levels.
};

/// @brief A two-predictor binary decision function f with its boundary and margins.
///
/// Shading shows the sign of f; contours mark f = 0 (black, the boundary), f = ±1 (grey, the
/// margins) and faint extra levels. Points are coloured by class (sign −1 blue, +1 red); support
/// vectors get a dark ring. The subtitle counts support vectors and the points inside or beyond
/// their margin.
/// @param grid_x Increasing x coordinates of the grid.
/// @param grid_y Increasing y coordinates of the grid.
/// @param f Decision values, indexed f[y index][x index].
/// @param x Point x coordinates.
/// @param y Point y coordinates.
/// @param sign Class of each point, −1 or +1.
/// @param support Non-zero for support vectors (empty: none marked).
/// @param point_f Decision value at each point, for the margin count (empty: not counted).
/// @param options Class names and labels.
/// @return The plot.
/// @throws std::invalid_argument For a grid shape mismatch, point length mismatches or a sign other than ±1.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_margin({-2, 0, 2}, {-1, 1}, {{-2, 0, 2}, {-2, 0, 2}}, {-1.5, 1.5}, {0, 0}, {-1, 1}, {1, 1}, {-1.5, 1.5});
/// std::println("{}", p.subtitle_text()); // 2 support vectors; 0 points inside the margin
/// @endcode
/// @par References
/// Cortes, C. and Vapnik, V. (1995). Support-vector networks. Machine Learning, 20, 273–297.
/// @see SVM::decision_function(), SVM::training_details()
[[nodiscard]] graphics::RPlot plot_margin(const std::vector<double>& grid_x, const std::vector<double>& grid_y,
                                          const std::vector<std::vector<double>>& f, const std::vector<double>& x,
                                          const std::vector<double>& y, const std::vector<int>& sign,
                                          const std::vector<char>& support = {}, const std::vector<double>& point_f = {},
                                          const MarginPlotOptions& options = {});

/// @brief Result of svm_grid_search().
struct SVMGridSearch {
    std::vector<double> costs;                     ///< Cost values (columns).
    std::vector<double> gammas;                    ///< Kernel widths (rows).
    std::vector<std::vector<double>> accuracy;     ///< [gamma][cost] mean cross-validated accuracy.
    std::vector<std::vector<double>> accuracy_se;  ///< [gamma][cost] standard error over folds.
    std::vector<std::vector<double>> support;      ///< [gamma][cost] mean support-vector count over folds.
    std::size_t best_gamma{};                      ///< Row of the chosen cell.
    std::size_t best_cost{};                       ///< Column of the chosen cell.
};

/// @brief K-fold cross-validated SVM accuracy over a cost × γ grid.
///
/// Every cell refits the SVM on each training fold and scores 1 − SVM::error() on the held-out
/// fold; folds are shared by all cells. The chosen cell has the highest mean accuracy; ties go to
/// fewer mean support vectors (the simpler fit), then the smaller cost and the smaller γ.
/// @param data Labelled frame.
/// @param formula SVM formula.
/// @param costs Positive costs.
/// @param gammas Positive kernel widths.
/// @param base Other SVM options (kernel and so on); its cost and gamma are overridden.
/// @param folds Number of folds (2 ≤ folds ≤ rows).
/// @param seed Fold shuffle seed.
/// @return Accuracy, standard errors, support-vector counts and the chosen cell.
/// @throws std::invalid_argument For an empty or non-positive grid, or as SVM.
/// @par Example
/// @code
/// const auto g = dm::stats::svm_grid_search(dm::datasets::iris(), "Species ~ Petal.Length + Petal.Width", {0.1, 10}, {0.5}, {}, 3);
/// std::println("{} {}", g.accuracy.size(), g.accuracy[0].size()); // 1 2
/// @endcode
/// @see plot_svm_grid(), kfold_indices()
[[nodiscard]] SVMGridSearch svm_grid_search(const dstruct::DataFrame& data, const std::string& formula, const std::vector<double>& costs,
                                            const std::vector<double>& gammas, SVMOptions base = {}, std::size_t folds = 5,
                                            std::uint64_t seed = 1);

/// @brief Two heatmaps from svm_grid_search(): cross-validated accuracy (with ties outlined, as
/// plot_hyperparameter_grid()) and the mean number of support vectors, each with the chosen cell
/// outlined in red.
/// @param search Output of svm_grid_search().
/// @return The 1 × 2 layout.
/// @throws std::invalid_argument For an empty search.
/// @par Example
/// @code
/// const auto g = dm::stats::svm_grid_search(dm::datasets::iris(), "Species ~ Petal.Length + Petal.Width", {0.1, 10}, {0.5}, {}, 3);
/// std::println("{}", dm::stats::plot_svm_grid(g).panel_count()); // 2
/// @endcode
/// @see svm_grid_search(), plot_hyperparameter_grid()
[[nodiscard]] graphics::RLayout plot_svm_grid(const SVMGridSearch& search);

/// @brief A Gram (kernel) matrix as a heatmap with rows and columns grouped by class.
///
/// Rows are stably sorted by label (first-appearance order of the labels), so class blocks lie on
/// the diagonal; lines separate the blocks and each block is labelled. The subtitle gives the
/// mean within-class and between-class kernel value (off-diagonal entries only), which measures
/// how well the kernel groups the classes.
/// @param K Square symmetric matrix of kernel values.
/// @param labels Class of each row of K.
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If K is not square, is empty or labels has the wrong length.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> K(3, 3, {1, 0.8, 0.1, 0.8, 1, 0.2, 0.1, 0.2, 1});
/// const auto p = dm::stats::plot_kernel_matrix(K, {"a", "a", "b"});
/// std::println("{}", p.subtitle_text()); // mean within class 0.8, between classes 0.15
/// @endcode
/// @see SVM::kernel_matrix()
[[nodiscard]] graphics::RPlot plot_kernel_matrix(const linalg::DenseMatrix<double>& K, const std::vector<std::string>& labels,
                                                 const std::string& title = "Kernel matrix ordered by class");

/// @brief Options for plot_neighbors().
struct NeighborPlotOptions {
    double x_scale{1.0};      ///< Raw x units per unit of distance (KNNClassifier::feature_scales()).
    double y_scale{1.0};      ///< Raw y units per unit of distance.
    bool weighted{false};     ///< Weight votes by 1/d (a zero distance takes all the vote).
    std::string x_label{"x"}; ///< X-axis label.
    std::string y_label{"y"}; ///< Y-axis label.
    std::string title{};      ///< Left-panel title; empty gives "k = K neighbours of the query".
    /// @brief 0 shows all points; a value ≥ 1 frames the left panel to the query ± zoom × the
    ///        neighbourhood radius (in each axis's units) and draws only the points inside it.
    double zoom{0.0};
};

/// @brief One query, its k nearest neighbours and their vote.
///
/// Left: training points coloured by class (class_palette() in sorted-label order), the query as
/// a black cross, a spoke to each neighbour and the neighbourhood boundary, the ellipse with
/// semi-axes d_k × x_scale and d_k × y_scale where d_k is the k-th distance (a circle in distance
/// units, exact for the Euclidean metric). Right: the vote share of each class, with the winner,
/// the largest share (ties go to the first label in sorted order), named in the subtitle.
/// @param x Training x coordinates.
/// @param y Training y coordinates.
/// @param labels Training class labels.
/// @param query_x Query x coordinate.
/// @param query_y Query y coordinate.
/// @param neighbors Training rows of the k neighbours, nearest first.
/// @param distances Their distances, in distance units.
/// @param options Scales, weighting and labels.
/// @return The 1 × 2 layout.
/// @throws std::invalid_argument For length mismatches, no neighbours, an out-of-range row, a negative distance or a zoom in (0, 1).
/// @par Example
/// @code
/// const auto l = dm::stats::plot_neighbors({0, 1, 3}, {0, 0, 0}, {"a", "a", "b"}, 0.4, 0, {0, 1, 2}, {0.4, 0.6, 2.6});
/// std::println("{}", l.panel(1).subtitle_text()); // predicted a (2 of 3 votes)
/// @endcode
/// @par References
/// Cover, T. and Hart, P. (1967). Nearest neighbor pattern classification. IEEE Transactions on Information Theory, 13(1), 21–27.
/// @see KNNClassifier::kneighbors(), KNNClassifier::feature_scales()
[[nodiscard]] graphics::RLayout plot_neighbors(const std::vector<double>& x, const std::vector<double>& y,
                                               const std::vector<std::string>& labels, double query_x, double query_y,
                                               const std::vector<std::size_t>& neighbors, const std::vector<double>& distances,
                                               const NeighborPlotOptions& options = {});

/// @brief Cross-validated kNN misclassification error against the number of neighbours.
///
/// For each k, every fold fits KNNClassifier on the other folds and records the resubstitution
/// error on those training rows (each row is its own nearest neighbour, so k = 1 gives 0 unless
/// rows with identical predictors carry different classes) and
/// the error on the held-out fold. Scores are errors, so lower is better and larger k is simpler;
/// `one_se` is the largest k whose error is within one standard error of the best.
/// @param data Labelled frame with a string response; a row with a missing predictor counts as an error.
/// @param formula kNN formula.
/// @param ks Numbers of neighbours, each at least 1.
/// @param base Other kNN options (metric, weighting, standardisation); k is overridden.
/// @param folds Number of folds.
/// @param seed Fold seed.
/// @return The curve, ready for plot_validation_curve().
/// @throws std::invalid_argument For an empty ks or a k that is not a positive integer, or as KNNClassifier.
/// @throws std::exception If the response column is not a string column (via DataFrame::get_column).
/// @par Example
/// @code
/// const auto vc = dm::stats::knn_validation_curve(dm::datasets::iris(), "Species ~ Petal.Length + Petal.Width", {1, 5, 15}, {}, 5);
/// // Not 0: some iris flowers share petal measurements but not species.
/// std::println("{:.2f}", vc.train_mean[0]); // 0.01
/// @endcode
/// @see plot_validation_curve(), KNNClassifier::loo_accuracy_path()
[[nodiscard]] ValidationCurve knn_validation_curve(const dstruct::DataFrame& data, const std::string& formula, const std::vector<double>& ks,
                                                   KNNClassifierOptions base = {}, std::size_t folds = 5, std::uint64_t seed = 1);

/// @brief A linear decision rule w·x + b = 0 in two predictors.
struct LinearBoundary {
    std::string name;  ///< Legend label.
    double w1{};       ///< Weight of the x predictor.
    double w2{};       ///< Weight of the y predictor.
    double b{};        ///< Bias; the rule predicts +1 when w1 x + w2 y + b > 0.
};

/// @brief Labelled points with one or more linear boundaries and their normal vectors.
///
/// Each boundary is drawn across the plotted range, with an arrow along its unit normal
/// w / ‖w‖ from the point of the boundary nearest the data centroid, pointing to the +1 side.
/// Equal axis scaling (aspect 1) keeps the normal visibly perpendicular. Each boundary's
/// training errors are counted in the subtitle. Points with label +1 are red and −1 blue.
/// @param x Point x coordinates.
/// @param y Point y coordinates.
/// @param label Point labels, each −1 or +1.
/// @param boundaries Rules to draw; each needs a non-zero weight vector.
/// @param x_label X-axis label.
/// @param y_label Y-axis label.
/// @param negative_name Legend name of label −1.
/// @param positive_name Legend name of label +1.
/// @return The plot.
/// @throws std::invalid_argument For length mismatches, no points or boundaries, a label other than ±1, or w = 0.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_linear_boundary({0, 1, 3, 4}, {0, 1, 3, 4}, {-1, -1, 1, 1}, {{"rule", 1, 1, -4}});
/// std::println("{}", p.subtitle_text()); // training errors: rule 0
/// @endcode
/// @par References
/// Rosenblatt, F. (1958). The perceptron: a probabilistic model for information storage and organization in the brain. Psychological Review, 65(6), 386–408.
/// @see plot_linear_weights(), plot_margin()
[[nodiscard]] graphics::RPlot plot_linear_boundary(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& label,
                                                   const std::vector<LinearBoundary>& boundaries, const std::string& x_label = "x",
                                                   const std::string& y_label = "y", const std::string& negative_name = "-1",
                                                   const std::string& positive_name = "+1");

/// @brief One model's weight vector for plot_linear_weights().
struct LinearWeights {
    std::string name;            ///< Model name.
    std::vector<double> values;  ///< One weight per predictor.
};

/// @brief Weight vectors of several linear models as grouped horizontal bars, one group per predictor.
///
/// Linear rules are invariant to rescaling (w, b) by a positive constant, and perceptron, Winnow
/// and logistic weights live on unrelated scales, so by default each vector is divided by its
/// Euclidean norm before drawing; the subtitle then gives the cosine similarity of each model's
/// direction with the first's.
/// @param names Predictor names, top to bottom.
/// @param models Weight vectors, each the length of @p names (at most 6 models).
/// @param normalize Divide each vector by its Euclidean norm.
/// @return The plot.
/// @throws std::invalid_argument For no models, more than 6, a length mismatch, or a zero vector when normalising.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_linear_weights({"a", "b"}, {{"m1", {3, 4}}, {"m2", {6, 8}}});
/// std::println("{}", p.subtitle_text()); // unit-length weights; cosine with m1: m2 1
/// @endcode
/// @see plot_linear_boundary()
[[nodiscard]] graphics::RPlot plot_linear_weights(const std::vector<std::string>& names, const std::vector<LinearWeights>& models,
                                                  bool normalize = true);

/// @brief Options for plot_online_learning().
struct OnlineLearningOptions {
    std::vector<std::string> weight_names{}; ///< One name per weight (empty: w1, w2, ...).
    std::size_t examples_per_epoch{0};       ///< If positive, the x axis also counts epochs in the subtitle.
    std::size_t max_points{2000};            ///< Thin each curve to about this many points (0 keeps all).
};

/// @brief The course of an online learner over the examples it has seen.
///
/// Three panels against the number of examples seen: the cumulative number of mistakes
/// (updates); each weight after every example; and the cosine between the current weight vector
/// and the final one, which shows when the direction, and hence the rule, settles even while the
/// weights' scale keeps growing. Long traces are drawn at a uniform stride of examples that
/// includes the first and last; the values drawn are exact at those examples. The subtitles
/// report the total mistakes, the last example with a mistake (computed from every example), the
/// final weight norm, and the first example from which the cosine stays at or above 0.99.
/// @param mistake One flag per example seen, in order: non-zero if the learner updated.
/// @param weights The weight vector after each example (all the same length).
/// @param options Names, epoch size and thinning.
/// @return The 1 × 3 layout.
/// @throws std::invalid_argument For no examples, a length mismatch, ragged or empty weights, or wrong names.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_online_learning({1, 0, 1, 0}, {{1, 0}, {1, 0}, {1, 1}, {1, 1}});
/// std::println("{}", l.panel(0).subtitle_text()); // 2 mistakes; last at example 3
/// @endcode
/// @par References
/// Novikoff, A. B. J. (1962). On convergence proofs on perceptrons. Symposium on the Mathematical Theory of Automata, 12, 615–622.
/// @see algorithms::perceptron_trace()
[[nodiscard]] graphics::RLayout plot_online_learning(const std::vector<char>& mistake, const std::vector<std::vector<double>>& weights,
                                                     const OnlineLearningOptions& options = {});

} // namespace datamunge::stats
