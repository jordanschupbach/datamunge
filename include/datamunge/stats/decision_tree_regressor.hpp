/// @file decision_tree_regressor.hpp
/// @brief Formula and DataFrame adapter for native squared-error regression trees.
#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/random/random.hpp>
#include <datamunge/stats/decision_tree_regressor.h>
#include <datamunge/stats/formula.hpp>
#include <datamunge/stats/tree_structure.hpp>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Controls tree depth, split eligibility, and feature subsampling.
/// @par Example
/// See the DecisionTreeRegressor constructor.
struct DecisionTreeRegressorOptions {
    std::size_t max_depth{5};              ///< Maximum depth below the root, at least one.
    std::size_t min_samples_split{2};      ///< Minimum training rows to attempt a split.
    std::size_t min_samples_leaf{1};       ///< Minimum training rows in either child.
    double min_impurity_decrease{0.0};     ///< Required reduction in unscaled squared error.
    std::size_t max_features{0};           ///< Number of predictors drawn per node, or zero for all.
    std::uint64_t random_seed{0};          ///< Seed for predictor subsampling.
};

/// @brief CART-style squared-error regression tree (R's rpart).
///
/// Threshold splits minimize child squared error; each terminal node predicts its
/// training mean. The formula intercept is suppressed and incomplete rows are dropped.
/// Copies share an immutable fit and retain their own resolved design and fitted values.
/// @par Example
/// See the DecisionTreeRegressor constructor.
/// @par References
/// - Breiman, Friedman, Olshen and Stone (1984), Classification and Regression Trees.
class DecisionTreeRegressor {
 public:
    /// @brief Fits a tree to the complete rows of a training frame.
    /// @param data Frame with a numeric response and the formula predictors.
    /// @param formula R-style formula selecting response and predictors.
    /// @param options Growth and sampling controls. By default the maximum depth is five.
    /// @throws std::invalid_argument On an invalid formula, predictor, response or zero max_depth.
    /// @throws std::runtime_error If no complete training rows remain.
    /// @throws std::bad_alloc If memory for fitting cannot be allocated.
    /// @par Example
    /// @code
    /// const auto iris = dm::datasets::iris();
    /// const dm::stats::DecisionTreeRegressor model(iris, "Petal.Length ~ Petal.Width", {.max_depth = 1});
    /// const auto predictions = model.predict(iris);
    /// std::println("{} {}", predictions.size(), model.node_count()); // 150 3
    /// @endcode
    DecisionTreeRegressor(const dstruct::DataFrame& data, const std::string& formula,
                          DecisionTreeRegressorOptions options = {});

    /// @brief Fits the same model from a formula object, in R's `(formula, data)` argument order.
    ///
    /// Same as the `(data, formula, ...)` constructor; a string literal or std::string
    /// converts to Formula implicitly, so `DecisionTreeRegressor("y ~ x", data)` also works.
    /// @param formula  Model formula, e.g. `dm::formula("y ~ x1 + x2")`.
    /// @param data  Data frame holding every column the formula names.
    /// @param options  Same as in the `(data, formula, ...)` constructor.
    /// @throws std::invalid_argument  As the `(data, formula, ...)` constructor.
    /// @par Example
    /// See the `(data, formula, ...)` constructor.
    DecisionTreeRegressor(const Formula& formula, const dstruct::DataFrame& data, DecisionTreeRegressorOptions options = {})
        : DecisionTreeRegressor(data, formula.text(), std::move(options)) {}

    /// @brief Borrows the original model formula text.
    /// @return Formula as passed to the constructor.
    [[nodiscard]] const std::string& formula_text() const { return formula_.text(); }

    /// @brief Borrows the resolved predictor labels.
    /// @return Labels in split feature order.
    [[nodiscard]] const std::vector<std::string>& predictor_names() const { return predictor_names_; }

    /// @brief Counts the rows used during fitting.
    /// @return Number of complete training rows.
    [[nodiscard]] std::size_t observations() const { return observations_; }

    /// @brief Counts the fitted tree's internal nodes and leaves.
    /// @return Number of nodes, or zero after a move.
    [[nodiscard]] std::size_t node_count() const;

    /// @brief Counts the terminal prediction nodes.
    /// @return Number of leaves, or zero after a move.
    [[nodiscard]] std::size_t leaf_count() const;

    /// @brief Finds the deepest fitted leaf.
    /// @return Maximum depth below the root, zero for an unsplit tree.
    [[nodiscard]] std::size_t depth() const;

    /// @brief Sums weighted squared-error reductions by split predictor.
    /// @return Importances in predictor_names() order, normalized to sum to one if positive.
    /// @throws std::bad_alloc If memory for the result cannot be allocated.
    /// @par Example
    /// See plot_feature_importance().
    /// @see plot_feature_importance()
    [[nodiscard]] std::vector<double> feature_importance() const;
    /// @brief Draws feature_importance() as sorted horizontal bars (stats::plot_feature_importance()).
    /// @param top Show at most this many predictors (0 shows all).
    /// @return The plot.
    /// @par Example
    /// See plot_diagnostics().
    /// @see stats::plot_feature_importance()
    [[nodiscard]] graphics::RPlot plot_feature_importance(std::size_t top = 0) const;

    /// @brief The uniform name for plot_feature_importance(): the same figure with the same argument.
    /// @param top Draw only the @p top most important predictors; 0 draws all.
    /// @return The importance bar chart.
    /// @par Example
    /// See plot_feature_importance().
    /// @see plot_feature_importance()
    [[nodiscard]] graphics::RPlot plot_importance(std::size_t top = 0) const { return plot_feature_importance(top); }

    /// @brief Borrows the predictions on the complete training rows.
    /// @return Predictions in complete-row order.
    [[nodiscard]] const std::vector<double>& fitted_values() const { return fitted_values_; }
    /// @brief Computes the coefficient of determination on the fitted rows.
    /// @return One minus relative squared error, or one for a constant response.
    /// @par Example
    /// See the DecisionTreeRegressor constructor.
    [[nodiscard]] double r_squared() const;

    /// @brief Computes root mean squared training error.
    /// @return Training error in response units.
    /// @par Example
    /// See the DecisionTreeRegressor constructor.
    [[nodiscard]] double rmse() const;

    /// @brief Formats the call, tree, feature importance, and training diagnostics.
    /// @return Formatted model summary.
    /// @throws std::bad_alloc If the summary cannot be allocated.
    /// @par Example
    /// See the DecisionTreeRegressor constructor and call `model.summary()`.
    [[nodiscard]] std::string summary() const;

    /// @brief Writes summary() to a stream supplied by the caller.
    /// @param os Destination stream.
    /// @throws std::ios_base::failure If writing fails and stream exceptions are enabled.
    /// @throws std::bad_alloc If the summary cannot be allocated.
    /// @par Example
    /// See summary() and call `model.print_summary(std::cout)`.
    void print_summary(std::ostream& os) const;

    /// @brief Writes summary() to standard output.
    /// @throws std::ios_base::failure If writing fails and stream exceptions are enabled.
    /// @throws std::bad_alloc If the summary cannot be allocated.
    /// @par Example
    /// See print_summary(std::ostream&).
    void print_summary() const;

    /// @brief Predicts the fitted leaf mean for each row of @p newdata.
    /// @param newdata Frame with the training predictors. Missing rows receive NaN.
    /// @return Predictions in original row order.
    /// @throws std::invalid_argument For a missing predictor or an unseen categorical level.
    /// @throws std::runtime_error If no complete rows remain.
    /// @throws std::bad_alloc If memory for the resolved design or result cannot be allocated.
    /// @par Example
    /// See the DecisionTreeRegressor constructor.
    /// @see apply()
    [[nodiscard]] std::vector<double> predict(const dstruct::DataFrame& newdata) const;
    /// @brief The leaf each row of @p newdata reaches, as an index into tree_nodes().
    ///
    /// Rows with a null predictor get `std::numeric_limits<std::size_t>::max()`.
    /// @param newdata Frame with the predictor columns.
    /// @return One leaf index per row.
    /// @throws std::invalid_argument For a missing predictor or an unseen categorical level.
    /// @throws std::runtime_error If no complete rows remain.
    /// @throws std::bad_alloc If memory for the resolved design or result cannot be allocated.
    /// @par Example
    /// @code
    /// const dm::stats::DecisionTreeRegressor t(dm::datasets::airquality(), "Ozone ~ Temp", {.max_depth = 1});
    /// const auto leaf = t.apply(dm::datasets::airquality().take_rows({0}));
    /// std::println("{}", t.tree_nodes()[leaf[0]].leaf); // true
    /// @endcode
    /// @see tree_nodes(), RandomForestRegressor::predict_quantiles()
    [[nodiscard]] std::vector<std::size_t> apply(const dstruct::DataFrame& newdata) const;

    /// @brief Fitted values against the training responses with the identity line, R² and RMSE.
    /// @return The plot (see stats::plot_predicted_vs_actual()).
    /// @par Example
    /// See plot_diagnostics().
    /// @see stats::plot_predicted_vs_actual()
    [[nodiscard]] graphics::RPlot plot_predicted_vs_actual() const;
    /// @brief Training residuals against the fitted values with a lowess smooth and a zero line.
    /// @return The plot (see stats::plot_residuals_vs_fitted()).
    /// @par Example
    /// See the DecisionTreeRegressor constructor and call `model.plot_residuals_vs_fitted()`.
    /// @see stats::plot_residuals_vs_fitted()
    [[nodiscard]] graphics::RPlot plot_residuals_vs_fitted() const;

    /// @brief The uniform name for plot_residuals_vs_fitted(): the same figure.
    /// @return Residuals against fitted values.
    /// @par Example
    /// See plot_residuals_vs_fitted().
    /// @see plot_residuals_vs_fitted()
    [[nodiscard]] graphics::RPlot plot_residuals() const { return plot_residuals_vs_fitted(); }

    /// @brief The standard diagnostic panel: residuals against fitted values, predicted against actual and predictor importance.
    /// @return A layout of those figures (see graphics::diagnostic_panels()).
    /// @par Example
    /// See plot_residuals_vs_fitted(); `model.plot_diagnostics().save("diagnostics.svg")` draws all panels.
    /// @see plot_residuals_vs_fitted(), plot_predicted_vs_actual(), plot_feature_importance()
    [[nodiscard]] graphics::RLayout plot_diagnostics() const;

    /// @brief The fitted tree as model-independent nodes, in the model's own node order.
    ///
    /// Feature indices refer to predictor_names(); for a regressor, `value` is the leaf or node mean and `impurity` its mean squared error.
    /// @return The nodes; node 0 is the root.
    /// @par Example
    /// @code
    /// const dm::stats::DecisionTreeRegressor t(dm::datasets::airquality(), "Ozone ~ Temp", {.max_depth = 1});
    /// std::println("{} {}", t.tree_nodes().size(), t.tree_nodes()[0].threshold); // 3 82.5
    /// @endcode
    /// @see plot_tree(), plot_tree_partition()
    [[nodiscard]] std::vector<BinaryTreeNode> tree_nodes() const;

    /// @brief Draw the fitted regression tree: the decision at each node and the prediction at each leaf.
    /// Each internal node names its split predictor, and its two branches carry the
    /// decision (left "≤ threshold", right "> threshold"). Each leaf shows its
    /// prediction (the mean response of its training rows), and every node shows its
    /// training count and the mean squared error of its rows; internal nodes also
    /// show their mean. Node shading runs from light (the smallest leaf
    /// mean) to dark (the largest), so leaves with high predictions stand out. The
    /// model is unchanged; the returned diagram owns its labels.
    /// @param max_nodes Refuse trees with more nodes (0 disables the cap).
    /// @return Editable diagram, with the root at the top.
    /// @throws std::length_error If the fitted tree exceeds a nonzero cap.
    /// @throws std::logic_error If no fitted nodes remain, for example after moving the model.
    /// @par Example
    /// @code
    /// const dm::stats::DecisionTreeRegressor tree(dm::datasets::iris(), "Petal.Length ~ Petal.Width",
    ///                                             {.max_depth = 1});
    /// std::print("{}\n", tree.plot_tree().to_svg().find("n = 150") != std::string::npos); // true
    /// @endcode
    /// @see graphics::tree_diagram(), plot_predicted_vs_actual()
    [[nodiscard]] graphics::Diagram plot_tree(std::size_t max_nodes = 255) const;

 private:
    friend class GBMRegressor; ///< Builds a wrapper for each native residual tree.
    friend class RandomForestRegressor; ///< Wraps fitted trees with their bag-specific designs.

    /// @brief Wraps an already fitted tree while retaining formula-based prediction and presentation.
    /// @param formula The tree's formula.
    /// @param design Resolved predictor layout for the tree.
    /// @param options Options used to grow the tree.
    /// @param tree Shared ownership of the fitted tree, possibly via the owning ensemble.
    DecisionTreeRegressor(const Formula& formula, const DesignInfo& design, DecisionTreeRegressorOptions options,
                          std::shared_ptr<const datamunge_stats_DecisionTreeRegressor> tree);

    /// @brief Copies the native training results used by reference-returning accessors and plots.
    void cache_training_results();

    /// @brief Resolves the formula and fits the owned native tree.
    /// @param data Training frame.
    /// @param options Growth controls.
    void fit(const dstruct::DataFrame& data, DecisionTreeRegressorOptions options);

    /// @brief Streams a node and its descendants in left-first order.
    /// @param os Destination stream.
    /// @param node_index Root index of this subtree.
    /// @param indent Indentation level.
    void dump_node(std::ostream& os, std::size_t node_index, std::size_t indent) const;

    Formula formula_;                         ///< Parsed formula with original display text.
    DesignInfo design_;                       ///< Resolved predictor layout and categorical levels.
    DecisionTreeRegressorOptions options_;    ///< Growth controls shown in model summaries.
    std::shared_ptr<const datamunge_stats_DecisionTreeRegressor> model_; ///< Immutable native fit shared by copies.
    std::vector<std::string> predictor_names_;///< Expanded predictor names in design order.
    std::vector<double> fitted_values_;       ///< Predictions backing the reference-returning accessor.
    std::vector<double> training_y_;          ///< Responses used by the C++ regression plot interface.
    std::size_t observations_{0};            ///< Number of complete training rows.
};

} // namespace datamunge::stats
