#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/random/random.hpp>
#include <datamunge/stats/formula.hpp>
#include <datamunge/stats/tree_structure.hpp>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace datamunge::stats {

struct DecisionTreeRegressorOptions {
    std::size_t max_depth{5};
    std::size_t min_samples_split{2};
    std::size_t min_samples_leaf{1};
    double      min_impurity_decrease{0.0}; // required SSE reduction to accept a split
    // 0 = consider every predictor at each split (ordinary CART). When
    // nonzero, each split considers a random subset of this many predictors
    // (drawn fresh per node, seeded by random_seed) — this is the mechanism
    // RandomForestRegressor uses to decorrelate its trees.
    std::size_t   max_features{0};
    std::uint64_t random_seed{0};
};

// CART-style binary decision tree regressor, fit from a DataFrame and an
// R-style formula whose left-hand side is a numeric column:
//
//   DecisionTreeRegressor model(iris, "Petal.Length ~ Sepal.Length + Sepal.Width");
//   model.print_summary();
//   auto preds = model.predict(newdata);
//
// Recursively splits on a single predictor and threshold at each node,
// choosing the split that most reduces sum-of-squared-error; each leaf
// predicts the mean of its training targets. As with LM, any intercept
// term in the formula would normally apply, but it is never meaningful for
// a tree so it is always suppressed. Rows with a null predictor or null
// response are dropped before fitting.
class DecisionTreeRegressor {
 public:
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
    DecisionTreeRegressor(const Formula& formula, const dstruct::DataFrame& data, DecisionTreeRegressorOptions options = {})
        : DecisionTreeRegressor(data, formula.text(), std::move(options)) {}

    [[nodiscard]] const std::string&              formula_text() const { return formula_.text(); }
    [[nodiscard]] const std::vector<std::string>& predictor_names() const { return predictor_names_; }
    [[nodiscard]] std::size_t                     observations() const { return observations_; }

    [[nodiscard]] std::size_t node_count() const { return nodes_.size(); }
    [[nodiscard]] std::size_t leaf_count() const;
    [[nodiscard]] std::size_t depth() const;

    // SSE-decrease-based importance per predictor, normalized to sum to 1.
    [[nodiscard]] std::vector<double> feature_importance() const;
    /// @brief Draws feature_importance() as sorted horizontal bars (stats::plot_feature_importance()).
    /// @param top Show at most this many predictors (0 shows all).
    /// @return The plot.
    /// @see stats::plot_feature_importance()
    [[nodiscard]] graphics::RPlot plot_feature_importance(std::size_t top = 0) const;

    /// @brief The uniform name for plot_feature_importance(): the same figure with the same argument.
    /// @param top Draw only the @p top most important predictors; 0 draws all.
    /// @return The importance bar chart.
    /// @par Example
    /// See plot_feature_importance().
    /// @see plot_feature_importance()
    [[nodiscard]] graphics::RPlot plot_importance(std::size_t top = 0) const { return plot_feature_importance(top); }

    [[nodiscard]] const std::vector<double>& fitted_values() const { return fitted_values_; }
    [[nodiscard]] double                     r_squared() const;
    [[nodiscard]] double                     rmse() const;

    [[nodiscard]] std::string summary() const;
    void                      print_summary(std::ostream& os) const;
    void                      print_summary() const;

    [[nodiscard]] std::vector<double> predict(const dstruct::DataFrame& newdata) const;
    /// @brief The leaf each row of @p newdata reaches, as an index into tree_nodes().
    ///
    /// Rows with a null predictor get `std::numeric_limits<std::size_t>::max()`.
    /// @param newdata Frame with the predictor columns.
    /// @return One leaf index per row.
    /// @throws std::invalid_argument For a missing predictor or an unseen categorical level.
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
    /// @see stats::plot_predicted_vs_actual()
    [[nodiscard]] graphics::RPlot plot_predicted_vs_actual() const;
    /// @brief Training residuals against the fitted values with a lowess smooth and a zero line.
    /// @return The plot (see stats::plot_residuals_vs_fitted()).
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
    struct Node {
        bool        is_leaf{true};
        std::size_t feature_index{0};
        double      threshold{0.0};
        std::size_t left{0};
        std::size_t right{0};
        std::size_t depth{0};
        std::size_t n_samples{0};
        double      sse{0.0};
        double      mean_value{0.0};
    };

    void        fit(const dstruct::DataFrame& data, DecisionTreeRegressorOptions options);
    std::size_t build_node(const linalg::DenseMatrix<double>& X, const std::vector<double>& y,
                           std::vector<std::size_t> rows, std::size_t depth);
    std::size_t leaf_for(const std::vector<double>& x) const;
    void        dump_node(std::ostream& os, std::size_t node_index, std::size_t indent) const;
    std::vector<std::size_t> feature_candidates(std::size_t p);

    Formula                      formula_;
    DesignInfo                   design_;
    DecisionTreeRegressorOptions options_;
    random::SplitMix64           rng_{0};

    std::vector<std::string> predictor_names_;
    std::vector<Node>        nodes_;

    std::vector<double> fitted_values_;
    std::vector<double> training_y_;
    std::size_t          observations_{0};
};

} // namespace datamunge::stats
