#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/detail/xgboost_tree.hpp>
#include <datamunge/stats/formula.hpp>

#include <cstddef>
#include <map>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace datamunge::stats {

struct XGBoostRegressorOptions {
    std::size_t   n_trees{100};
    double        learning_rate{0.3}; // XGBoost's default eta -- higher than plain GBM's, since regularization
                                       // (rather than shrinkage alone) controls overfitting
    std::size_t   max_depth{6};       // XGBoost's default -- deeper than GBM's, for the same reason
    double        lambda{1.0};        // L2 regularization on leaf weights (XGBoost default)
    double        alpha{0.0};         // L1 regularization on leaf weights (XGBoost default)
    double        gamma{0.0};         // minimum gain required to keep a split (XGBoost default)
    double        min_child_weight{1.0};
    std::size_t   min_samples_leaf{1};
    double        subsample{1.0};
    double        colsample_bytree{1.0};
    std::uint64_t seed{42};
    /// Monotone constraints by predictor name: +1 non-decreasing, -1 non-increasing (others free).
    std::map<std::string, int> monotone_constraints;
    /// Groups of predictor names allowed to interact (empty: no constraint); see detail::XGBoostTreeOptions.
    std::vector<std::vector<std::string>> interaction_constraints;
};

// XGBoost-style regularized gradient boosting regressor: a sequence of
// trees, each grown by maximizing a second-order (gradient + Hessian)
// regularized gain rather than plain variance reduction, and each leaf set
// to its Newton step rather than a simple mean -- see
// datamunge::stats::detail::XGBoostTree for the exact objective. For
// squared-error loss the Hessian is uniformly 1, so with lambda = alpha =
// gamma = 0 this reduces to (and can be validated against) plain gradient
// boosting. Same formula + DataFrame constructor style as the other stats
// classes:
//
//   XGBoostRegressor model(iris, "Petal.Length ~ Sepal.Length + Sepal.Width");
//   model.print_summary();
//   auto preds = model.predict(newdata);
//
// As with GBMRegressor, fitted_values()/r_squared()/rmse() are ordinary
// (in-sample) training metrics; use training_deviance() to see the fit
// evolve round by round.
class XGBoostRegressor {
 public:
    XGBoostRegressor(const dstruct::DataFrame& data, const std::string& formula,
                     XGBoostRegressorOptions options = {});

    /// @brief Fits the same model from a formula object, in R's `(formula, data)` argument order.
    ///
    /// Same as the `(data, formula, ...)` constructor; a string literal or std::string
    /// converts to Formula implicitly, so `XGBoostRegressor("y ~ x", data)` also works.
    /// @param formula  Model formula, e.g. `dm::formula("y ~ x1 + x2")`.
    /// @param data  Data frame holding every column the formula names.
    /// @param options  Same as in the `(data, formula, ...)` constructor.
    /// @throws std::invalid_argument  As the `(data, formula, ...)` constructor.
    XGBoostRegressor(const Formula& formula, const dstruct::DataFrame& data, XGBoostRegressorOptions options = {})
        : XGBoostRegressor(data, formula.text(), std::move(options)) {}

    [[nodiscard]] const std::string&              formula_text() const { return formula_.text(); }
    [[nodiscard]] const std::vector<std::string>& predictor_names() const { return predictor_names_; }
    [[nodiscard]] std::size_t                     observations() const { return observations_; }
    [[nodiscard]] std::size_t                     n_trees() const { return trees_.size(); }
    /// @brief The tree of one boosting round as model-independent nodes.
    ///
    /// Leaf `value`s are the round's leaf weights (before the learning rate is applied) and
    /// internal nodes carry their split gain in `impurity`; sample counts are not recorded.
    /// @param round Round index, below n_trees().
    /// @return The nodes; node 0 is the root.
    /// @throws std::out_of_range For a round out of range.
    /// @par Example
    /// @code
    /// const dm::stats::XGBoostRegressor m(dm::datasets::mtcars(), "mpg ~ wt + hp", {.n_trees = 3, .max_depth = 2});
    /// std::println("{}", m.tree_nodes(0)[0].leaf); // false
    /// @endcode
    /// @see stats::plot_tree_nodes()
    [[nodiscard]] std::vector<BinaryTreeNode> tree_nodes(std::size_t round) const { return trees_.at(round).tree_nodes(); }

    // Gain-based importance summed across all trees, normalized to sum to 1.
    [[nodiscard]] std::vector<double> feature_importance() const;
    /// @brief XGBoost's importance types per predictor: `total_gain` (summed split gain), `gain`
    /// (mean gain per split, XGBoost's default "gain"), `cover` (mean hessian sum of the rows at its
    /// splits) and `splits` (split count, XGBoost's "weight"). Unsplit predictors get zeros.
    /// @return Columns `predictor`, `total_gain`, `gain`, `cover`, `splits`, one row per predictor.
    /// @par Example
    /// @code
    /// const dm::stats::XGBoostRegressor m(dm::datasets::mtcars(), "mpg ~ wt + hp", {.n_trees = 5, .max_depth = 2});
    /// std::println("{}", m.importance_table().ncols()); // 5
    /// @endcode
    /// @see feature_importance(), stats::plot_importance_comparison()
    [[nodiscard]] dstruct::DataFrame importance_table() const;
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

    [[nodiscard]] const std::vector<double>& fitted_values() const { return fitted_; }
    [[nodiscard]] double                     r_squared() const;
    [[nodiscard]] double                     rmse() const;
    [[nodiscard]] const std::vector<double>& training_deviance() const { return training_deviance_; }

    [[nodiscard]] std::string summary() const;
    void                      print_summary(std::ostream& os) const;
    void                      print_summary() const;

    [[nodiscard]] std::vector<double> predict(const dstruct::DataFrame& newdata) const;
    /// @brief Predictions of the ensemble truncated after each requested number of rounds, in one pass.
    ///
    /// Round count 0 gives the initial constant; n_trees() gives predict().
    /// @param newdata Frame with the predictor columns.
    /// @param rounds Round counts, each at most n_trees(), in any order.
    /// @return Predictions, [stage][row], in the order of @p rounds (NaN for rows with a null predictor).
    /// @throws std::invalid_argument For a round count above n_trees().
    /// @par Example
    /// @code
    /// const dm::stats::XGBoostRegressor m(dm::datasets::mtcars(), "mpg ~ wt", {.n_trees = 20, .max_depth = 1});
    /// const auto s = m.staged_predict(dm::datasets::mtcars(), {0, 20});
    /// std::println("{}", s[1] == m.predict(dm::datasets::mtcars())); // true
    /// @endcode
    /// @see stats::plot_staged_fit()
    [[nodiscard]] std::vector<std::vector<double>> staged_predict(const dstruct::DataFrame& newdata,
                                                                  const std::vector<std::size_t>& rounds) const;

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

    /// @brief The standard diagnostic panel: residuals against fitted values, predicted against actual, predictor importance and the training loss by round.
    /// @return A layout of those figures (see graphics::diagnostic_panels()).
    /// @par Example
    /// See plot_residuals_vs_fitted(); `model.plot_diagnostics().save("diagnostics.svg")` draws all panels.
    /// @see plot_residuals_vs_fitted(), plot_predicted_vs_actual(), plot_feature_importance(), plot_training_deviance()
    [[nodiscard]] graphics::RLayout plot_diagnostics() const;
    [[nodiscard]] graphics::RPlot plot_training_deviance() const;

 private:
    void fit(const dstruct::DataFrame& data);

    Formula                  formula_;
    DesignInfo               design_;
    XGBoostRegressorOptions  options_;

    std::vector<std::string>            predictor_names_;
    std::vector<detail::XGBoostTree>    trees_;
    double                               base_score_{0.0};

    std::vector<double> training_y_;
    std::vector<double> fitted_;
    std::vector<double> training_deviance_;
    std::size_t          observations_{0};
};

} // namespace datamunge::stats
