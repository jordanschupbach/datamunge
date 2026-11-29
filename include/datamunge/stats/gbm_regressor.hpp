#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/random/random.hpp>
#include <datamunge/stats/decision_tree_regressor.hpp>
#include <datamunge/stats/formula.hpp>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace datamunge::stats {

struct GBMRegressorOptions {
    std::size_t   n_trees{100};
    double        learning_rate{0.1};
    std::size_t   max_depth{3}; // shallow "weak learner" trees, unlike RandomForest's deeper defaults
    std::size_t   min_samples_split{2};
    std::size_t   min_samples_leaf{1};
    // Fraction of training rows drawn (without replacement) to fit each
    // tree -- "stochastic gradient boosting" (Friedman 2002). 1.0 uses
    // every row for every tree.
    double        subsample{1.0};
    std::uint64_t seed{42};
};

// Gradient boosting regressor: a sequence of shallow regression trees, each
// fit to the residuals of the current ensemble (functional gradient descent
// on squared error), using the same formula + DataFrame constructor style
// as the other stats classes:
//
//   GBMRegressor model(iris, "Petal.Length ~ Sepal.Length + Sepal.Width");
//   model.print_summary();
//   auto preds = model.predict(newdata);
//
// Unlike RandomForest, there is no natural out-of-bag estimate here, so
// fitted_values()/r_squared()/rmse() are ordinary (in-sample) training
// metrics; use training_deviance() to see how they evolved round by round
// and judge over/underfitting from the shape of that curve.
class GBMRegressor {
 public:
    GBMRegressor(const dstruct::DataFrame& data, const std::string& formula, GBMRegressorOptions options = {});

    /// @brief Fits the same model from a formula object, in R's `(formula, data)` argument order.
    ///
    /// Same as the `(data, formula, ...)` constructor; a string literal or std::string
    /// converts to Formula implicitly, so `GBMRegressor("y ~ x", data)` also works.
    /// @param formula  Model formula, e.g. `dm::formula("y ~ x1 + x2")`.
    /// @param data  Data frame holding every column the formula names.
    /// @param options  Same as in the `(data, formula, ...)` constructor.
    /// @throws std::invalid_argument  As the `(data, formula, ...)` constructor.
    GBMRegressor(const Formula& formula, const dstruct::DataFrame& data, GBMRegressorOptions options = {})
        : GBMRegressor(data, formula.text(), std::move(options)) {}

    [[nodiscard]] const std::string&              formula_text() const { return formula_.text(); }
    [[nodiscard]] const std::vector<std::string>& predictor_names() const { return predictor_names_; }
    [[nodiscard]] std::size_t                     observations() const { return observations_; }
    [[nodiscard]] std::size_t                     n_trees() const { return trees_.size(); }
    /// @brief The residual tree fitted in one boosting round (its leaf means are added to the
    /// prediction after scaling by the learning rate).
    ///
    /// The tree's own predictors are named x0, x1, ... in predictor_names() order, so call
    /// its tree_nodes() (whose feature indices follow predictor_names()) rather than its predict().
    /// @param round Round index, below n_trees().
    /// @return The tree.
    /// @throws std::out_of_range For a round out of range.
    /// @par Example
    /// @code
    /// const dm::stats::GBMRegressor m(dm::datasets::mtcars(), "mpg ~ wt + hp", {.n_trees = 3, .max_depth = 2});
    /// std::println("{}", m.tree(0).leaf_count() <= 4); // true
    /// @endcode
    /// @see DecisionTreeRegressor::tree_nodes()
    [[nodiscard]] const DecisionTreeRegressor& tree(std::size_t round) const { return trees_.at(round); }

    // SSE-decrease importance averaged across all trees, normalized to sum to 1.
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

    [[nodiscard]] const std::vector<double>& fitted_values() const { return fitted_; }
    [[nodiscard]] double                     r_squared() const;
    [[nodiscard]] double                     rmse() const;
    // Mean squared error on the training set after each boosting round (length n_trees()).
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
    /// const dm::stats::GBMRegressor m(dm::datasets::mtcars(), "mpg ~ wt", {.n_trees = 20, .max_depth = 1});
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

    /// @brief The standard diagnostic panel: residuals against fitted values, predicted against actual, predictor importance and the training deviance by stage.
    /// @return A layout of those figures (see graphics::diagnostic_panels()).
    /// @par Example
    /// See plot_residuals_vs_fitted(); `model.plot_diagnostics().save("diagnostics.svg")` draws all panels.
    /// @see plot_residuals_vs_fitted(), plot_predicted_vs_actual(), plot_feature_importance(), plot_training_deviance()
    [[nodiscard]] graphics::RLayout plot_diagnostics() const;
    [[nodiscard]] graphics::RPlot plot_training_deviance() const;

 private:
    void fit(const dstruct::DataFrame& data);

    Formula              formula_;
    DesignInfo           design_;
    GBMRegressorOptions  options_;

    std::vector<std::string>            predictor_names_;
    std::vector<DecisionTreeRegressor>  trees_;
    double                               initial_prediction_{0.0};

    std::vector<double> training_y_;
    std::vector<double> fitted_;
    std::vector<double> training_deviance_;
    std::size_t          observations_{0};
};

} // namespace datamunge::stats
