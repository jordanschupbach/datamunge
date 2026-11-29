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

struct RandomForestRegressorOptions {
    std::size_t   n_trees{100};
    std::size_t   max_depth{10};
    std::size_t   min_samples_split{2};
    std::size_t   min_samples_leaf{1};
    // 0 = auto: floor(number of predictors / 3), at least 1 (the usual
    // regression default). Each tree considers this many randomly chosen
    // predictors at every split.
    std::size_t   max_features{0};
    bool          bootstrap{true};
    double        sample_fraction{1.0};
    std::uint64_t seed{42};
};

// Bagged ensemble of DecisionTreeRegressor trees, each fit on a bootstrap
// resample of the training rows and restricted to a random subset of
// predictors at every split. Same formula + DataFrame constructor style as
// the other stats classes:
//
//   RandomForestRegressor model(iris, "Petal.Length ~ Sepal.Length + Sepal.Width");
//   model.print_summary();
//   auto preds = model.predict(newdata);
//
// Predictions are the mean across trees. Out-of-bag rows give a built-in
// R-squared/RMSE estimate via oob_r_squared()/oob_rmse() without needing a
// held-out test set.
class RandomForestRegressor {
 public:
    RandomForestRegressor(const dstruct::DataFrame& data, const std::string& formula,
                          RandomForestRegressorOptions options = {});

    /// @brief Fits the same model from a formula object, in R's `(formula, data)` argument order.
    ///
    /// Same as the `(data, formula, ...)` constructor; a string literal or std::string
    /// converts to Formula implicitly, so `RandomForestRegressor("y ~ x", data)` also works.
    /// @param formula  Model formula, e.g. `dm::formula("y ~ x1 + x2")`.
    /// @param data  Data frame holding every column the formula names.
    /// @param options  Same as in the `(data, formula, ...)` constructor.
    /// @throws std::invalid_argument  As the `(data, formula, ...)` constructor.
    RandomForestRegressor(const Formula& formula, const dstruct::DataFrame& data, RandomForestRegressorOptions options = {})
        : RandomForestRegressor(data, formula.text(), std::move(options)) {}

    [[nodiscard]] const std::string&              formula_text() const { return formula_.text(); }
    [[nodiscard]] const std::vector<std::string>& predictor_names() const { return predictor_names_; }
    [[nodiscard]] std::size_t                     observations() const { return observations_; }
    [[nodiscard]] std::size_t                     n_trees() const { return trees_.size(); }
    /// @brief One tree of the forest, grown on its bootstrap sample.
    /// @param t Tree index, below n_trees().
    /// @return The tree.
    /// @throws std::out_of_range For an index out of range.
    /// @par Example
    /// @code
    /// const dm::stats::RandomForestRegressor f(dm::datasets::mtcars(), "mpg ~ wt + hp", {.n_trees = 3});
    /// std::println("{}", f.tree(2).node_count() > 1); // true
    /// @endcode
    /// @see DecisionTreeRegressor::tree_nodes()
    [[nodiscard]] const DecisionTreeRegressor& tree(std::size_t t) const { return trees_.at(t); }
    [[nodiscard]] std::size_t                     max_features_used() const { return max_features_used_; }

    // Per-tree SSE-decrease importance, averaged across trees and
    // normalized to sum to 1.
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
    [[nodiscard]] double                     oob_r_squared() const { return oob_r_squared_; }
    [[nodiscard]] double                     oob_rmse() const { return oob_rmse_; }
    /// @brief Out-of-bag RMSE of the first \f$t\f$ trees, for \f$t=1,\dots,B\f$, recorded during the fit.
    ///
    /// Element \f$t-1\f$ averages, for each row out of bag for at least one of the first \f$t\f$ trees, those
    /// trees' predictions, and takes the RMSE over such rows (NaN before any). The last element equals oob_rmse().
    /// @return The path, of length n_trees().
    /// @par Example
    /// @code
    /// const dm::stats::RandomForestRegressor f(dm::datasets::mtcars(), "mpg ~ wt + hp", {.n_trees = 40});
    /// std::println("{}", f.oob_rmse_path().back() == f.oob_rmse()); // true
    /// @endcode
    /// @see stats::plot_error_path()
    [[nodiscard]] const std::vector<double>& oob_rmse_path() const { return oob_rmse_path_; }

    [[nodiscard]] std::string summary() const;
    void                      print_summary(std::ostream& os) const;
    void                      print_summary() const;

    [[nodiscard]] std::vector<double> predict(const dstruct::DataFrame& newdata) const;

    /// @brief Every tree's prediction for every row; predict() is their row mean.
    ///
    /// The spread of these values measures how much the fitted mean depends on the bootstrap
    /// sample, not the spread of a new response: intervals from it are too narrow for prediction.
    /// @param newdata Frame with the predictor columns.
    /// @return Predictions, [row][tree] (NaN for a row with a null predictor).
    /// @par Example
    /// @code
    /// const dm::stats::RandomForestRegressor f(dm::datasets::mtcars(), "mpg ~ wt + hp", {.n_trees = 10});
    /// std::println("{}", f.tree_predictions(dm::datasets::mtcars().take_rows({0}))[0].size()); // 10
    /// @endcode
    /// @see predict_quantiles()
    [[nodiscard]] std::vector<std::vector<double>> tree_predictions(const dstruct::DataFrame& newdata) const;

    /// @brief Quantile regression forest (Meinshausen 2006): conditional quantiles of the response.
    ///
    /// Each training row \f$i\f$ gets weight \f$w_i(x)=B^{-1}\sum_b 1\{i\in L_b(x)\}/|L_b(x)|\f$,
    /// where \f$L_b(x)\f$ is the set of training rows that fall in the same leaf of tree \f$b\f$ as
    /// \f$x\f$. The weighted empirical distribution of the training responses estimates
    /// \f$F(y\mid x)\f$, and quantile \f$\tau\f$ is its smallest response with cumulative weight at
    /// least \f$\tau\f$. All training rows count, in bag or not, as in Meinshausen's construction.
    /// @param newdata Frame with the predictor columns.
    /// @param probabilities Probabilities in [0, 1].
    /// @return Quantiles, [row][probability] (NaN for a row with a null predictor).
    /// @throws std::invalid_argument For a probability outside [0, 1].
    /// @par Example
    /// @code
    /// const dm::stats::RandomForestRegressor f(dm::datasets::mtcars(), "mpg ~ wt + hp", {.n_trees = 50});
    /// const auto q = f.predict_quantiles(dm::datasets::mtcars().take_rows({0}), {0.05, 0.95});
    /// std::println("{}", q[0][0] < q[0][1]); // true
    /// @endcode
    /// @par References
    /// Meinshausen, N. (2006). Quantile regression forests. Journal of Machine Learning Research, 7, 983–999.
    /// @see tree_predictions(), stats::plot_prediction_intervals()
    [[nodiscard]] std::vector<std::vector<double>> predict_quantiles(const dstruct::DataFrame& newdata,
                                                                     const std::vector<double>& probabilities) const;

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

 private:
    void fit(const dstruct::DataFrame& data, RandomForestRegressorOptions options);

    Formula    formula_;
    DesignInfo design_;
    RandomForestRegressorOptions options_;
    std::size_t max_features_used_{0};

    std::vector<DecisionTreeRegressor> trees_;
    std::vector<std::vector<bool>>     in_bag_;
    std::vector<std::vector<std::size_t>> training_leaves_; ///< [tree][training row] leaf index.

    std::vector<std::string> predictor_names_;
    std::vector<double>      training_y_;
    std::vector<double>      fitted_values_;
    double                    oob_r_squared_{0.0};
    double                    oob_rmse_{0.0};
    std::vector<double>       oob_rmse_path_;
    std::size_t               observations_{0};
};

} // namespace datamunge::stats
