/// @file random_forest_regressor.hpp
/// @brief Formula and DataFrame interface for native regression forests.
#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/random/random.hpp>
#include <datamunge/stats/decision_tree_regressor.hpp>
#include <datamunge/stats/formula.hpp>
#include <datamunge/stats/random_forest_regressor.h>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Controls the forest's training bags and split candidates.
/// @par Example
/// See the RandomForestRegressor constructor.
struct RandomForestRegressorOptions {
    std::size_t n_trees{100};           ///< Positive number of trees.
    std::size_t max_depth{10};          ///< Maximum depth per tree.
    std::size_t min_samples_split{2};   ///< Minimum node size to attempt a split.
    std::size_t min_samples_leaf{1};    ///< Minimum rows in either child.
    std::size_t max_features{0};        ///< Candidates per split, zero for floor(p/3) with a minimum of one.
    bool bootstrap{true};              ///< Draw rows with replacement when true.
    double sample_fraction{1.0};       ///< Positive number of draws as a fraction of the training rows.
    std::uint64_t seed{42};             ///< Seed for bagging and split candidates.
};

/// @brief Fits a bagged ensemble of least-squares decision trees (R's randomForest).
///
/// Each split samples candidate predictors. Prediction averages the available
/// tree outputs, and out-of-bag diagnostics use the trees that omitted each
/// training row. Formula terms such as splines are resolved within each bag.
/// @par Example
/// See the RandomForestRegressor constructor.
/// @par References
/// - L. Breiman (2001), Random Forests, Machine Learning 45, 5–32.
class RandomForestRegressor {
 public:
    /// @brief Fits a forest to the complete training rows.
    /// @param data Training frame.
    /// @param formula Formula with a numeric response.
    /// @param options Bagging and split controls, with 100 trees by default.
    /// @throws std::invalid_argument For invalid controls or a formula that cannot resolve a bag.
    /// @throws std::runtime_error If the design has no complete rows.
    /// @throws std::length_error If fitting dimensions exceed the available representation.
    /// @throws std::bad_alloc If fitting workspace cannot be allocated.
    /// @par Example
    /// @code
    /// const auto cars = dm::datasets::mtcars();
    /// const dm::stats::RandomForestRegressor forest(cars, "mpg ~ wt + hp", {.n_trees = 10});
    /// std::println("{} {}", forest.n_trees(), forest.predict(cars).size()); // 10 32
    /// @endcode
    RandomForestRegressor(const dstruct::DataFrame& data, const std::string& formula,
                          RandomForestRegressorOptions options = {});

    /// @brief Fits the same model from a formula object, in R's `(formula, data)` argument order.
    ///
    /// Same as the `(data, formula, ...)` constructor; a string literal or std::string
    /// converts to Formula implicitly, so `RandomForestRegressor("y ~ x", data)` also works.
    /// @param formula  Model formula, e.g. `dm::formula("y ~ x1 + x2")`.
    /// @param data  Data frame holding every column the formula names.
    /// @param options  Same as in the `(data, formula, ...)` constructor.
    /// @throws std::invalid_argument As the `(data, formula, ...)` constructor.
    /// @par Example
    /// See the `(data, formula, ...)` constructor.
    RandomForestRegressor(const Formula& formula, const dstruct::DataFrame& data, RandomForestRegressorOptions options = {})
        : RandomForestRegressor(data, formula.text(), std::move(options)) {}

    /// @brief Borrows the formula text as supplied at construction.
    /// @return The original formula.
    [[nodiscard]] const std::string& formula_text() const { return formula_.text(); }

    /// @brief Borrows the full-design column labels.
    /// @return Predictor labels in the global design order.
    [[nodiscard]] const std::vector<std::string>& predictor_names() const { return predictor_names_; }

    /// @brief Counts the complete rows used for fitting.
    /// @return Number of complete training rows.
    [[nodiscard]] std::size_t observations() const { return observations_; }

    /// @brief Counts the fitted trees.
    /// @return Number of trees in the forest.
    [[nodiscard]] std::size_t n_trees() const { return trees_.size(); }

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
    /// @brief Reports the resolved maximum feature count per split.
    /// @return The feature limit after applying the default and design size cap.
    [[nodiscard]] std::size_t max_features_used() const { return max_features_used_; }

    /// @brief Averages per-tree squared-error reductions and normalizes positive totals.
    /// @return Feature importance in global predictor order.
    /// @throws std::bad_alloc If importance workspace cannot be allocated.
    /// @par Example
    /// See plot_diagnostics().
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

    /// @brief Borrows the ensemble predictions on complete training rows.
    /// @return Fitted values in complete-row order.
    [[nodiscard]] const std::vector<double>& fitted_values() const { return fitted_values_; }

    /// @brief Computes R squared on the complete training rows.
    /// @return One minus relative training squared error, or one for a constant response.
    /// @par Example
    /// See the RandomForestRegressor constructor.
    [[nodiscard]] double r_squared() const;

    /// @brief Computes root mean squared training error.
    /// @return Training error in response units.
    /// @par Example
    /// See the RandomForestRegressor constructor.
    [[nodiscard]] double rmse() const;

    /// @brief Reports R squared using out-of-bag predictions.
    /// @return Out-of-bag R squared, or NaN if no eligible response variance is available.
    [[nodiscard]] double oob_r_squared() const { return oob_r_squared_; }

    /// @brief Reports root mean squared error from out-of-bag predictions.
    /// @return Out-of-bag RMSE, or NaN if no out-of-bag predictions are available.
    [[nodiscard]] double oob_rmse() const { return oob_rmse_; }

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

    /// @brief Formats the fit controls, feature importance, and model diagnostics.
    /// @return Formatted model summary.
    /// @throws std::bad_alloc If the summary cannot be allocated.
    /// @par Example
    /// See the RandomForestRegressor constructor and call `forest.summary()`.
    [[nodiscard]] std::string summary() const;

    /// @brief Writes summary() to a stream supplied by the caller.
    /// @param os Destination stream.
    /// @throws std::ios_base::failure If writing fails and stream exceptions are enabled.
    /// @throws std::bad_alloc If the summary cannot be allocated.
    /// @par Example
    /// See summary() and call `forest.print_summary(std::cout)`.
    void print_summary(std::ostream& os) const;

    /// @brief Writes summary() to standard output.
    /// @throws std::ios_base::failure If writing fails and stream exceptions are enabled.
    /// @throws std::bad_alloc If the summary cannot be allocated.
    /// @par Example
    /// See print_summary(std::ostream&).
    void print_summary() const;

    /// @brief Predicts the mean of the available tree predictions for each row.
    /// @param newdata Frame with the predictor columns.
    /// @return Predictions in input order, with NaN for omitted rows.
    /// @throws std::invalid_argument If any predictor is missing or has an unseen category.
    /// @throws std::runtime_error If there are no complete prediction rows.
    /// @throws std::bad_alloc If prediction workspace cannot be allocated.
    /// @par Example
    /// See the RandomForestRegressor constructor.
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
    /// NaN responses sort after numeric responses in the weighted empirical distribution.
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
    /// @par Example
    /// See plot_diagnostics().
    /// @see stats::plot_predicted_vs_actual()
    [[nodiscard]] graphics::RPlot plot_predicted_vs_actual() const;
    /// @brief Training residuals against the fitted values with a lowess smooth and a zero line.
    /// @return The plot (see stats::plot_residuals_vs_fitted()).
    /// @par Example
    /// See plot_diagnostics().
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
    /// See the RandomForestRegressor constructor and call `forest.plot_diagnostics().save("diagnostics.svg")`.
    /// @see plot_residuals_vs_fitted(), plot_predicted_vs_actual(), plot_feature_importance()
    [[nodiscard]] graphics::RLayout plot_diagnostics() const;

 private:
    struct QueryContext; ///< Resolves row mappings for native query evaluation.

    /// @brief Resolves the formula and fits the owned native forest.
    /// @param data Training frame.
    /// @param options Fitting and sampling controls.
    void fit(const dstruct::DataFrame& data, RandomForestRegressorOptions options);

    Formula formula_;                        ///< Original formula.
    DesignInfo design_;                      ///< Global training design and categorical levels.
    RandomForestRegressorOptions options_;   ///< Displayed fit options.
    std::size_t max_features_used_{0};        ///< Effective feature limit for split sampling.
    std::shared_ptr<const datamunge_stats_RandomForestRegressor> model_; ///< Native forest shared by copies.
    std::vector<DecisionTreeRegressor> trees_;///< Wrappers for the exact fitted native trees.
    bool shared_design_{false};              ///< Whether all trees use the global numeric design.

    std::vector<std::string> predictor_names_; ///< Global predictor names in design order.
    std::vector<double> training_y_;           ///< Complete training responses used by plots.
    std::vector<double> fitted_values_;        ///< Cached reference-returning training predictions.
    double oob_r_squared_{0.0};                ///< Final out-of-bag R squared.
    double oob_rmse_{0.0};                     ///< Final out-of-bag RMSE.
    std::vector<double> oob_rmse_path_;        ///< Cached reference-returning cumulative out-of-bag RMSE.
    std::size_t observations_{0};             ///< Number of complete training rows.
};

} // namespace datamunge::stats
