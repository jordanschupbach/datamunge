/// @file gbm_regressor.hpp
/// @brief Formula and DataFrame adapter for native gradient-boosted regression.
#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/random/random.hpp>
#include <datamunge/stats/decision_tree_regressor.hpp>
#include <datamunge/stats/formula.hpp>
#include <datamunge/stats/gbm_regressor.h>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Controls squared-error tree boosting and optional stochastic subsampling.
/// @par Example
/// See the GBMRegressor constructor.
struct GBMRegressorOptions {
    std::size_t n_trees{100};           ///< Positive number of boosting rounds.
    double learning_rate{0.1};          ///< Multiplier applied to each residual tree.
    std::size_t max_depth{3};           ///< Maximum depth of an individual tree.
    std::size_t min_samples_split{2};   ///< Minimum sample count to try a split.
    std::size_t min_samples_leaf{1};    ///< Minimum sample count per child.
    double subsample{1.0};              ///< Row fraction in (0, 1]; 1 or NaN uses the full sample.
    std::uint64_t seed{42};             ///< Seed for sampling rows without replacement.
};

/// @brief Fits a gradient-boosted sequence of shallow least-squares regression trees (R's gbm).
///
/// Models resolve a numeric response and train on complete rows. Each tree fits
/// the preceding residuals and contributes its predictions scaled by learning_rate.
/// Training diagnostics reflect the fitted rows. Copies share the immutable fit.
/// @par Example
/// See the GBMRegressor constructor.
/// @par References
/// - J. H. Friedman (2001), Greedy Function Approximation: A Gradient Boosting Machine.
/// - J. H. Friedman (2002), Stochastic Gradient Boosting.
class GBMRegressor {
 public:
    /// @brief Fits the boosted ensemble to a numeric response in a frame.
    /// @param data Frame with the training response and predictors.
    /// @param formula R-style model formula, with at least one resolved predictor.
    /// @param options Boosting controls (100 depth-3 trees by default).
    /// @throws std::invalid_argument If the formula or fitting controls are invalid.
    /// @throws std::runtime_error If no complete training rows remain.
    /// @throws std::length_error If the fitting dimensions are too large.
    /// @throws std::bad_alloc If the model cannot allocate its workspace.
    /// @par Example
    /// @code
    /// const auto cars = dm::datasets::mtcars();
    /// const dm::stats::GBMRegressor model(cars, "mpg ~ wt", {.n_trees = 3});
    /// std::println("{} {}", model.n_trees(), model.predict(cars).size()); // 3 32
    /// @endcode
    GBMRegressor(const dstruct::DataFrame& data, const std::string& formula, GBMRegressorOptions options = {});

    /// @brief Fits the same model from a formula object, in R's `(formula, data)` argument order.
    ///
    /// Same as the `(data, formula, ...)` constructor; a string literal or std::string
    /// converts to Formula implicitly, so `GBMRegressor("y ~ x", data)` also works.
    /// @param formula  Model formula, e.g. `dm::formula("y ~ x1 + x2")`.
    /// @param data  Data frame holding every column the formula names.
    /// @param options  Same as in the `(data, formula, ...)` constructor.
    /// @throws std::invalid_argument As the `(data, formula, ...)` constructor.
    /// @par Example
    /// See the `(data, formula, ...)` constructor.
    GBMRegressor(const Formula& formula, const dstruct::DataFrame& data, GBMRegressorOptions options = {})
        : GBMRegressor(data, formula.text(), std::move(options)) {}

    /// @brief Borrows the original formula text.
    /// @return Text as passed at construction.
    [[nodiscard]] const std::string& formula_text() const { return formula_.text(); }

    /// @brief Borrows the expanded design labels.
    /// @return Predictor names in split-feature order.
    [[nodiscard]] const std::vector<std::string>& predictor_names() const { return predictor_names_; }

    /// @brief Counts the training rows used by the fit.
    /// @return Number of complete rows.
    [[nodiscard]] std::size_t observations() const { return observations_; }

    /// @brief Counts the fitted boosting rounds.
    /// @return Number of residual trees.
    [[nodiscard]] std::size_t n_trees() const { return trees_.size(); }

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

    /// @brief Averages each tree's normalized squared-error reduction by predictor.
    /// @return Importances in predictor order. Unsplit trees contribute zero.
    /// @throws std::bad_alloc If workspace or the result cannot be allocated.
    /// @par Example
    /// See plot_feature_importance().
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

    /// @brief Borrows the full-ensemble predictions on the fitting rows.
    /// @return Predictions in complete-row order.
    [[nodiscard]] const std::vector<double>& fitted_values() const { return fitted_; }

    /// @brief Computes the coefficient of determination on complete training rows.
    /// @return One minus relative squared error, or one for a constant response.
    /// @par Example
    /// See the GBMRegressor constructor.
    [[nodiscard]] double r_squared() const;

    /// @brief Computes the root mean squared training residual.
    /// @return Training error in response units.
    /// @par Example
    /// See the GBMRegressor constructor.
    [[nodiscard]] double rmse() const;

    /// @brief Borrows the training mean squared error after each round.
    /// @return One value per fitted tree in boosting order.
    [[nodiscard]] const std::vector<double>& training_deviance() const { return training_deviance_; }

    /// @brief Formats model controls, importance, and training diagnostics.
    /// @return Model summary text.
    /// @throws std::bad_alloc If formatting or computing importance fails to allocate.
    /// @par Example
    /// See the GBMRegressor constructor and call `model.summary()`.
    [[nodiscard]] std::string summary() const;

    /// @brief Writes the summary to a caller-supplied stream.
    /// @param os Destination stream.
    /// @throws std::ios_base::failure If output fails and stream exceptions are enabled.
    /// @throws std::bad_alloc If formatting or computing importance fails to allocate.
    /// @par Example
    /// See summary() and call `model.print_summary(std::cout)`.
    void print_summary(std::ostream& os) const;

    /// @brief Writes the summary to standard output.
    /// @throws std::ios_base::failure If output fails and stream exceptions are enabled.
    /// @throws std::bad_alloc If formatting or computing importance fails to allocate.
    /// @par Example
    /// See print_summary(std::ostream&).
    void print_summary() const;

    /// @brief Predicts from the entire ensemble.
    /// @param newdata Frame with the training predictors.
    /// @return Predictions in input order, with NaN for omitted rows.
    /// @throws std::invalid_argument If a predictor is missing or a category is unseen.
    /// @throws std::runtime_error If there are no complete predictor rows.
    /// @throws std::bad_alloc If the prediction workspace cannot be allocated.
    /// @par Example
    /// See the GBMRegressor constructor.
    [[nodiscard]] std::vector<double> predict(const dstruct::DataFrame& newdata) const;
    /// @brief Predictions of the ensemble truncated after each requested number of rounds, in one pass.
    ///
    /// Round count 0 gives the initial constant; n_trees() gives predict().
    /// @param newdata Frame with the predictor columns.
    /// @param rounds Round counts, each at most n_trees(), in any order.
    /// @return Predictions, [stage][row], in the order of @p rounds (NaN for rows with a null predictor).
    /// @throws std::invalid_argument For an invalid round count, missing predictor or unseen category.
    /// @throws std::runtime_error If there are no complete predictor rows.
    /// @throws std::length_error If the output shape is too large.
    /// @throws std::bad_alloc If the output or workspace cannot be allocated.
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

    /// @brief The standard diagnostic panel: residuals against fitted values, predicted against actual, predictor importance and the training deviance by stage.
    /// @return A layout of those figures (see graphics::diagnostic_panels()).
    /// @par Example
    /// See the GBMRegressor constructor and call `model.plot_diagnostics().save("diagnostics.svg")`.
    /// @see plot_residuals_vs_fitted(), plot_predicted_vs_actual(), plot_feature_importance(), plot_training_deviance()
    [[nodiscard]] graphics::RLayout plot_diagnostics() const;
    /// @brief Plots training mean squared error against one-based boosting rounds.
    /// @return The training-deviance plot.
    /// @par Example
    /// See plot_diagnostics().
    [[nodiscard]] graphics::RPlot plot_training_deviance() const;

 private:
    /// @brief Resolves the formula, fits the native model, and creates its tree wrappers.
    /// @param data Training frame.
    void fit(const dstruct::DataFrame& data);

    Formula formula_;                     ///< Parsed model formula and display text.
    DesignInfo design_;                   ///< Resolved design used for prediction.
    GBMRegressorOptions options_;         ///< Fitting options displayed in summaries.
    std::shared_ptr<const datamunge_stats_GBMRegressor> model_; ///< Immutable native fit shared by copies.
    std::vector<std::string> predictor_names_; ///< Expanded design columns in split order.
    std::vector<DecisionTreeRegressor> trees_;  ///< Full C++ APIs for borrowed native residual trees.
    double initial_prediction_{0.0};       ///< Constant baseline, retained across moves.
    std::vector<double> training_y_;       ///< Complete responses used by the C++ plot interface.
    std::vector<double> fitted_;           ///< Training predictions backing const reference access.
    std::vector<double> training_deviance_;///< Training MSE backing const reference access.
    std::size_t observations_{0};         ///< Complete response rows.
};

} // namespace datamunge::stats
