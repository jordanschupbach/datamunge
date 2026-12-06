#pragma once

/// @file adaboost_classifier.hpp
/// @brief Formula-and-DataFrame AdaBoost.M1 classifier over decision stumps, built on
///        algorithms::adaboost_train().

#include <datamunge/algorithms/adaboost.hpp>
#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/adaboost_classifier.h>
#include <datamunge/stats/formula.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/// @brief Statistical models, hypothesis tests and resampling.
namespace datamunge::stats {

/// @brief Options for AdaBoostClassifier.
struct AdaBoostClassifierOptions {
    std::size_t n_rounds{100};  ///< Maximum number of boosting rounds (stumps).
};

/// @brief Binary AdaBoost.M1 classifier with decision stumps, fit from a DataFrame and an R-style
///        formula whose response is a two-level string column.
///
/// The alphabetically second class is coded \f$y=+1\f$ (positive_class()) and the first
/// \f$y=-1\f$. Each round fits the stump with the smallest weighted error \f$\varepsilon_t\f$,
/// gives it the vote \f$\alpha_t=\tfrac12\ln\frac{1-\varepsilon_t}{\varepsilon_t}\f$ and reweights
/// the rows by \f$e^{-\alpha_t y_i h_t(x_i)}\f$; the classifier is the sign of
/// \f$F(x)=\sum_t\alpha_t h_t(x)\f$. Rows with a missing response or predictor are dropped.
///
/// @par Example
/// @code
/// const auto [train, test] = dm::stats::train_test_split(dm::datasets::breast_cancer(), 0.3, 1, "diagnosis");
/// const dm::stats::AdaBoostClassifier model(train, "diagnosis ~ .", {.n_rounds = 200});
/// std::print("test error {:.3f}\n", model.error(test));
/// std::print("{}\n", model.history().head(5).to_md());
/// @endcode
///
/// @par References
/// - Y. Freund, R. E. Schapire (1997). A decision-theoretic generalization of on-line learning and
///   an application to boosting. Journal of Computer and System Sciences 55(1), 119-139.
/// - R. E. Schapire, Y. Freund, P. Bartlett, W. S. Lee (1998). Boosting the margin. Annals of
///   Statistics 26(5), 1651-1686.
class AdaBoostClassifier {
 public:
    /// @brief Fits the ensemble.
    /// @param data Training rows.
    /// @param formula Response (a string column with exactly two classes) and numeric predictors.
    /// @param options Number of rounds.
    /// @throws std::invalid_argument If the response does not have exactly two classes,
    ///         n_rounds is 0, or the resolved predictors include a NaN.
    /// @par Example
    /// See the AdaBoostClassifier class example.
    AdaBoostClassifier(const dstruct::DataFrame& data, const std::string& formula,
                       AdaBoostClassifierOptions options = {});

    /// @brief Same, in R's `(formula, data)` argument order.
    /// @param formula Model formula.
    /// @param data Training rows.
    /// @param options Number of rounds.
    AdaBoostClassifier(const Formula& formula, const dstruct::DataFrame& data, AdaBoostClassifierOptions options = {})
        : AdaBoostClassifier(data, formula.text(), options) {}

    /// @brief The two classes, sorted; classes()[1] is coded +1.
    [[nodiscard]] const std::vector<std::string>& classes() const { return classes_; }
    /// @brief The class coded \f$y=+1\f$.
    [[nodiscard]] const std::string& positive_class() const { return classes_[1]; }
    /// @brief The predictor columns, in design-matrix order.
    [[nodiscard]] const std::vector<std::string>& predictor_names() const { return predictor_names_; }
    /// @brief Number of training rows used.
    [[nodiscard]] std::size_t observations() const { return observations_; }
    /// @brief Number of stumps actually fitted (training stops early on a perfect or useless stump).
    [[nodiscard]] std::size_t n_rounds() const { return model_.stumps.size(); }
    /// @brief The underlying stumps, votes and per-round errors.
    [[nodiscard]] const algorithms::AdaBoostModel& model() const { return model_; }

    /// @brief One row per round: `round`, `feature`, `threshold`, `polarity`, `weak_error`
    ///        (\f$\varepsilon_t\f$), `alpha`, `Z` (\f$2\sqrt{\varepsilon_t(1-\varepsilon_t)}\f$),
    ///        `bound` (\f$\prod_{s\le t}Z_s\f$, which bounds the training error) and `train_error`.
    [[nodiscard]] dstruct::DataFrame history() const;

    /// @brief The vote \f$F(x)=\sum_t\alpha_t h_t(x)\f$ for each row of @p newdata (NaN for rows with a
    ///        missing predictor); positive means positive_class().
    /// @param newdata Frame with the predictor columns used during training.
    /// @param rounds Use only the first @p rounds stumps; 0 means all.
    /// @return One score per input row, in input order.
    [[nodiscard]] std::vector<double> decision_function(const dstruct::DataFrame& newdata, std::size_t rounds = 0) const;

    /// @brief Predicted class of each row ("" for rows with a missing predictor).
    /// @param newdata Frame with the predictor columns used during training.
    /// @return One class label per input row, in input order. A zero vote predicts positive_class().
    [[nodiscard]] std::vector<std::string> predict(const dstruct::DataFrame& newdata) const;

    /// @brief Misclassification rate on the labelled rows of @p data.
    /// @param data Frame with the predictors and response.
    /// @param rounds Use only the first @p rounds stumps; 0 means all.
    /// @return Fraction misclassified among complete rows, or zero if none remain.
    /// @throws std::invalid_argument if @p data lacks the response column.
    [[nodiscard]] double error(const dstruct::DataFrame& data, std::size_t rounds = 0) const;

    /// @brief Misclassification rate on @p data after each round 1, 2, ..., n_rounds().
    /// @param data Frame with the predictors and response.
    /// @return One error per fitted stump, in training order.
    [[nodiscard]] std::vector<double> staged_error(const dstruct::DataFrame& data) const;

    /// @brief Normalized margins \f$y_i F(x_i)/\sum_t\alpha_t \in [-1, 1]\f$ of the labelled rows of
    ///        @p data. A strictly negative margin represents a misclassification.
    /// @param data Frame with the predictors and response.
    /// @param rounds Use only the first @p rounds stumps; 0 means all.
    /// @return One margin per complete row, in input order. Zero total vote weight gives zero margins.
    [[nodiscard]] std::vector<double> margins(const dstruct::DataFrame& data, std::size_t rounds = 0) const;
    /// @brief The ±1 label of every labelled row of @p data and each stump's ±1 prediction for it.
    /// @param data Frame with the response and predictors; rows with a missing value are skipped.
    /// @param labels Receives +1 for positive_class() and −1 for the other class.
    /// @return Stump predictions, [round][labelled row].
    /// @throws std::invalid_argument For a missing column or an unseen predictor level.
    /// @par Example
    /// @code
    /// const auto [train, test] = dm::stats::train_test_split(dm::datasets::breast_cancer(), 0.3, 1, "diagnosis");
    /// const dm::stats::AdaBoostClassifier m(train, "diagnosis ~ .", {.n_rounds = 5});
    /// std::vector<int> y;
    /// const auto h = m.round_predictions(train, y);
    /// std::println("{} {}", h.size(), h[0].size() == y.size()); // 5 true
    /// @endcode
    /// @see stats::boosting_weights()
    [[nodiscard]] std::vector<std::vector<int>> round_predictions(const dstruct::DataFrame& data, std::vector<int>& labels) const;

    /// @brief Sum of the votes \f$\alpha_t\f$ of each predictor's stumps, normalized to sum to 1.
    [[nodiscard]] dstruct::DataFrame feature_importance() const;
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

    /// @brief The exact decision regions of a two-predictor model with @p data drawn on top.
    ///
    /// Stumps only cut along the axes, so the prediction is constant on each cell of the grid
    /// formed by the stumps' thresholds; each cell is drawn as one shaded rectangle.
    /// @param data Rows to draw as points, coloured by their true class.
    /// @throws std::logic_error if the model does not have exactly two predictors.
    [[nodiscard]] graphics::RPlot plot_decision_regions(const dstruct::DataFrame& data) const;

 private:
    /// @brief Resolves complete labelled rows using the fitted design.
    /// @param data Frame containing response and predictor columns.
    /// @return Resolved predictors, string labels and original row indices.
    /// @throws std::invalid_argument For missing response or incompatible predictor levels.
    [[nodiscard]] ClassificationDesignData labelled_design(const dstruct::DataFrame& data) const;

    /// @brief Codes the positive class as +1 and every other label as -1.
    /// @param labels String labels in the current row order.
    /// @return Encoded labels for the native model.
    [[nodiscard]] std::vector<std::int32_t> encode(const std::vector<std::string>& labels) const;

    Formula                   formula_;              ///< The model formula.
    DesignInfo                design_;               ///< Resolved columns, for new data.
    std::vector<std::string>  classes_;              ///< The two classes, sorted.
    std::vector<std::string>  predictor_names_;      ///< Design-matrix column names.
    std::shared_ptr<const datamunge_stats_AdaBoostClassifier> native_; ///< Shared immutable native fit.
    algorithms::AdaBoostModel model_;                ///< Owning snapshot for model().
    std::size_t               observations_{0};      ///< Training rows used.
};

} // namespace datamunge::stats
