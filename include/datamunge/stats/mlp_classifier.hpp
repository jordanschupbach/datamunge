#pragma once

/// @file mlp_classifier.hpp
/// @brief Formula and DataFrame interface to the native multilayer perceptron.

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/formula.hpp>
#include <datamunge/stats/mlp_classifier.h>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Architecture, optimization and reproducibility controls.
struct MLPClassifierOptions {
    /// @brief Widths of the hidden layers, input-to-output. Empty means no hidden layer at all --
    ///        a bare softmax, i.e. multinomial logistic regression with a linear decision boundary.
    std::vector<std::size_t> hidden_layer_sizes{16};
    /// @brief Hidden-unit nonlinearity: "relu", "tanh", or "sigmoid". (The output layer is always
    ///        softmax.)
    std::string activation{"relu"};
    /// @brief SGD step size.
    double learning_rate{0.05};
    /// @brief Number of passes over the training data.
    std::size_t max_epochs{400};
    /// @brief Mini-batch size; 0 means full-batch gradient descent.
    std::size_t batch_size{32};
    /// @brief L2 penalty on the weights (not the biases). 0 disables it.
    double l2{0.0};
    /// @brief Seed for weight initialization and mini-batch shuffling (the fit is otherwise
    ///        deterministic).
    std::uint64_t seed{42};
    /// @brief Standardize predictors to zero mean / unit variance before training.
    bool standardize{true};
};

/// @brief Predicted classes and probabilities, indexed by the original input rows.
struct MLPClassifierPrediction {
    std::vector<std::string>         class_label;   ///< Class label, empty for missing predictors.
    std::vector<std::vector<double>> probabilities; ///< Softmax in class order, empty for missing predictors.
};

/// @brief A feed-forward neural network (multi-layer perceptron) classifier, trained by
///        backpropagation with mini-batch stochastic gradient descent. Each layer computes an
///        affine map followed by a nonlinearity, z = W a + b, a' = act(z); the final layer's
///        outputs pass through a softmax to give class probabilities, and training minimizes the
///        cross-entropy loss. With one or more hidden layers the network learns nonlinear decision
///        boundaries no linear model can express (the classic XOR/two-moons problems); with an
///        empty hidden-layer list it reduces exactly to multinomial logistic regression. Uses the
///        same formula + DataFrame constructor style as the other classifiers. Rows with a null
///        value in any model column are dropped before fitting.
///
/// @par Example
/// @code
/// const auto iris = dm::datasets::iris();
/// const dm::stats::MLPClassifier model(iris, "Species ~ Petal.Length + Petal.Width", {.max_epochs = 40});
/// const auto fit = model.predict_detail(iris);
/// std::println("{}", fit.probabilities.size()); // 150
/// @endcode
///
/// @par References
/// - D. E. Rumelhart, G. E. Hinton, R. J. Williams (1986). Learning representations by
///   back-propagating errors. Nature 323, 533–536. doi:10.1038/323533a0
/// @see MLPClassifierOptions
class MLPClassifier {
public:
    /// @brief Fits a classifier with the requested layer widths and training controls.
    /// @param data Training frame.
    /// @param formula Categorical response and predictor formula.
    /// @param options Architecture, optimization and random seed.
    /// @throws std::invalid_argument For incompatible inputs or invalid controls.
    /// @par Example
    /// See the MLPClassifier class example.
    MLPClassifier(const dstruct::DataFrame& data, const std::string& formula, MLPClassifierOptions options = {});

    /// @brief Fits the same model from a formula object, in R's `(formula, data)` argument order.
    ///
    /// Same as the `(data, formula, ...)` constructor; a string literal or std::string
    /// converts to Formula implicitly, so `MLPClassifier("y ~ x", data)` also works.
    /// @param formula  Model formula, e.g. `dm::formula("y ~ x1 + x2")`.
    /// @param data  Data frame holding every column the formula names.
    /// @param options  Same as in the `(data, formula, ...)` constructor.
    /// @throws std::invalid_argument  As the `(data, formula, ...)` constructor.
    MLPClassifier(const Formula& formula, const dstruct::DataFrame& data, MLPClassifierOptions options = {})
        : MLPClassifier(data, formula.text(), std::move(options)) {}

    /// @brief Original formula text.
    [[nodiscard]] const std::string&              formula_text() const { return formula_.text(); }
    /// @brief Sorted fitted class labels.
    [[nodiscard]] const std::vector<std::string>& classes() const { return classes_; }
    /// @brief Resolved predictor columns in design order.
    [[nodiscard]] const std::vector<std::string>& predictor_names() const { return predictor_names_; }
    /// @brief Number of complete training rows.
    [[nodiscard]] std::size_t                     observations() const { return observations_; }

    /// @brief Layer widths including input and output, e.g. {2, 16, 3} for 2 features, one hidden
    ///        layer of 16 units, and 3 classes.
    [[nodiscard]] std::vector<std::size_t> architecture() const;
    /// @brief Total number of trainable parameters (all weights and biases).
    [[nodiscard]] std::size_t n_parameters() const;

    /// @brief Resubstitution predictions on the training data (the network does have a genuine
    ///        training phase, so unlike KNN this is a real, if optimistic, in-sample fit).
    [[nodiscard]] const std::vector<std::string>& fitted_classes() const { return fitted_classes_; }
    /// @brief Fraction of training rows assigned their true class.
    [[nodiscard]] double                          training_accuracy() const;
    /// @brief Rows = actual class, columns = predicted class, both ordered as classes().
    [[nodiscard]] linalg::DenseMatrix<double> confusion_matrix() const;

    /// @brief The standard diagnostic panel: the training confusion matrix and the loss curve.
    /// @return A layout of those figures (see graphics::diagnostic_panels()).
    /// @par Example
    /// `model.plot_diagnostics().save("diagnostics.svg")` draws all panels of a fitted model.
    /// @see confusion_matrix(), stats::plot_confusion_matrix(), plot_loss_curve()
    [[nodiscard]] graphics::RLayout plot_diagnostics() const;

    /// @brief Mean cross-entropy loss on the training set after each epoch (length max_epochs).
    [[nodiscard]] const std::vector<double>& loss_curve() const { return loss_curve_; }
    /// @brief Whether the final loss change was below tolerance or only one epoch was requested.
    [[nodiscard]] bool                       converged() const { return converged_; }

    /// @brief Owned formatted report of the fitted classifier.
    [[nodiscard]] std::string summary() const;
    /// @brief Writes summary() to the supplied stream.
    /// @param os Destination stream.
    void                      print_summary(std::ostream& os) const;
    /// @brief Writes summary() to standard output.
    void                      print_summary() const;

    /// @brief Predicts the most probable class for each complete row.
    /// @param newdata Frame containing the fitted predictor columns.
    /// @return One label per input row, empty for incomplete rows.
    [[nodiscard]] std::vector<std::string> predict(const dstruct::DataFrame& newdata) const;
    /// @brief Predicts classes and their softmax probabilities.
    /// @param newdata Frame containing the fitted predictor columns.
    /// @return Class labels and probability vectors in input row order.
    /// @par Example
    /// See the MLPClassifier class example.
    [[nodiscard]] MLPClassifierPrediction  predict_detail(const dstruct::DataFrame& newdata) const;
    /// @brief Accuracy on labeled newdata.
    /// @param newdata Frame containing the fitted predictors and response.
    /// @return Fraction correct among complete rows. Unknown response labels count as mismatches.
    [[nodiscard]] double accuracy(const dstruct::DataFrame& newdata) const;

    /// @brief Shows a grid of fitted class regions for a two-predictor model.
    /// @param x_feature Predictor on the horizontal axis.
    /// @param y_feature Predictor on the vertical axis.
    /// @param grid_resolution Number of points sampled on each axis, default 80.
    /// @return One tinted layer per fitted class.
    /// @throws std::invalid_argument For incompatible axes or if a class has no grid points.
    [[nodiscard]] graphics::RPlot plot_decision_regions(const std::string& x_feature, const std::string& y_feature,
                                                    std::size_t grid_resolution = 80) const;
    /// @brief The training loss curve versus epoch.
    [[nodiscard]] graphics::RPlot plot_loss_curve() const;

private:
    /// @brief Resolves the training frame and fits the immutable C network.
    /// @param data Training frame.
    void fit(const dstruct::DataFrame& data);

    Formula              formula_;          ///< Original formula.
    DesignInfo           design_;           ///< Fitted predictor encoding.
    MLPClassifierOptions options_;          ///< Original training controls.
    std::shared_ptr<const datamunge_stats_MLPClassifier> native_; ///< Shared C model.

    std::vector<std::string> classes_;       ///< Sorted class strings.
    std::vector<std::string> predictor_names_; ///< Encoded predictor names.
    std::vector<std::string> training_labels_; ///< Complete training labels.
    std::vector<std::string> fitted_classes_;  ///< Training predictions for reference access.
    std::vector<double>      loss_curve_;      ///< Epoch losses for reference access.
    bool                     converged_{false}; ///< Cached native convergence flag.
    std::size_t              observations_{0};  ///< Complete training rows.
};

} // namespace datamunge::stats
