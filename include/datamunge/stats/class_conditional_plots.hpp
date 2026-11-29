#pragma once
/// @file class_conditional_plots.hpp
/// @brief Model-agnostic plots of generative classifiers: per-class predictor distributions and
///        the per-predictor evidence behind one prediction.

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_class_conditionals().
struct ClassConditionalOptions {
    const dstruct::DataFrame* data{nullptr}; ///< Optional training frame; adds a per-class rug under each numeric panel.
    std::string response{};                  ///< Class column of @ref data (required with data).
    std::size_t columns{3};                  ///< Panels per row.
};

/// @brief One panel per predictor showing the fitted class-conditional distribution p(x_j | class).
///
/// Numeric predictors are drawn as one normal density per class from @p gaussians (columns
/// `predictor`, `class`, `mean`, `sd`); categorical predictors as grouped bars of the level
/// probabilities in @p categoricals (columns `predictor`, `class`, `level`, `probability`).
/// These are the layouts of NaiveBayesClassifier::gaussian_frame() and categorical_frame(); any
/// model that can describe its class conditionals this way can use the plot. Classes take
/// class_palette() colours in order of first appearance. Each numeric panel's subtitle gives the
/// largest gap between class means in units of the pooled within-class SD (the root mean of the
/// class variances).
/// @param gaussians Per-class normal parameters (may be empty).
/// @param categoricals Per-class level probabilities (may be empty).
/// @param options Optional data for rugs and the panel layout.
/// @return The layout, numeric predictors first, each in order of first appearance.
/// @throws std::invalid_argument If both frames are empty, a column is missing, an sd is not positive or data is given without a response.
/// @par Example
/// @code
/// const dm::stats::NaiveBayesClassifier nb(dm::datasets::iris(), "Species ~ Petal.Length + Sepal.Width");
/// std::println("{}", dm::stats::plot_class_conditionals(nb.gaussian_frame(), nb.categorical_frame()).panel_count()); // 2
/// @endcode
/// @par References
/// Hastie, T., Tibshirani, R. and Friedman, J. (2009). The Elements of Statistical Learning, 2nd ed., §6.6.3.
/// @see plot_evidence(), NaiveBayesClassifier::gaussian_frame()
[[nodiscard]] graphics::RLayout plot_class_conditionals(const dstruct::DataFrame& gaussians, const dstruct::DataFrame& categoricals,
                                                        const ClassConditionalOptions& options = {});

/// @brief A waterfall of the log-odds evidence for class @p a against class @p b in one prediction.
///
/// @p terms holds a `term` column and one numeric column per class, as
/// NaiveBayesClassifier::posterior_terms() returns: additive log terms (the log prior and one log
/// likelihood per predictor), optionally followed by rows named "log joint" and "posterior",
/// which are not drawn. Each additive term contributes log term_a − log term_b; the bars step
/// from 0 to the total log posterior odds, coloured by the class they favour, and the last bar is
/// the total. The subtitle gives the total and the implied posterior ratio P(a | x) / P(b | x).
/// @param terms Additive log terms per class.
/// @param a Class favoured by positive values.
/// @param b Comparison class.
/// @return The plot.
/// @throws std::invalid_argument If `term`, @p a or @p b is missing, or there are no additive terms.
/// @par Example
/// @code
/// dm::dstruct::DataFrame t;
/// t.add_column("term", std::vector<std::string>{"log prior", "log p(x | class)"});
/// t.add_column("a", std::vector<double>{-0.7, -1.0});
/// t.add_column("b", std::vector<double>{-0.7, -3.0});
/// std::println("{}", dm::stats::plot_evidence(t, "a", "b").subtitle_text()); // log odds a : b = 2 (posterior ratio 7.389)
/// @endcode
/// @par References
/// Good, I. J. (1950). Probability and the Weighing of Evidence. Griffin, London.
/// @see plot_class_conditionals(), NaiveBayesClassifier::posterior_terms()
[[nodiscard]] graphics::RPlot plot_evidence(const dstruct::DataFrame& terms, const std::string& a, const std::string& b);

} // namespace datamunge::stats
