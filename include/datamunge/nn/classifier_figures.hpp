#pragma once
/// @file classifier_figures.hpp
/// @brief The Stage 1 classifier figures (reliability diagram, confusion matrix) fed from a
///        network's logits and label tensors.

#include <datamunge/nn/tensor.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::nn {

/// @brief Top-label confidence (largest softmax probability) and whether that class is correct,
///        the binary view a multiclass reliability diagram uses.
struct TopLabelConfidence {
  std::vector<double> confidence;  ///< max_c softmax(logits)_c per row.
  std::vector<int> correct;        ///< 1 where the arg-max class equals the label.
};

/// @brief Computes top-label confidence and correctness from logits.
/// @param logits [N, C] class scores.
/// @param labels [N] integer labels in [0, C).
/// @return Per-row confidence and correctness.
/// @throws std::invalid_argument For wrong shapes, labels out of range, or non-finite scores.
/// @par Example
/// @code
/// const auto t = dm::nn::top_label_confidence(dm::nn::from_vector(std::vector<float>{0, 0, 2, 0}, {2, 2}),
///                                             dm::nn::from_vector(std::vector<int>{1, 1}));
/// std::println("{} {}", t.confidence[0], t.correct[1]); // 0.5 0
/// @endcode
/// @see plot_network_calibration()
[[nodiscard]] TopLabelConfidence top_label_confidence(const Tensor& logits, const Tensor& labels);

/// @brief Reliability diagram of a network's top-label confidence (stats::plot_calibration() on
///        top_label_confidence()); the legend gives the ECE.
///
/// Top-label correctness depends on the model, so each network gets its own diagram.
/// @param logits [N, C] class scores.
/// @param labels [N] labels.
/// @param name Legend name.
/// @param bins Confidence bins.
/// @return The plot; its subtitle gives "NAME: accuracy A%, mean confidence M".
/// @throws std::invalid_argument As top_label_confidence().
/// @par Example
/// @code
/// const auto p = dm::nn::plot_network_calibration(dm::nn::from_vector(std::vector<float>{2, 0, 0, 2}, {2, 2}),
///                                                 dm::nn::from_vector(std::vector<int>{0, 0}), "m", 2);
/// std::println("{}", p.subtitle_text()); // m: accuracy 50%, mean confidence 0.881
/// @endcode
/// @par References
/// - C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger (2017). On calibration of modern neural
///   networks. ICML.
/// @see stats::plot_calibration(), top_label_confidence()
[[nodiscard]] graphics::RPlot plot_network_calibration(const Tensor& logits, const Tensor& labels, const std::string& name = "network",
                                                      std::size_t bins = 10);

/// @brief Confusion matrix of arg-max predictions (stats::plot_confusion_matrix()).
/// @param logits [N, C] class scores.
/// @param labels [N] labels.
/// @param class_names C names (empty: the indices).
/// @param normalize Colour by recall per true class.
/// @return The plot, rows true classes and columns predicted classes in class-index order.
/// @throws std::invalid_argument As top_label_confidence(), or for the wrong number of names.
/// @par Example
/// @code
/// const auto p = dm::nn::plot_network_confusion(dm::nn::from_vector(std::vector<float>{2, 0, 0, 2}, {2, 2}),
///                                               dm::nn::from_vector(std::vector<int>{0, 0}), {"a", "b"});
/// std::println("{}", p.x_label_text()); // predicted
/// @endcode
/// @see stats::plot_confusion_matrix()
[[nodiscard]] graphics::RPlot plot_network_confusion(const Tensor& logits, const Tensor& labels, const std::vector<std::string>& class_names = {},
                                                    bool normalize = true);

} // namespace datamunge::nn
