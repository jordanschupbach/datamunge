#pragma once
/// @file prediction_panels.hpp
/// @brief Inputs drawn with their top-k predicted classes and probabilities, and selection of
///        the most confidently wrong examples, for any image classifier.

#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/image_sheet.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Row-wise softmax of class scores (numerically stable).
/// @param logits N rows of C scores.
/// @return N rows of probabilities summing to 1.
/// @throws std::invalid_argument For empty or ragged rows, or non-finite scores.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::class_probabilities({{0, 0}})[0][1]); // 0.5
/// @endcode
/// @see plot_top_k_predictions()
[[nodiscard]] std::vector<std::vector<double>> class_probabilities(const std::vector<std::vector<double>>& logits);

/// @brief Class indices of the k largest probabilities, largest first (ties: lower index first).
///        NaNs follow numeric probabilities.
/// @param probabilities One row.
/// @param k Number wanted (capped at the row length).
/// @return Indices.
/// @par Example
/// @code
/// const auto t = dm::graphics::top_k_classes({0.1, 0.6, 0.3}, 2);
/// std::println("{} {}", t[0], t[1]); // 1 2
/// @endcode
/// @see plot_top_k_predictions()
[[nodiscard]] std::vector<std::size_t> top_k_classes(const std::vector<double>& probabilities, std::size_t k);

/// @brief Which examples a top-k panel shows.
enum class PredictionSelection {
  First,           ///< The first `count` examples.
  MostConfused,    ///< Misclassified examples, highest wrong top-1 probability first.
  LeastConfident,  ///< Lowest top-1 probability first, right or wrong.
};

/// @brief The examples chosen by @p select.
/// @param probabilities N rows of class probabilities.
/// @param labels True class of each row.
/// @param count Number wanted (fewer if not enough qualify).
/// @param select Selection rule.
/// @return Row indices in display order.
/// @throws std::invalid_argument If sizes differ or a label is out of range.
/// @par Example
/// @code
/// const auto i = dm::graphics::select_predictions({{0.9, 0.1}, {0.2, 0.8}, {0.4, 0.6}}, {0, 0, 0}, 5,
///                                                 dm::graphics::PredictionSelection::MostConfused);
/// std::println("{} {}", i.size(), i[0]); // 2 1
/// @endcode
/// @see plot_top_k_predictions()
[[nodiscard]] std::vector<std::size_t> select_predictions(const std::vector<std::vector<double>>& probabilities, const std::vector<int>& labels,
                                                          std::size_t count, PredictionSelection select);

/// @brief Options for plot_top_k_predictions().
struct TopKPanelOptions {
  std::vector<std::string> class_names;  ///< One name per class (empty: the index).
  std::size_t k{3};                      ///< Classes listed per example.
  std::size_t count{8};                  ///< Examples shown.
  std::size_t columns{4};                ///< Examples per line.
  PredictionSelection select{PredictionSelection::First};
  std::string title;                     ///< Panel title.
  double low{0};                         ///< Pixel value drawn black.
  double high{1};                        ///< Pixel value drawn white.
  std::size_t max_side{32};              ///< Larger images are average-pooled to this size.
};

/// @brief Draws each selected example's image beside bars for its k most probable classes. The
///        true class's bar is green, a wrong top-1 bar red, others grey; the image is captioned
///        with the true class, followed by "(missed)" in red when top-1 is wrong.
///
/// A line under the title gives "top-1 a%, top-k b% of N" over all examples, so a selection of
/// failures is read against the overall rates.
/// @param images One image per example (values on [low, high]; 1 or 3 channels).
/// @param probabilities N rows of class probabilities.
/// @param labels True class of each example.
/// @param options Names, k, selection, layout.
/// @return The diagram.
/// @throws std::invalid_argument As select_predictions(), for mismatched images, or zero k / columns.
/// @par Example
/// @code
/// const auto d = dm::graphics::plot_top_k_predictions({{1, 1, 1, {0.5}, ""}}, {{0.25, 0.75}}, {1}, {.k = 2});
/// std::println("{}", d.to_svg().find("top-1 100%, top-2 100% of 1") != std::string::npos); // true
/// @endcode
/// @see select_predictions(), image_sheet()
[[nodiscard]] Diagram plot_top_k_predictions(const std::vector<SheetImage>& images, const std::vector<std::vector<double>>& probabilities,
                                             const std::vector<int>& labels, const TopKPanelOptions& options = {});

} // namespace datamunge::graphics
