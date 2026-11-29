#pragma once
/// @file generative_monitors.hpp
/// @brief Training monitors for generative models: adversarial losses per step with moving
///        averages and the balanced-game reference values, a sample-quality metric over training,
///        and fixed-code samples drawn after each epoch.

#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Trailing moving average (the first values average what is available).
/// @param values Series.
/// @param window Window length (positive).
/// @return Same length as values.
/// @throws std::invalid_argument If window is zero.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::moving_average({1, 3, 5}, 2)[2]); // 4
/// @endcode
/// @see plot_gan_losses()
[[nodiscard]] std::vector<double> moving_average(const std::vector<double>& values, std::size_t window);

/// @brief A quality metric recorded during training (e.g. FID or MMD), at given steps.
struct GanMetric {
  std::string name;            ///< Metric name for the axis.
  std::vector<double> steps;   ///< Step at which each value was measured.
  std::vector<double> values;  ///< Metric values.
};

/// @brief Draws the discriminator and generator losses per step (faint) with their moving averages
///        (bold), and grey reference lines at the values of a balanced game with the standard
///        logistic losses: 2 ln 2 ≈ 1.386 for D (real plus fake terms at D = 1/2) and ln 2 ≈ 0.693
///        for the non-saturating G loss. A second panel shows @p metric when it has values.
///
/// Subtitle: "last W steps: D a, G b; balanced game D 1.386, G 0.693".
/// @param discriminator D loss per step.
/// @param generator G loss per step (same length).
/// @param window Moving-average window.
/// @param metric Optional metric (empty values: one panel).
/// @return A 1 × 1 or 1 × 2 layout.
/// @throws std::invalid_argument For empty or mismatched series, a zero window, or non-finite values.
/// @par Example
/// @code
/// const auto l = dm::graphics::plot_gan_losses({1.4, 1.2}, {0.7, 0.9}, 2);
/// std::println("{}", l.panel(0).subtitle_text()); // last 2 steps: D 1.3, G 0.8; balanced game D 1.386, G 0.693
/// @endcode
/// @par References
/// - I. Goodfellow et al. (2014). Generative adversarial nets. NeurIPS 27.
/// @see plot_samples_by_epoch(), moving_average()
[[nodiscard]] RLayout plot_gan_losses(const std::vector<double>& discriminator, const std::vector<double>& generator, std::size_t window = 25,
                                      const GanMetric& metric = {});

/// @brief Draws samples from the same fixed codes, one row per checkpoint (e.g. epoch), so changes
///        are due to training alone. Each row note gives the mean across-sample pixel SD (a crude
///        diversity measure; near zero means the samples are alike) and the mean absolute pixel
///        change since the previous row.
/// @param samples samples[row][sample] grey images in [0, 1], height × width each; every row the same count.
/// @param height Image rows.
/// @param width Image columns.
/// @param row_labels One label per row (e.g. "epoch 0").
/// @param title Sheet title.
/// @return The diagram.
/// @throws std::invalid_argument For mismatched sizes or non-finite values.
/// @par Example
/// @code
/// const auto d = dm::graphics::plot_samples_by_epoch({{{0, 1}, {1, 0}}, {{0, 0}, {0, 0}}}, 1, 2, {"e0", "e1"});
/// std::println("{}", d.to_svg().find("SD 0.5") != std::string::npos); // true
/// @endcode
/// @see plot_gan_losses(), image_sheet()
[[nodiscard]] Diagram plot_samples_by_epoch(const std::vector<std::vector<std::vector<double>>>& samples, std::size_t height, std::size_t width,
                                            const std::vector<std::string>& row_labels, const std::string& title = "");

} // namespace datamunge::graphics
