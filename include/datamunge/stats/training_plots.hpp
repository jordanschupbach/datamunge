#pragma once
/// @file training_plots.hpp
/// @brief Training-history graphics for any iterative fit: training and validation curves per
///        epoch for several metrics, with the selected (best-validation) epoch marked.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief One metric recorded once per epoch on the training and (optionally) validation data.
struct MetricHistory {
  std::string name;                 ///< Metric name, e.g. "NLL" or "accuracy".
  std::vector<double> train;        ///< Training value per epoch (may be empty if only validation is recorded).
  std::vector<double> validation;   ///< Validation value per epoch (may be empty).
  bool higher_is_better{false};     ///< True for accuracy-like metrics.
};

/// @brief The best validation epoch of a metric.
struct BestEpoch {
  std::size_t index{0};  ///< 0-based position in the history.
  double epoch{0};       ///< Epoch label at that position.
  double value{0};       ///< Validation value there.
};

/// @brief Finds the epoch with the best validation value (earliest on ties).
/// @param metric History with a nonempty validation series.
/// @param epochs Epoch labels (empty uses 1, 2, …).
/// @return The best epoch.
/// @throws std::invalid_argument If validation is empty, epochs has the wrong length, or every value is NaN.
/// @par Example
/// @code
/// const auto b = dm::stats::best_epoch({"loss", {}, {0.9, 0.4, 0.5}});
/// std::println("{} {}", b.epoch, b.value); // 2 0.4
/// @endcode
/// @see plot_training_history()
[[nodiscard]] BestEpoch best_epoch(const MetricHistory& metric, const std::vector<double>& epochs = {});

/// @brief Draws one panel per metric with training (blue) and validation (red) curves, and marks
///        the epoch selected by the validation series of metrics[@p select_by] in every panel
///        (grey vertical line, green points).
///
/// Panel subtitle: "selected epoch E: train a, validation b; best validation c at epoch e"; on the
/// selecting panel the last part is replaced by "final validation f". Missing series are omitted.
/// @param metrics Metrics (at least one); all nonempty series must share one length.
/// @param epochs Epoch labels (empty uses 1, 2, …).
/// @param select_by Metric whose validation series selects the epoch.
/// @return A 1 × metrics layout.
/// @throws std::invalid_argument If metrics is empty, lengths differ, select_by is out of range, or that metric has no validation series.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_training_history({{"loss", {1.0, 0.5, 0.2}, {1.1, 0.6, 0.7}}});
/// std::println("{}", l.panel(0).subtitle_text()); // selected epoch 2: train 0.5, validation 0.6; final validation 0.7
/// @endcode
/// @par References
/// - L. Prechelt (1998). Early stopping — but when? In Neural Networks: Tricks of the Trade, 55–69. https://doi.org/10.1007/3-540-49430-8_3
/// @see best_epoch()
[[nodiscard]] graphics::RLayout plot_training_history(const std::vector<MetricHistory>& metrics, const std::vector<double>& epochs = {},
                                                      std::size_t select_by = 0);

/// @brief A learning-rate schedule sampled at every update.
struct NamedSchedule {
  std::string name;            ///< Schedule name.
  std::vector<double> rates;   ///< Learning rate for update 0, 1, ….
};

/// @brief Draws learning-rate schedules against the update count; the subtitle compares their
///        summed rates (the total step budget): "summed rate over U updates: NAME a; …".
/// @param schedules Schedules of equal length (at least one).
/// @return The plot.
/// @throws std::invalid_argument If schedules is empty or the lengths differ or are zero.
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_lr_schedules({{"flat", {0.1, 0.1}}, {"half", {0.1, 0.05}}}).subtitle_text()); // summed rate over 2 updates: flat 0.2; half 0.15
/// @endcode
/// @see plot_lr_range_test()
[[nodiscard]] graphics::RPlot plot_lr_schedules(const std::vector<NamedSchedule>& schedules);

/// @brief Analysis of a learning-rate range test.
struct LrRangeTest {
  std::vector<double> smoothed;     ///< Bias-corrected exponential moving average of the loss.
  std::size_t steepest{0};          ///< Index of the steepest smoothed descent per decade, before the minimum.
  std::size_t minimum{0};           ///< Index of the smallest smoothed loss.
  double steepest_lr{0};            ///< Learning rate at the steepest descent (a common suggestion).
  double minimum_lr{0};             ///< Learning rate at the minimum (one tenth of it is another common suggestion).
};

/// @brief Smooths range-test losses and locates the steepest descent and the minimum (Smith 2017).
///
/// The moving average is s_t = β s_{t−1} + (1 − β) L_t divided by 1 − β^{t+1}. The slope at t is the
/// central difference of s against log10(lr); the steepest point is the most negative slope at or
/// before the minimum, ignoring the first @p skip_start share of points, where the average is still
/// settling.
/// @param lrs Learning rates, strictly increasing and positive (usually geometric).
/// @param losses Loss after the step taken with each rate (finite).
/// @param beta Smoothing factor in [0, 1).
/// @param skip_start Share of leading points not considered for the steepest descent, in [0, 1).
/// @return The analysis.
/// @throws std::invalid_argument If there are fewer than three points, sizes differ, rates are not positive and increasing, a loss is not finite, or beta or skip_start is outside [0, 1).
/// @par Example
/// @code
/// const auto r = dm::stats::lr_range_test({0.001, 0.01, 0.1, 1, 10}, {2.0, 1.9, 1.0, 0.8, 5.0}, 0.0);
/// std::println("{} {}", r.steepest_lr, r.minimum_lr); // 0.1 1
/// @endcode
/// @par References
/// - L. N. Smith (2017). Cyclical learning rates for training neural networks. WACV, 464–472. https://doi.org/10.1109/WACV.2017.58
/// @see plot_lr_range_test()
[[nodiscard]] LrRangeTest lr_range_test(const std::vector<double>& lrs, const std::vector<double>& losses, double beta = 0.98,
                                        double skip_start = 0.1);

/// @brief Draws a range test: raw loss (faint) and smoothed loss against the learning rate on a
///        log axis, with the steepest descent and the minimum marked.
///
/// Subtitle: "steepest descent at lr A; minimum smoothed loss B at lr C", plus "; K losses above
/// V drawn at the top" when losses exceed V = first smoothed loss + 1.5 × (its fall to the
/// minimum); such values are clipped to V so a divergent tail does not flatten the curve.
/// @param lrs Learning rates.
/// @param losses Losses.
/// @param beta Smoothing factor.
/// @param skip_start Leading share ignored for the steepest descent.
/// @return The plot.
/// @throws std::invalid_argument As lr_range_test().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_lr_range_test({0.001, 0.01, 0.1, 1, 10}, {2.0, 1.9, 1.0, 0.8, 5.0}, 0.0);
/// std::println("{}", p.subtitle_text()); // steepest descent at lr 0.1; minimum smoothed loss 0.8 at lr 1; 1 losses above 3.8 drawn at the top
/// @endcode
/// @see lr_range_test(), graphics::log10_ticks()
[[nodiscard]] graphics::RPlot plot_lr_range_test(const std::vector<double>& lrs, const std::vector<double>& losses, double beta = 0.98,
                                                 double skip_start = 0.1);

} // namespace datamunge::stats
