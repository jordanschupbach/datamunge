#pragma once
/// @file anomaly_plots.hpp
/// @brief Anomaly-score graphics for any detector: scores over the data order with the threshold
///        and flagged cases, and the score distribution split by known labels.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_anomaly_scores().
struct AnomalyPlotOptions {
  std::vector<int> labels;            ///< Optional known labels (nonzero = anomalous), one per score; empty for none.
  std::vector<double> x;              ///< Optional position of each case (time, index, …); empty uses 0, 1, ….
  std::string x_label{"case"};        ///< Left-panel x label.
  std::string score_label{"anomaly score"};  ///< Score axis label.
  std::size_t bins{30};               ///< Histogram bins (shared by both groups).
  std::string title{"Anomaly scores"};  ///< Left-panel title.
};

/// @brief Draws scores over the data order with the threshold (cases above it are flagged), and the
///        score histogram with the threshold; known anomalies get a dark ring on the left and drawn as a
///        separate histogram on the right (each group's bars are densities, so the groups compare
///        despite unequal sizes).
///
/// Left subtitle: "F of N above the threshold T", plus "; precision P, recall R" with labels.
/// Right subtitle: with labels, "above the threshold: a% of normal, b% of anomalous cases"; without,
/// "threshold at the Q% point of the scores" (share of scores ≤ threshold).
/// A case is flagged when its score is strictly greater than the threshold.
/// @param scores One score per case (higher = more anomalous).
/// @param threshold Flagging threshold.
/// @param options Labels, positions and labels.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If scores is empty, labels or x have the wrong length, bins is zero, or a value is not finite.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_anomaly_scores({0.1, 0.2, 0.9, 0.3}, 0.5, {.labels = {0, 0, 1, 1}});
/// std::println("{}", l.panel(0).subtitle_text()); // 1 of 4 above the threshold 0.5; precision 1, recall 0.5
/// @endcode
/// @par References
/// - V. Chandola, A. Banerjee and V. Kumar (2009). Anomaly detection: a survey. ACM Computing Surveys 41(3), 15. https://doi.org/10.1145/1541880.1541882
/// @see AnomalyPlotOptions
[[nodiscard]] graphics::RLayout plot_anomaly_scores(const std::vector<double>& scores, double threshold, const AnomalyPlotOptions& options = {});

} // namespace datamunge::stats
