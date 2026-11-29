#pragma once
/// @file sequence_plots.hpp
/// @brief Sequence-model diagnostics for any encoder–decoder or tagger: predicted against target
///        token sequences, the attention (alignment) matrix of one example, and per-token loss.

#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Cross-entropy −log softmax(logits)[target] at each position.
/// @param logits T rows of V scores.
/// @param targets T target indices.
/// @return T losses (nats).
/// @throws std::invalid_argument For mismatched sizes, ragged rows, out-of-range targets or non-finite scores.
/// @par Example
/// @code
/// std::println("{:.6f}", dm::graphics::token_losses({{0, 0}}, {1})[0]); // 0.693147
/// @endcode
/// @see plot_alignment_and_loss()
[[nodiscard]] std::vector<double> token_losses(const std::vector<std::vector<double>>& logits, const std::vector<int>& targets);

/// @brief One example's tokens as display strings.
struct TokenSequences {
  std::vector<std::string> input;      ///< Source tokens.
  std::vector<std::string> target;     ///< Reference output tokens.
  std::vector<std::string> predicted;  ///< Model output tokens.
  std::string label;                   ///< Row label (e.g. the example id).
};

/// @brief Draws each example as three lines of token cells, input, target and prediction. A predicted
///        token is green where it equals the target at the same position and red otherwise (extra or
///        missing positions count as wrong). The example's note gives "k/T right", and a line under
///        the title gives token accuracy and exact-match rate over all examples.
/// @param examples Examples.
/// @param title Title.
/// @return The diagram.
/// @throws std::invalid_argument If there are no examples or an example has an empty target.
/// @par Example
/// @code
/// const auto d = dm::graphics::plot_token_comparison({{{"a", "b"}, {"b", "a"}, {"b", "b"}, "x"}});
/// std::println("{}", d.to_svg().find("tokens right 50%, exact 0%") != std::string::npos); // true
/// @endcode
/// @see plot_alignment_and_loss()
[[nodiscard]] Diagram plot_token_comparison(const std::vector<TokenSequences>& examples, const std::string& title = "");

/// @brief Share of attention placed on the expected input position, averaged over output positions
///        with an expectation.
/// @param weights T_out rows of T_in attention weights (each row sums to about 1).
/// @param expected Expected input index per output position (−1: none).
/// @return Mean weight on the expected position; NaN if no position has an expectation.
/// @throws std::invalid_argument For mismatched sizes or out-of-range indices.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::alignment_on_expected({{0.75, 0.25}, {0.5, 0.5}}, {0, -1})); // 0.75
/// @endcode
/// @see plot_alignment_and_loss()
[[nodiscard]] double alignment_on_expected(const std::vector<std::vector<double>>& weights, const std::vector<int>& expected);

/// @brief Draws one example: the alignment matrix (outputs down, inputs across, white to dark) with the
///        expected alignment ringed, and the per-token loss as bars, red where the arg-max prediction is wrong.
///
/// Left subtitle: "a% of attention on the expected input" (or the largest weight when no expectation
/// is given). Right subtitle: "k/T right; mean loss L nats".
/// @param weights T_out × T_in attention.
/// @param input_tokens T_in input tokens.
/// @param target_tokens T_out target tokens.
/// @param losses T_out per-token losses.
/// @param correct T_out flags: arg-max equals target.
/// @param expected Expected input per output (empty or −1 entries: none).
/// @param title Layout title.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument For mismatched sizes.
/// @par Example
/// @code
/// const auto l = dm::graphics::plot_alignment_and_loss({{1, 0}, {0, 1}}, {"a", "b"}, {"b", "a"}, {0.1, 2.0}, {true, false}, {1, 0});
/// std::println("{}", l.panel(1).subtitle_text()); // 1/2 right; mean loss 1.05 nats
/// @endcode
/// @see token_losses(), alignment_on_expected()
[[nodiscard]] RLayout plot_alignment_and_loss(const std::vector<std::vector<double>>& weights, const std::vector<std::string>& input_tokens,
                                              const std::vector<std::string>& target_tokens, const std::vector<double>& losses,
                                              const std::vector<bool>& correct, const std::vector<int>& expected = {},
                                              const std::string& title = "");

} // namespace datamunge::graphics
