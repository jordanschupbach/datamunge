#pragma once
/// @file hmm_plots.hpp
/// @brief Hidden Markov model graphics: state-transition diagram, decoding plot (observations,
///        Viterbi path and posterior state probabilities) and forward/Viterbi trellis. All take
///        plain matrices, so any discrete-state model (discrete or Gaussian emissions) can use them.

#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::algorithms {

/// @brief Draws a state-transition diagram: one circle per state (name and an optional emission
///        summary inside), arrows i → j labelled with P(j | i) and widened in proportion, and a
///        self-loop on the outside of each state with positive stay probability.
///
/// States sit on a circle (left to right for two). Opposite arrows between a pair are offset
/// so both stay readable. Transitions below @p min_probability are omitted and counted in a
/// footnote.
/// @param transition N × N row-stochastic matrix, A[i][j] = P(next j | current i).
/// @param names One name per state (empty uses "state 0", "state 1", …).
/// @param emission One summary line (or lines separated by '\n') per state, e.g. "mean 1.2, sd 0.4"; empty for none.
/// @param initial Optional initial distribution shown as a small "start" arrow label per state (empty for none).
/// @param min_probability Smallest transition drawn.
/// @return The diagram.
/// @throws std::invalid_argument If the matrix is not square, a row does not sum to 1 within 1e-6, an entry is negative, or a label vector has the wrong length.
/// @par Example
/// @code
/// const auto d = dm::algorithms::hmm_state_diagram({{0.9, 0.1}, {0.2, 0.8}}, {"hot", "cold"});
/// std::println("{}", d.to_svg().find("0.90") != std::string::npos); // true
/// @endcode
/// @par References
/// - L. R. Rabiner (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proc. IEEE 77, 257–286. https://doi.org/10.1109/5.18626
/// @see plot_hmm_decoding(), hmm_trellis_diagram()
[[nodiscard]] graphics::Diagram hmm_state_diagram(const std::vector<std::vector<double>>& transition, const std::vector<std::string>& names = {},
                                                  const std::vector<std::string>& emission = {}, const std::vector<double>& initial = {},
                                                  double min_probability = 0.01);

/// @brief Draws observations coloured by the decoded state above the posterior probability of
///        each state over time.
///
/// Top subtitle: "Viterbi path: S segments; agrees with the posterior argmax at P% of steps" (one decimal),
/// plus "; matches the true states at Q%" when @p truth is given. Bottom subtitle: "N of T steps
/// have max posterior below 0.9".
/// @param observations One value per time step (symbol indices may be passed as doubles).
/// @param posterior T × K smoothed state probabilities (rows sum to 1).
/// @param path Decoded state per step (e.g. Viterbi), each < K.
/// @param names One name per state (empty uses "state 0", …).
/// @param truth Optional true state per step (empty for none).
/// @return A 2 × 1 layout.
/// @throws std::invalid_argument If lengths disagree, T is zero, or a state index is out of range.
/// @par Example
/// @code
/// const auto l = dm::algorithms::plot_hmm_decoding({0, 0, 5}, {{1, 0}, {0.6, 0.4}, {0, 1}}, {0, 0, 1});
/// std::println("{}", l.panel(1).subtitle_text()); // 1 of 3 steps have max posterior below 0.9
/// @endcode
/// @see hmm_state_diagram()
[[nodiscard]] graphics::RLayout plot_hmm_decoding(const std::vector<double>& observations, const std::vector<std::vector<double>>& posterior,
                                                  const std::vector<std::size_t>& path, const std::vector<std::string>& names = {},
                                                  const std::vector<std::size_t>& truth = {});

/// @brief Draws a trellis: one column per time step and one node per state, each node showing
///        its score (for example the Viterbi log δ or a forward α), every possible transition
///        faintly, each node's surviving predecessor edge in grey, and @p path in red.
///
/// For a forward lattice pass an empty @p predecessor (no survivor edges) and optionally an
/// empty @p path.
/// @param scores T × N node scores.
/// @param predecessor T × N best predecessor of each node (row 0 ignored), or empty.
/// @param path Highlighted state sequence of length T, or empty.
/// @param names One name per state (empty uses "state 0", …).
/// @param observations One label per time step shown above its column (empty uses "t = 0", …).
/// @param digits Decimals for the node scores.
/// @return The diagram.
/// @throws std::invalid_argument If shapes disagree, T or N is zero, or an index is out of range.
/// @par Example
/// @code
/// const auto d = dm::algorithms::hmm_trellis_diagram({{-1.0, -2.0}, {-1.5, -3.25}}, {{0, 0}, {0, 0}}, {0, 0});
/// std::println("{}", d.to_svg().find("-3.25") != std::string::npos); // true
/// @endcode
/// @par References
/// - G. D. Forney (1973). The Viterbi algorithm. Proc. IEEE 61, 268–278. https://doi.org/10.1109/PROC.1973.9030
/// @see hmm_state_diagram(), viterbi_work()
[[nodiscard]] graphics::Diagram hmm_trellis_diagram(const std::vector<std::vector<double>>& scores, const std::vector<std::vector<std::size_t>>& predecessor,
                                                    const std::vector<std::size_t>& path, const std::vector<std::string>& names = {},
                                                    const std::vector<std::string>& observations = {}, int digits = 2);

} // namespace datamunge::algorithms
