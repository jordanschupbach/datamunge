#pragma once
/// @file token_distribution.hpp
/// @brief Deterministic temperature/top-k/nucleus filtering and one caller-supplied uniform draw.
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/token_distribution.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace datamunge::nn::models {
/// @brief Owning temperature/top-k/nucleus probability distribution with stable index ties.
///
/// Vectors own their elements. Retained IDs are in descending-logit order with index-order ties;
/// probabilities remain vocabulary-indexed and assign0 to discarded tokens. No RNG or generation
/// history is owned.
///
/// @par Example
/// @code
/// auto distribution=dm::nn::models::FilterTokens({0,0,0,0},1,2,1);
/// @endcode
/// @see FilterTokens(), DrawToken()
struct TokenDistribution {
  std::vector<double> probability; ///< Vocabulary-indexed normalized retained probabilities.
  std::vector<int>    retained;    ///< Kept token IDs, descending logits then ascending IDs.
  double retained_mass; ///< Pre-renormalization mass retained from the original tempered softmax.
};

/// softmax(logits / temperature) restricted to the top_k largest logits (0 =
/// all) and then to the smallest prefix (by logit, ties in index order) whose
/// mass reaches top_p of the available mass; renormalised over what is kept.
/// @brief Compute source stable temperature/top-k/nucleus filtering without drawing a token.
///
/// Does not mutate inputs or own RNG. Ties retain lower token index. Nucleus includes the token
/// crossing its threshold and always retains at least one token. Source cumulative/re-normalization
/// order is preserved.
///
/// @param logits Nonempty finite-or-negative-infinity vocabulary scores; at least one finite entry.
/// @param temperature Finite positive divisor, default1.
/// @param top_k Nonnegative number of highest-ranked tokens;0 keeps all, values above vocabulary
/// keep all.
/// @param top_p Finite cumulative mass fraction in(0,1], default1; applied after top-k relative to
/// its available mass.
/// @return Owned vocabulary probabilities, ordered retained IDs and their original tempered mass.
/// @throws std::invalid_argument Invalid logits, temperature, count or mass threshold.
/// @par Example
/// @code
/// auto
/// d=dm::nn::models::FilterTokens({std::log(.4),std::log(.3),std::log(.2),std::log(.1)},1,0,.6);
/// @endcode
/// @par References
/// - Holtzman et al. (2020), The Curious Case of Neural Text Degeneration,
/// https://arxiv.org/abs/1904.09751 .
/// @see DrawToken()
inline TokenDistribution FilterTokens(
    const std::vector<double>& logits,
    double                     temperature = 1,
    int                        top_k       = 0,
    double                     top_p       = 1) {
  TokenDistribution result{std::vector<double>(logits.size()), std::vector<int>(logits.size()), 0};
  std::size_t kept;
  base::check(datamunge_nn_filter_tokens(logits.data(), logits.size(), temperature, top_k, top_p,
                                       result.probability.data(), result.retained.data(), &kept,
                                       &result.retained_mass));
  result.retained.resize(kept);
  if (kept < logits.size() / 2)
    result.retained.shrink_to_fit();
  return result;
}

/// Inverse-CDF draw: the first index whose cumulative probability exceeds `uniform`.
/// @brief Select one categorical token using an explicit caller-supplied uniform.
///
/// Uses the original cumulative-probability order and final positive-entry fallback for rounding.
/// No engine state is owned or consumed.
///
/// @param p Nonempty finite nonnegative probabilities normalized within source tolerance.
/// @param uniform Finite number in[0,1); caller owns random generation.
/// @return Vocabulary index of the selected positive-mass entry.
/// @throws std::invalid_argument Invalid probabilities, normalization or uniform.
/// @par Example
/// @code
/// auto token=dm::nn::models::DrawToken({.4,.3,.2,.1},.8);
/// @endcode
/// @see FilterTokens()
inline int DrawToken(const std::vector<double>& p, double uniform) {
  int token;
  base::check(datamunge_nn_draw_token(p.data(), p.size(), uniform, &token));
  return token;
}

/// @brief Draw a token by visiting the retained IDs in ranked order.
/// Use this function to replay a sampler that accumulates the most likely
/// tokens first. DrawToken() visits vocabulary indices in order.
/// @param distribution The filtered token distribution returned by FilterTokens().
/// @param uniform Finite number in [0, 1).
/// @return The selected vocabulary index.
/// @throws std::invalid_argument Invalid probabilities, retained IDs or uniform.
/// @code
/// auto d = dm::nn::models::FilterTokens({0.0, 1.0, 2.0}, 1.0, 2);
/// auto token = dm::nn::models::DrawRankedToken(d, 0.25);
/// @endcode
inline int DrawRankedToken(const TokenDistribution& distribution, double uniform) {
  int token;
  base::check(datamunge_nn_draw_ranked_token(distribution.probability.data(), distribution.probability.size(),
                                           distribution.retained.data(), distribution.retained.size(), uniform, &token));
  return token;
}

/// Largest logit (lowest index on ties).
/// @brief Return the first highest-scoring finite token with source tie order.
///
/// @param logits Nonempty finite-or-negative-infinity scores with at least one finite entry.
/// @return Lowest vocabulary index among the maxima.
/// @throws std::invalid_argument Invalid or all-negative-infinity scores.
/// @par Example
/// @code
/// auto token=dm::nn::models::GreedyToken({0,1,1});
/// @endcode
/// @see FilterTokens()
inline int GreedyToken(const std::vector<double>& logits) {
  int token;
  base::check(datamunge_nn_greedy_token(logits.data(), logits.size(), &token));
  return token;
}

/// @brief Caller-owned history-to-logits callable for report-owned decoding/search loops.
/// @par Example
/// @code
/// dm::nn::models::TokenPredictor predict=[](const std::vector<int>& history){return std::vector<double>{0,0};};
/// @endcode
/// @see FilterTokens()
using TokenPredictor = std::function<std::vector<double>(const std::vector<int>&)>;

} // namespace datamunge::nn::models
