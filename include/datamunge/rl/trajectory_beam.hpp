/// @file
/// @brief Reward-ranked autoregressive planning over trajectory tokens.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::rl {

/// @brief Plan action–reward–state triples using an autoregressive token predictor.
///
/// Expand each action in the beam and greedily complete its reward and
/// successor tokens. Rank by discounted predicted reward, breaking ties
/// by the sum of token log likelihoods normalized within each token type.
/// Exact ties preserve expansion order.
/// @param history Nonempty observed token prefix.
/// @param actions Permitted action token IDs.
/// @param states Permitted successor token IDs.
/// @param rewards Consecutive reward magnitudes, indexed from reward_offset.
/// @param reward_offset Token ID of the first reward magnitude.
/// @param predict Callback returning next-token logits indexed by token ID.
/// @param horizon Positive number of planned transitions.
/// @param width Positive beam width.
/// @param discount Finite discount in [0,1], default 0.95.
/// @return Planned token suffix, beginning with the chosen action token.
/// @throws std::invalid_argument Invalid planner options or invalid candidate logits.
/// @par Example
/// @code
/// const std::array history{0},states{0};
/// const std::array actions{1,2};
/// const std::array rewards{0.,1.};
/// const auto plan=dm::rl::trajectory_beam_plan(history,actions,states,rewards,3,
///     [](auto){return std::vector<float>{0,1,0,0,1};},1,2);
/// std::print("{}\n",plan.front()); // 1
/// @endcode
/// @par References
/// - Janner, Li and Levine (2021), Offline Reinforcement Learning as One Big Sequence Modeling Problem.
///   https://arxiv.org/abs/2106.02039
std::vector<int> trajectory_beam_plan(std::span<const int> history,std::span<const int> actions,
    std::span<const int> states,std::span<const double> rewards,int reward_offset,
    const std::function<std::vector<float>(std::span<const int>)>& predict,
    int horizon,std::size_t width,double discount=.95);

} // namespace datamunge::rl
