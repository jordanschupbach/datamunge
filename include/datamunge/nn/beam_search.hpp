#pragma once

/// @file beam_search.hpp
/// @brief Bounded autoregressive decoding with independent hypothesis states.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/beam_search.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::nn {

/// @brief A ranked prefix and the decoder state before consuming its last token.
/// @tparam State Copyable decoder state type.
template<class State>
struct BeamHypothesis {
  std::vector<int> tokens;        ///< Emitted tokens, excluding BOS and including EOS if reached.
  double log_probability = 0.0;  ///< Sum of the normalized log probabilities.
  State state;                   ///< State used to expand this prefix if it has not ended.
};

/// @brief Decode up to a cap with stable cumulative log probabilities.
/// Finished paths keep their scores and compete with unfinished paths at
/// each depth. Equal scores are ordered lexicographically by token IDs.
/// @tparam State Copyable decoder state type.
/// @tparam Decode Caller-provided decoder callable.
/// @param initial Initial state, before consuming BOS.
/// @param bos Token passed to the first decoder call.
/// @param eos Terminal token ID in the decoder vocabulary.
/// @param width Positive number of hypotheses to retain per step.
/// @param max_steps Positive maximum number of output tokens.
/// @param decode Callable taking the previous token and parent hypothesis, returning
/// a pair containing the next state and a vector of finite logits.
/// @return Up to width hypotheses in decreasing score order.
/// @throws std::invalid_argument Invalid bounds, EOS ID or decoder logits.
/// @code
/// auto beams = dm::nn::BeamSearch(0, 2, 1, 3, 5, [](int, const auto& parent) {
///   return std::pair{parent.state + 1, std::vector<double>{0.0, 1.0}};
/// });
/// @endcode
template<class State, class Decode>
std::vector<BeamHypothesis<State>> BeamSearch(
    State initial, int bos, int eos, int width, int max_steps, Decode decode) {
  if (width <= 0 || max_steps <= 0 || eos < 0) {
    throw std::invalid_argument("beam width, step cap or EOS");
  }
  using Hypothesis = BeamHypothesis<State>;
  struct Context {
    std::remove_reference_t<Decode>* decoder;
    std::vector<Hypothesis> beam;
    std::vector<Hypothesis> candidates;
  } context{std::addressof(decode), {{{}, 0.0, std::move(initial)}}, {}};

  const auto read = [](void* user, std::size_t parent, datamunge_nn_BeamPrefix* out) noexcept {
    const auto& hypothesis = static_cast<Context*>(user)->beam[parent];
    *out = {hypothesis.tokens.data(), hypothesis.tokens.size(), hypothesis.log_probability};
    return DATAMUNGE_OK;
  };
  const auto expand = [](void* user, std::size_t index, int last,
                         datamunge_nn_BeamEmit emit, void* expansion) noexcept {
    return base::guard([&] {
      auto& ctx = *static_cast<Context*>(user);
      const auto& parent = ctx.beam[index];
      auto [state, logits] = (*ctx.decoder)(last, parent);
      auto add = [&](int token, double score) {
        auto prefix = parent.tokens;
        prefix.push_back(token);
        ctx.candidates.push_back({std::move(prefix), score, state});
      };
      const auto append = [](void* payload, int token, double score) noexcept {
        return base::guard([&] { (*static_cast<decltype(add)*>(payload))(token, score); });
      };
      if constexpr (std::is_convertible_v<decltype(logits.data()), const double*>) {
        return emit(expansion, logits.data(), logits.size(), append, &add);
      } else {
        const std::vector<double> converted(logits.begin(), logits.end());
        return emit(expansion, converted.data(), converted.size(), append, &add);
      }
    });
  };
  const auto carry = [](void* user, std::size_t parent) noexcept {
    return base::guard([&] {
      auto& ctx = *static_cast<Context*>(user);
      ctx.candidates.push_back(ctx.beam[parent]);
    });
  };
  const auto select = [](void* user, const std::size_t* indices, std::size_t count) noexcept {
    return base::guard([&] {
      auto& ctx = *static_cast<Context*>(user);
      std::vector<Hypothesis> next;
      next.reserve(count);
      for (std::size_t i = 0; i < count; ++i)
        next.push_back(std::move(ctx.candidates[indices[i]]));
      ctx.candidates.clear();
      ctx.beam = std::move(next);
    });
  };
  base::check(datamunge_nn_beam_search(bos, eos, width, max_steps, read, expand, carry, select, &context));
  return std::move(context.beam);
}

}  // namespace datamunge::nn
