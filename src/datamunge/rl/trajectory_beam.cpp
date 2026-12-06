/// @file trajectory_beam.cpp
/// @brief Adapt the C++ logit callback and owned result to the native trajectory beam.
#include <datamunge/rl/trajectory_beam.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/rl/trajectory_beam.hpp>

namespace datamunge::rl {

/// @brief Callbacks borrowing the caller's predictor and retaining one output vector.
namespace {

/// @brief Adapt vector output to a borrow valid until the next predictor call.
struct Predictor {
  const std::function<std::vector<float>(std::span<const int>)>& fn; ///< Borrowed predictor.
  std::vector<float> logits;                                         ///< Most recent prediction.

  /// @brief Predict one prefix and prevent exception unwinding across the C stack.
  static datamunge_status
  run(void* user, const int32_t* tokens, std::size_t count, datamunge_cvec_f32* logits) {
    return base::guard([&] {
      auto& self = *static_cast<Predictor*>(user);
      auto  next = self.fn(std::span<const int>(tokens, count));
      self.logits.swap(next);
      *logits = base::cview(self.logits);
    });
  }
};

} // namespace

std::vector<int> trajectory_beam_plan(
    std::span<const int>                                           history,
    std::span<const int>                                           actions,
    std::span<const int>                                           states,
    std::span<const double>                                        rewards,
    int                                                            reward_offset,
    const std::function<std::vector<float>(std::span<const int>)>& predict,
    int                                                            horizon,
    std::size_t                                                    width,
    double                                                         discount) {
  Predictor  context{predict, {}};
  int32_t*   result = nullptr;
  const auto status = datamunge_rl_trajectory_beam_plan(
      base::cview(history),
      base::cview(actions),
      base::cview(states),
      base::cview(rewards),
      reward_offset,
      predict ? Predictor::run : nullptr,
      &context,
      horizon,
      width,
      discount,
      &result);
  const base::CBuffer<int32_t> owned(result);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return {owned.get(), owned.get() + static_cast<std::size_t>(horizon) * 3};
}

} // namespace datamunge::rl
