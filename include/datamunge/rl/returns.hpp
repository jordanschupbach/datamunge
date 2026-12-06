#pragma once
/// @file returns.hpp
/// @brief Source-order host return/GAE calculations and explicit env-major rollout data.
#include <datamunge/rl/returns.h>

#include <algorithm>
#include <cmath>
#include <datamunge/base/bridge.hpp>
#include <datamunge/rl/environments/interface.hpp>
#include <type_traits>
/// @brief Explicit source-order target calculations and owning env-major rollout data.
namespace datamunge::rl::returns {
/// @brief Internal return-sequence validation.
namespace return_detail {

/// @brief Translate an input validation failure to its original exception.
inline void check_input(datamunge_status status) {
  if (status != DATAMUNGE_OK)
    base::check(status);
}

/// @brief Validate finite aligned rewards, binary terminality and discount.
///
/// @param rewards At most16million finite Float32 entries, possibly empty.
/// @param done Equal-length binary terminal flags.
/// @param gamma Finite discount in[0,1].
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par References
/// - Sutton and Barto (2018), Chapter13, http://incompleteideas.net/book/the-book-2nd.html;
/// Schulman et al. (2016), Generalized Advantage Estimation, https://arxiv.org/abs/1506.02438 .
inline void
Trajectory(const std::vector<float>& rewards, const std::vector<float>& done, float gamma) {
  check_input(datamunge_rl_returns_check_trajectory_impl(
      base::cview(rewards), base::cview(done), gamma, true));
}
/// @brief Bridge borrowed C++ row storage and append copies to the owning output vector.
template<class Step>
struct RolloutCopy {
  const std::vector<std::vector<Step>>& batches; ///< Borrowed environment-major input.
  std::vector<Step>                     output;  ///< Independent copies of the flattened steps.

  /// @brief Borrow the stored batch at the requested environment index.
  static datamunge_rl_RolloutBatch read(void* user, std::size_t environment) {
    const auto& batch = static_cast<RolloutCopy*>(user)->batches[environment];
    return {batch.data(), batch.size()};
  }

  /// @brief Append the requested batch, preserving any exception from copying the steps.
  static datamunge_status append(void* user, datamunge_rl_RolloutBatch batch, std::size_t offset) {
    auto&       output = static_cast<RolloutCopy*>(user)->output;
    const auto* begin  = static_cast<const Step*>(batch.data);
    if constexpr (std::is_same_v<Step, int>)
      std::copy_n(begin, batch.size, output.data() + offset);
    else
      output.insert(output.end(), begin, begin + batch.size);
    return DATAMUNGE_OK;
  }

  /// @brief Flatten stored batches through the native traversal.
  static std::vector<Step> flatten(const std::vector<std::vector<Step>>& batches) {
    RolloutCopy copy{batches, {}};
    std::size_t steps = 0;
    for (const auto& batch : batches) {
      if (batch.size() > copy.output.max_size() - steps)
        throw std::length_error("rollout flatten size overflow");
      steps += batch.size();
    }
    if constexpr (std::is_same_v<Step, int>)
      copy.output.resize(steps);
    else
      copy.output.reserve(steps);
    return_detail::check_input(
        datamunge_rl_returns_rollout_flatten_impl(batches.size(), read, append, &copy));
    return std::move(copy.output);
  }
};

} // namespace return_detail

/// @brief Compute source-rounded backward discounted returns with an explicit bootstrap.
///
/// No autograd path to host vectors. Inputs unchanged. Terminality resets the backward recurrence;
/// callers must split episodes/provide correct final-state bootstraps at time limits.
///
/// @param r Finite Float32 rewards[T], T at most16million, possibly empty.
/// @param done Aligned binary terminal flags; time-limit truncation uses0.
/// @param gamma Finite discount in[0,1].
/// @param bootstrap Finite state value after the final transition, default0.
/// @return Independent Float32 returns[T]; G_t=r_t+gamma*(1-done_t)*G_(t+1).
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par Example
/// @code
/// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
/// auto values=dm::rl::returns::DiscountedReturns({1,1,1},{0,0,1},.5f);
/// @endcode
/// @par References
/// - Sutton and Barto (2018), Chapter13, http://incompleteideas.net/book/the-book-2nd.html;
/// Schulman et al. (2016), Generalized Advantage Estimation, https://arxiv.org/abs/1506.02438 .
/// @see Gae()
inline std::vector<float> DiscountedReturns(
    const std::vector<float>& r,
    const std::vector<float>& done,
    float                     gamma,
    float                     bootstrap = 0.f) {
  const auto rewards = base::cview(r), terminals = base::cview(done);
  return_detail::check_input(
      datamunge_rl_returns_check_trajectory_impl(rewards, terminals, gamma, true));
  return_detail::check_input(datamunge_rl_returns_check_bootstrap_impl(bootstrap));
  std::vector<float> result(r.size());
  datamunge_rl_returns_discounted_scan_impl(
      rewards, terminals, gamma, bootstrap, base::view(result));
  return result;
}

// Generalized advantage estimation (Schulman et al. 2016) for one
// trajectory: delta_t = r_t + gamma (1 - done_t) V(s_{t+1}) - V(s_t),
// A_t = delta_t + gamma lambda (1 - done_t) A_{t+1}; returns = A + V.

/// @brief Compute source Float32 generalized advantages and bootstrapped return targets.
///
/// delta_t=r_t+gamma*(1-done_t)*v_next-v_t; A_t=delta_t+gamma*lam*(1-done_t)*A_(t+1).
/// Returns are A+v. Validation occurs before output assignment; outputs are resized to T.
/// Host inputs have no autograd path; callers control trajectory splitting and stopped target
/// conversion. A truncation uses done0 but still requires its actual final-state bootstrap, not an
/// auto-reset state.
///
/// @param r Finite Float32 rewards[T], possibly empty.
/// @param v Aligned finite pre-step values[T].
/// @param done Aligned binary actual-terminal flags[T].
/// @param next_v Finite bootstrap value after the final transition.
/// @param gamma Finite discount in[0,1].
/// @param lam Finite trace parameter in[0,1].
/// @param adv Non-null output vector, distinct from ret and all input vectors.
/// @param ret Non-null output vector, distinct from adv and all inputs.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par Example
/// @code
/// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
/// std::vector<float>adv,ret;dm::rl::returns::Gae({1,1},{.2f,.3f},{0,1},0,.9f,.95f,&adv,&ret);
/// @endcode
/// @par References
/// - Sutton and Barto (2018), Chapter13, http://incompleteideas.net/book/the-book-2nd.html;
/// Schulman et al. (2016), Generalized Advantage Estimation, https://arxiv.org/abs/1506.02438 .
/// @see DiscountedReturns()
inline void Gae(
    const std::vector<float>& r,
    const std::vector<float>& v,
    const std::vector<float>& done,
    float                     next_v,
    float                     gamma,
    float                     lam,
    std::vector<float>*       adv,
    std::vector<float>*       ret) {
  const auto rewards = base::cview(r), values = base::cview(v), terminals = base::cview(done);
  return_detail::check_input(
      datamunge_rl_returns_check_trajectory_impl(rewards, terminals, gamma, true));
  const bool valid = adv && ret && adv != ret && adv != &r && adv != &v && adv != &done &&
                     ret != &r && ret != &v && ret != &done;
  return_detail::check_input(
      datamunge_rl_returns_check_gae_impl(r.size(), values, next_v, lam, valid));
  adv->assign(r.size(), 0.f);
  ret->assign(r.size(), 0.f);
  datamunge_rl_returns_gae_scan_impl(
      rewards, values, terminals, next_v, gamma, lam, base::view(*adv), base::view(*ret));
}

/// @brief Owning env-major trajectory data; the caller supplies and collects every field.
/// @details No sampler or collection loop. Flat methods concatenate stored rows as-is, without
/// validating descriptors or interpreting terminal/time-limit boundaries. Host copies are
/// independent.
struct Rollout {
  int n_envs  = 0; ///< Caller-provided environment count descriptor.
  int n_steps = 0; ///< Caller-provided per-environment horizon descriptor.
  std::vector<std::vector<environments::Obs>> obs; ///< Owning observations[env][t][feature].
  std::vector<std::vector<int>>               act; ///< Owning actions[env][t].
  std::vector<std::vector<float>>             rew; ///< Owning rewards[env][t].
  std::vector<std::vector<float>>
      done; ///< Owning terminal flags[env][t]; truncation convention is caller-controlled.
  std::vector<std::vector<float>> val;      ///< Owning pre-step value estimates[env][t].
  std::vector<std::vector<float>> logp;     ///< Owning recorded action log-probabilities[env][t].
  std::vector<environments::Obs>  last_obs; ///< Caller-supplied post-rollout observations[env].
  std::vector<float>              last_val; ///< Caller-supplied post-rollout bootstrap values[env].
  // Flatten in env-major order.

  /// @brief Copy stored observation rows in env-major order.
  ///
  /// @return Owning concatenation; raggedness is preserved for downstream validation.
  /// @par Example
  /// @code
  /// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
  /// dm::rl::returns::Rollout ro;ro.obs={{{1},{2}},{{3}}};auto rows=ro.FlatObs();
  /// @endcode
  /// @par References
  /// - Sutton and Barto (2018), Chapter13, http://incompleteideas.net/book/the-book-2nd.html;
  /// Schulman et al. (2016), Generalized Advantage Estimation, https://arxiv.org/abs/1506.02438 .
  /// @see FlatAct()
  std::vector<environments::Obs> FlatObs() const {
    return return_detail::RolloutCopy<environments::Obs>::flatten(obs);
  }

  /// @brief Copy stored action rows in env-major order.
  ///
  /// @return Owning concatenation; no action range validation.
  /// @par Example
  /// @code
  /// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
  /// dm::rl::returns::Rollout ro;ro.act={{0,1},{2}};auto actions=ro.FlatAct();
  /// @endcode
  /// @par References
  /// - Sutton and Barto (2018), Chapter13, http://incompleteideas.net/book/the-book-2nd.html;
  /// Schulman et al. (2016), Generalized Advantage Estimation, https://arxiv.org/abs/1506.02438 .
  /// @see FlatObs()
  std::vector<int> FlatAct() const { return return_detail::RolloutCopy<int>::flatten(act); }
};

} // namespace datamunge::rl::returns
