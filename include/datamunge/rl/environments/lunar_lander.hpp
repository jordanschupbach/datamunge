#pragma once
/// @file lunar_lander.hpp
/// @brief Source point-mass lunar landing with semi-implicit Euler and explicit reward shaping.
#include <datamunge/rl/environments/lunar_lander.h>

#include <cmath>
#include <datamunge/rl/environments/interface.hpp>
#include <string>
#include <vector>
namespace datamunge::rl::environments {
/// @brief Source simplified lunar-landing environment with point-mass rotational physics.
///
/// Eight Float32 observation coordinates are x,y,vx,vy,angle,angular velocity and two identical
/// ground contacts. Semi-implicit Euler uses dt.02, gravity1.6 and source thrust/fuel constants.
/// This is not Box2D/Gym physics. Copies own state/RNG; callers synchronize mutation. No
/// episode/controller loop is owned.
///
/// @par Example
/// @code
/// dm::rl::environments::LunarLander env;auto start=env.reset(0);auto next=env.step(0);
/// @endcode
/// @par References
/// - Gymnasium LunarLander reward/interface reference,
/// https://gymnasium.farama.org/environments/box2d/lunar_lander/ ; source hand-written point-mass
/// protocol retained.
/// @see EnvBase, State
class LunarLander : public EnvBase {
 public:
  /// @brief Initialize a native landing task and optional episode cap.
  ///
  /// @param max_steps Nonnegative nonterminal step limit, default1000;0 disables the limit.
  /// @throws std::invalid_argument The episode limit is negative.
  /// @par Example
  /// @code
  /// dm::rl::environments::LunarLander env;auto start=env.reset(0);auto next=env.step(0);
  /// @endcode
  /// @see EnvBase
  explicit LunarLander(int max_steps = 1000) : EnvBase(max_steps) {}
  /// @brief Read the source task name.
  ///
  /// @return LunarLander.
  /// @see LunarLander
  std::string name() const override { return "LunarLander"; }
  /// @brief Read the flattened observation width.
  ///
  /// @return Eight scalar coordinates.
  /// @see LunarLander
  int obs_size() const override { return DATAMUNGE_RL_LUNAR_OBS_SIZE; }
  /// @brief Read the discrete thruster action descriptor.
  ///
  /// @return Four actions: no-op,left,main,right.
  /// @see LunarLander
  ActionSpace action_space() const override {
    return ActionSpace::Discrete(datamunge_rl_lunar_actions_impl().n);
  }
  /// @brief Read thruster names in index order.
  ///
  /// @return Owned four-name vector.
  /// @see LunarLander
  std::vector<std::string> action_names() const override {
    return {"no-op", "left thruster", "main engine", "right thruster"};
  }

  /// @brief Owned Float32 physical coordinates and source terminal flags.
  ///
  /// @par Example
  /// @code
  /// dm::rl::environments::LunarLander env;env.reset(0);const auto& state=env.state();
  /// @endcode
  /// @see state()
  struct State {
    float x;                ///< Horizontal position, pad centered at0.
    float y;                ///< Height above ground.
    float vx;               ///< Horizontal velocity.
    float vy;               ///< Vertical velocity.
    float angle;            ///< Orientation in radians.
    float angular_velocity; ///< Angular velocity in radians per source time unit.
    bool  landed  = false;  ///< True after a gentle pad touchdown.
    bool  crashed = false;  ///< True after unsafe touchdown or leaving source bounds.
  };
  /// @brief Borrow the current physical state.
  ///
  /// @return Reference valid for owner lifetime; changes on reset/step.
  /// @see LunarLander
  const State& state() const { return s_; }
  // The action of the last step (0 noop, 1 left thruster, 2 main engine, 3 right thruster).
  /// @brief Read the most recently applied action.
  ///
  /// @return Discrete action0..3;0 after reset.
  /// @see LunarLander
  int last_action() const { return last_action_; }

  /// @brief Reset with source uniform draws and initialize shaping potential.
  ///
  /// @return Owning eight-coordinate observation; consumes the owned continuing RNG.
  /// @par Example
  /// @code
  /// dm::rl::environments::LunarLander env;auto start=env.reset(0);auto next=env.step(0);
  /// @endcode
  /// @see LunarLander
  Obs Reset() override {
    BeginEpisode();
    datamunge_rl_lunar_reset_impl(
        &s_, this, [](LunarLander* self, float lo, float hi) { return self->Uniform(lo, hi); });
    last_action_  = 0;
    prev_shaping_ = datamunge_rl_lunar_shaping_impl(&s_);
    return ObsNow();
  }

  /// @brief Advance source physics, shaping and independent episode-end flags.
  ///
  /// A gentle touchdown has |vy|<.5, |vx|<.5 and |angle|<.3, and requires |x|<=.25 for landing.
  /// Landing adds100; crash subtracts100. Terminal steps short-circuit CountStep as in source. No
  /// automatic reset is performed.
  ///
  /// @param action Discrete thruster index0..3; validated before mutation.
  /// @return Owning next observation, shaped reward minus fuel, terminal/truncated flags.
  /// @throws std::invalid_argument Action descriptor is incompatible or out of range.
  /// @par Example
  /// @code
  /// dm::rl::environments::LunarLander env;auto start=env.reset(0);auto next=env.step(0);
  /// @endcode
  /// @see EnvBase::CountStep()
  StepResult step(const Action& action) override {
    interface_detail::check(datamunge_rl_env_validate_action_impl(
        datamunge_rl_lunar_actions_impl(), {action.discrete, base::cview(action.continuous)}));
    last_action_      = action.discrete;
    const auto native = datamunge_rl_lunar_step_impl(&s_, last_action_, &prev_shaping_);
    StepResult result;
    result.reward     = native.reward;
    result.terminated = native.terminated;
    result.truncated  = !result.terminated && CountStep();
    result.obs        = ObsNow();
    return result;
  }

  /// @brief Rasterize current state into a compact ASCII landing view.
  ///
  /// @return Owned21-column by11-row string with a newline per row.
  /// @par Example
  /// @code
  /// dm::rl::environments::LunarLander env;auto start=env.reset(0);auto next=env.step(0);
  /// @endcode
  /// @see LunarLander
  std::string render() const override {
    std::string result(DATAMUNGE_RL_LUNAR_RENDER_SIZE, ' ');
    datamunge_rl_lunar_render_impl(&s_, result.data());
    return result;
  }

 private:
  /// @brief Pack the source observation from current physical state.
  ///
  /// @return Owning eight Float32 coordinates with identical leg contacts.
  /// @see LunarLander
  Obs ObsNow() const {
    Obs result(DATAMUNGE_RL_LUNAR_OBS_SIZE);
    datamunge_rl_lunar_observe_impl(&s_, result.data());
    return result;
  }
  State s_{};              ///< Owned physical/terminal state.
  int   last_action_  = 0; ///< Last source thruster index.
  float prev_shaping_ = 0; ///< Previous potential used for reward differences.
};

} // namespace datamunge::rl::environments
