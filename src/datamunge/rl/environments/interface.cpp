/// @file interface.cpp
/// @brief Owning C++ adapters over borrowed native environment operation tables.
#include <datamunge/rl/environments/interface.hpp>

namespace datamunge::rl::environments {

Obs interface_detail::copy_coordinates(datamunge_cvec_f32 values) {
  if (values.size && !values.data)
    throw std::invalid_argument("invalid environment coordinates");
  Obs result(values.size);
  for (size_t i = 0; i < values.size; ++i)
    result[i] = datamunge_cvec_f32_get(values, i);
  return result;
}

std::string interface_detail::copy_text(datamunge_text text) {
  return text.size ? std::string(text.data, text.size) : std::string{};
}

datamunge_rl_Env BorrowedEnv::get() noexcept {
  static constexpr datamunge_rl_EnvOps ops{
      seed, reset, step, action_space, obs_size, max_steps, name, render, action_names};
  return {this, &ops};
}

datamunge_rl_TabularEnv BorrowedEnv::tabular() noexcept {
  static constexpr datamunge_rl_TabularEnvOps ops{num_states, state, transitions};
  return {get(), tabular_ ? &ops : nullptr};
}

datamunge_status BorrowedEnv::seed(void* self, uint64_t value) {
  return base::guard([&] { static_cast<BorrowedEnv*>(self)->env_.Seed(value); });
}

datamunge_status BorrowedEnv::reset(void* self, datamunge_cvec_f32* obs) {
  return base::guard([&] {
    auto& bridge        = *static_cast<BorrowedEnv*>(self);
    bridge.observation_ = bridge.env_.reset();
    *obs                = base::cview(bridge.observation_);
  });
}

datamunge_status
BorrowedEnv::step(void* self, datamunge_rl_Action action, datamunge_rl_StepResult* result) {
  return base::guard([&] {
    auto&  bridge = *static_cast<BorrowedEnv*>(self);
    Action input;
    input.discrete      = action.discrete;
    input.continuous    = interface_detail::copy_coordinates(action.continuous);
    auto next           = bridge.env_.step(input);
    bridge.observation_ = std::move(next.obs);
    *result = {base::cview(bridge.observation_), next.reward, next.terminated, next.truncated};
  });
}

datamunge_status BorrowedEnv::action_space(const void* self, datamunge_rl_ActionSpace* value) {
  return base::guard([&] {
    const auto& bridge = *static_cast<const BorrowedEnv*>(self);
    bridge.space_      = bridge.env_.action_space();
    *value             = interface_detail::native_view(bridge.space_);
  });
}

datamunge_status BorrowedEnv::obs_size(const void* self, int* value) {
  return base::guard([&] { *value = static_cast<const BorrowedEnv*>(self)->env_.obs_size(); });
}

datamunge_status BorrowedEnv::max_steps(const void* self, int* value) {
  return base::guard([&] { *value = static_cast<const BorrowedEnv*>(self)->env_.max_steps(); });
}

datamunge_status BorrowedEnv::name(const void* self, datamunge_text* text) {
  return base::guard([&] {
    const auto& bridge = *static_cast<const BorrowedEnv*>(self);
    bridge.text_       = bridge.env_.name();
    *text              = base::text(bridge.text_);
  });
}

datamunge_status BorrowedEnv::render(const void* self, datamunge_text* text) {
  return base::guard([&] {
    const auto& bridge = *static_cast<const BorrowedEnv*>(self);
    bridge.text_       = bridge.env_.render();
    *text              = base::text(bridge.text_);
  });
}

datamunge_status BorrowedEnv::action_names(const void* self, datamunge_rl_ActionNames* names) {
  return base::guard([&] {
    const auto& bridge = *static_cast<const BorrowedEnv*>(self);
    bridge.labels_     = bridge.env_.action_names();
    bridge.name_views_.clear();
    bridge.name_views_.reserve(bridge.labels_.size());
    for (const auto& label : bridge.labels_)
      bridge.name_views_.push_back(base::text(label));
    *names = {bridge.name_views_.data(), bridge.name_views_.size()};
  });
}

datamunge_status BorrowedEnv::num_states(const void* self, int* value) {
  return base::guard(
      [&] { *value = static_cast<const BorrowedEnv*>(self)->tabular_->num_states(); });
}

datamunge_status BorrowedEnv::state(const void* self, int* value) {
  return base::guard([&] { *value = static_cast<const BorrowedEnv*>(self)->tabular_->state(); });
}

datamunge_status
BorrowedEnv::transitions(const void* self, int state, int action, datamunge_rl_TransitionRow* row) {
  return base::guard([&] {
    const auto& bridge   = *static_cast<const BorrowedEnv*>(self);
    const auto  outcomes = bridge.tabular_->transitions(state, action);
    bridge.row_.clear();
    bridge.row_.reserve(outcomes.size());
    for (const auto& transition : outcomes)
      bridge.row_.push_back(
          {transition.prob, transition.next_state, transition.reward, transition.terminal});
    *row = {bridge.row_.data(), bridge.row_.size()};
  });
}

int NativeTabularEnv::num_states() const {
  int size = 0;
  interface_detail::check(datamunge_rl_TabularEnv_num_states(model_, &size));
  return size;
}

int NativeTabularEnv::state() const {
  int state = 0;
  interface_detail::check(datamunge_rl_TabularEnv_state(model_, &state));
  return state;
}

std::vector<Transition> NativeTabularEnv::transitions(int state, int action) const {
  datamunge_rl_TransitionRow row{};
  interface_detail::check(datamunge_rl_TabularEnv_transitions(model_, state, action, &row));
  std::vector<Transition> result;
  result.reserve(row.size);
  for (size_t i = 0; i < row.size; ++i) {
    const auto& transition = row.data[i];
    result.push_back(
        {transition.prob, transition.next_state, transition.reward, transition.terminal});
  }
  return result;
}

} // namespace datamunge::rl::environments
