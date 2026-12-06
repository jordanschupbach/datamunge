/// @file vector.cpp
/// @brief Adapt owning C++ environments and result rows to the native vector dispatcher.
#include <algorithm>
#include <datamunge/rl/environments/vector.hpp>
#include <deque>
#include <exception>
#include <utility>

namespace datamunge::rl::environments {

/// @brief Own the C++ children and keep the borrowed native dispatcher alive.
struct VecEnv::Impl {
  /// @brief Temporary context for row-by-row factory calls.
  struct Construction {
    Impl&          owner;   ///< Destination for newly owned children.
    const Factory& factory; ///< Borrowed factory for this call.

    /// @brief Create one owned child and give its stable bridge to the native batch.
    static datamunge_status make(void* data, int, datamunge_rl_Env* value) {
      return base::guard([&] {
        auto& context = *static_cast<Construction*>(data);
        auto& owner   = context.owner;
        owner.envs.push_back(context.factory());
        if (!owner.envs.back()) {
          *value = {};
          return;
        }
        *value = owner.bridges.emplace_back(*owner.envs.back()).get();
      });
    }
  };

  /// @brief Record owning row results without copying them through a borrowed view.
  struct Result {
    Impl&                      owner; ///< Holds the child environments and worker exception slots.
    const std::vector<Action>* actions; ///< Original actions, or null during a reset.
    std::vector<Obs>&          obs;     ///< Live observations after a reset or step.
    VecStep*                   out;     ///< Flags, rewards and final observations for a step.

    /// @brief Move one C++ reset observation into the live row.
    datamunge_status reset(int row) {
      obs[row] = owner.envs[row]->reset();
      return DATAMUNGE_OK;
    }

    /// @brief Move one C++ step observation to the live or final row and report whether to reset.
    datamunge_status step(int row, bool* finished) {
      auto result          = owner.envs[row]->step((*actions)[row]);
      out->reward[row]     = result.reward;
      out->terminated[row] = result.terminated;
      out->truncated[row]  = result.truncated;
      *finished            = result.done();
      auto& target         = *finished ? out->final_obs : obs;
      target[row]          = std::move(result.obs);
      return DATAMUNGE_OK;
    }

    /// @brief Execute the native reset choreography on one worker without unwinding into C.
    static datamunge_status visit(void* data, int row) {
      auto& context = *static_cast<Result*>(data);
      return base::guard(
          [&] { return datamunge_rl_vec_run_row_impl(&context, row, context.actions != nullptr); });
    }

    /// @brief Transfer the current worker's exception before it starts another row.
    static void failure(void* data, int row) {
      auto& context             = *static_cast<Result*>(data);
      context.owner.errors[row] = std::exchange(base::detail::pending_exception, nullptr);
    }
  };

  /// @brief Use the same native row order in serial and on the worker team.
  void run(Result& output) {
    if (!parallel) {
      interface_detail::check(datamunge_rl_vec_each_row_impl(
          static_cast<int>(envs.size()),
          [&](int row) {
            return datamunge_rl_vec_run_row_impl(&output, row, output.actions != nullptr);
          },
          nullptr));
      return;
    }
    int        row = -1;
    const auto status =
        datamunge_rl_VecEnv_dispatch(batch.get(), &output, Result::visit, Result::failure, &row);
    if (status == DATAMUNGE_OK)
      return;
    if (row >= 0) {
      auto error = std::move(errors[row]);
      std::fill(errors.begin(), errors.end(), nullptr);
      if (error)
        std::rethrow_exception(error);
    }
    base::check(status);
  }

  std::vector<std::unique_ptr<Env>> envs;    ///< Owning children.
  std::deque<BorrowedEnv>           bridges; ///< Stable bridge addresses for the native dispatcher.
  std::vector<std::exception_ptr>   errors;  ///< Failure payloads written by distinct workers.
  bool                              parallel = false; ///< Whether the native pool has workers.
  base::Handle<datamunge_rl_VecEnv, datamunge_rl_VecEnv_free>
      batch; ///< Native workers and dispatch.
};

VecEnv::VecEnv(const Factory& factory, int n, uint64_t seed, int threads)
    : impl_(std::make_unique<Impl>()) {
  Impl::Construction   context{*impl_, factory};
  datamunge_rl_VecEnv* batch = nullptr;
  const auto           make  = factory ? Impl::Construction::make : nullptr;
  interface_detail::check(datamunge_rl_VecEnv_create(make, &context, n, seed, threads, &batch));
  impl_->batch    = decltype(impl_->batch)(batch);
  impl_->parallel = threads > 1 && n > 1;
  if (impl_->parallel)
    impl_->errors.resize(n);
}

VecEnv::~VecEnv() = default;

int VecEnv::size() const {
  return static_cast<int>(impl_->envs.size());
}

Env& VecEnv::env(int i) {
  if (i < 0 || i >= size())
    throw std::out_of_range("environment index");
  return *impl_->envs[i];
}

int VecEnv::obs_size() const {
  return impl_->envs[0]->obs_size();
}

ActionSpace VecEnv::action_space() const {
  return impl_->envs[0]->action_space();
}

std::vector<Obs> VecEnv::reset() {
  std::vector<Obs> out(size());
  Impl::Result     context{*impl_, nullptr, out, nullptr};
  impl_->run(context);
  return out;
}

VecStep VecEnv::step(const std::vector<Action>& actions) {
  const int count = size();
  if (actions.size() != static_cast<size_t>(count))
    throw std::invalid_argument("one action per environment required");
  interface_detail::check(datamunge_rl_vec_each_row_impl(
      count,
      [&](int i) {
        ValidateAction(impl_->envs[i]->action_space(), actions[i]);
        return DATAMUNGE_OK;
      },
      nullptr));
  VecStep out;
  out.obs.resize(count);
  out.reward.resize(count);
  out.terminated.resize(count);
  out.truncated.resize(count);
  out.final_obs.resize(count);
  Impl::Result context{*impl_, &actions, out.obs, &out};
  impl_->run(context);
  return out;
}

} // namespace datamunge::rl::environments
