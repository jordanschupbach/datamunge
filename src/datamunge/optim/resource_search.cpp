/// @file
/// @brief Synchronous and logical asynchronous scheduling with additive resource accounting
///        (wrapper over datamunge/optim/resource_search.h).

#include <datamunge/optim/resource_search.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/resource_search.h>

namespace datamunge::optim {
/// @brief Callback trampolines over the borrowed std::function objects.
namespace {

/// @brief The C++ callbacks of one search.
struct Callbacks {
  const StartTrial& start; ///< Borrowed initializer.
  const AdvanceTrial& advance; ///< Borrowed advancement.
  const TrialDuration& duration; ///< Borrowed optional duration.
};

datamunge_status start_trampoline(void* user, std::size_t trial, std::uint64_t seed) {
  return base::guard([&] { static_cast<Callbacks*>(user)->start(trial, seed); });
}

datamunge_status advance_trampoline(void* user, std::size_t trial, std::size_t previous, std::size_t target,
                                    double* loss) {
  return base::guard([&] { *loss = static_cast<Callbacks*>(user)->advance(trial, previous, target); });
}

datamunge_status duration_trampoline(void* user, std::size_t trial, std::size_t extra, double* elapsed) {
  return base::guard([&] { *elapsed = static_cast<Callbacks*>(user)->duration(trial, extra); });
}

/// @brief Copies a C observation.
ResourceObservation observation(const datamunge_optim_ResourceObservation& o) {
  return {o.trial, o.previous, o.resource, o.bracket, o.loss, o.completion};
}

} // namespace

ResourceSearchResult resource_search(const StartTrial& start, const AdvanceTrial& advance,
                                     const ResourceSearchOptions& options, const TrialDuration& duration) {
  Callbacks callbacks{start, advance, duration};
  const datamunge_optim_ResourceSearchOptions c_options{
      static_cast<int>(options.method), options.resource_budget, options.trials,  options.minimum_resource,
      options.maximum_resource,         options.reduction,       options.workers, options.seed,
      options.trace_limit};
  datamunge_optim_ResourceSearchResult c{};
  base::check(datamunge_optim_resource_search(start ? start_trampoline : nullptr,
                                              advance ? advance_trampoline : nullptr,
                                              duration ? duration_trampoline : nullptr, &callbacks, &c_options, &c));
  const struct Release {
    datamunge_optim_ResourceSearchResult* p; ///< Result to release.
    ~Release() { datamunge_optim_ResourceSearchResult_free(p); }
  } release{&c};
  ResourceSearchResult result;
  if (c.has_best) result.best = observation(c.best);
  result.consumed = c.consumed;
  result.starts = c.starts;
  result.evaluations = c.evaluations;
  result.trace.reserve(c.trace_size);
  for (std::size_t i = 0; i < c.trace_size; ++i) result.trace.push_back(observation(c.trace[i]));
  return result;
}

} // namespace datamunge::optim
