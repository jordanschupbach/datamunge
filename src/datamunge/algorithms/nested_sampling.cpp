/// @file nested_sampling.cpp
/// @brief C++ wrappers over the C nested sampler (datamunge/algorithms/nested_sampling.h).
#include <datamunge/algorithms/nested_sampling.h>
#include <datamunge/algorithms/nested_sampling.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
using LogLikelihood = std::function<double(const std::vector<double>&)>;
/// @brief Callback state handed to the C sampler.
struct Call {
  const LogLikelihood* f;  ///< The callable.
  std::vector<double>  pt; ///< Reused coordinate vector.
};
/// @brief C trampoline running the callable under base::guard().
datamunge_status trampoline(const double* p, std::size_t d, void* user, double* value) {
  return base::guard([&] {
    auto& c = *static_cast<Call*>(user);
    c.pt.assign(p, p + d);
    *value = (*c.f)(c.pt);
  });
}
/// @brief Rows of @p d values.
std::vector<std::vector<double>> rows(const double* data, std::size_t count, std::size_t d) {
  std::vector<std::vector<double>> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    out.emplace_back(data + i * d, data + (i + 1) * d);
  return out;
}
/// @brief Converts a C result (not released here).
NestedSamplingResult convert(const datamunge_algorithms_NestedSamplingResult& c) {
  NestedSamplingResult r;
  r.log_evidence       = c.log_evidence;
  r.log_evidence_error = c.log_evidence_error;
  r.information        = c.information;
  r.iterations         = c.iterations;
  r.posterior_samples  = rows(c.samples, c.sample_count, c.dim);
  r.posterior_log_weights.assign(c.log_weights, c.log_weights + c.sample_count);
  return r;
}
/// @brief The C++ API's shape check shared with the C controls message.
void check_shape(const std::vector<double>& lo, const std::vector<double>& hi) {
  if (hi.size() != lo.size())
    throw std::invalid_argument("nested sampling: invalid complete controls");
}
} // namespace
NestedSamplingResult nested_sampling(
    const std::function<double(const std::vector<double>&)>& f,
    const std::vector<double>&                               lo,
    const std::vector<double>&                               hi,
    std::size_t                                              n,
    std::size_t                                              iterations,
    std::uint64_t                                            seed,
    std::size_t                                              steps) {
  check_shape(lo, hi);
  Call                                      call{&f, {}};
  datamunge_algorithms_NestedSamplingResult c{};
  base::check(datamunge_algorithms_nested_sampling(f ? &trampoline : nullptr, &call, lo.data(), hi.data(), lo.size(), n,
                                                   iterations, seed, steps, 1e-4, &c));
  struct Owner {
    datamunge_algorithms_NestedSamplingResult* p;
    ~Owner() { datamunge_algorithms_NestedSamplingResult_free(p); }
  } owner{&c};
  return convert(c);
}
NestedSamplingTrace nested_sampling_trace(
    const std::function<double(const std::vector<double>&)>& f,
    const std::vector<double>&                               lo,
    const std::vector<double>&                               hi,
    std::size_t                                              n,
    std::size_t                                              iterations,
    std::uint64_t                                            seed,
    std::size_t                                              steps,
    NestedSamplingOptions                                    options) {
  check_shape(lo, hi);
  Call                                     call{&f, {}};
  datamunge_algorithms_NestedSamplingTrace c{};
  base::check(datamunge_algorithms_nested_sampling_trace(f ? &trampoline : nullptr, &call, lo.data(), hi.data(),
                                                         lo.size(), n, iterations, seed, steps,
                                                         options.max_trace_entries, options.remaining_fraction, &c));
  struct Owner {
    datamunge_algorithms_NestedSamplingTrace* p;
    ~Owner() { datamunge_algorithms_NestedSamplingTrace_free(p); }
  } owner{&c};
  const std::size_t   d = lo.size();
  NestedSamplingTrace t;
  t.num_live           = n;
  t.max_iterations     = iterations;
  t.seed               = seed;
  t.walk_steps         = steps;
  t.max_trace_entries  = options.max_trace_entries;
  t.remaining_fraction = options.remaining_fraction;
  t.lo                 = lo;
  t.hi                 = hi;
  t.result             = convert(c.result);
  t.initial_live.reserve(c.initial_count);
  for (std::size_t i = 0; i < c.initial_count; ++i)
    t.initial_live.push_back({std::vector<double>(c.initial_points + i * d, c.initial_points + (i + 1) * d),
                              c.initial_log_likelihood[i]});
  t.proposals.reserve(c.proposal_count);
  for (std::size_t i = 0; i < c.proposal_count; ++i) {
    const auto&            s = c.proposals[i];
    NestedSamplingProposal p;
    p.iteration = s.iteration;
    p.step      = s.step;
    p.point.assign(c.proposal_points + i * d, c.proposal_points + (i + 1) * d);
    p.in_box         = s.in_box;
    p.evaluated      = s.evaluated;
    p.log_likelihood = s.log_likelihood;
    p.accepted       = s.accepted;
    t.proposals.push_back(std::move(p));
  }
  t.iterations.reserve(c.iteration_count);
  for (std::size_t i = 0; i < c.iteration_count; ++i) {
    const auto&             s = c.iterations[i];
    const double*           v = c.iteration_vectors + i * 4 * d;
    NestedSamplingIteration r;
    r.worst    = s.worst;
    r.survivor = s.survivor;
    r.dead_point.assign(v, v + d);
    r.replacement.assign(v + d, v + 2 * d);
    r.step_before.assign(v + 2 * d, v + 3 * d);
    r.step_after.assign(v + 3 * d, v + 4 * d);
    r.threshold                  = s.threshold;
    r.replacement_log_likelihood = s.replacement_log_likelihood;
    r.accepts                    = s.accepts;
    r.log_mass_before            = s.log_mass_before;
    r.log_mass_after             = s.log_mass_after;
    r.log_shell                  = s.log_shell;
    r.log_weight                 = s.log_weight;
    r.log_evidence_dead          = s.log_evidence_dead;
    r.log_remaining_estimate     = s.log_remaining_estimate;
    r.strict_replacement         = s.strict_replacement;
    r.stop                       = s.stop;
    t.iterations.push_back(std::move(r));
  }
  t.final_live.reserve(c.final_count);
  for (std::size_t i = 0; i < c.final_count; ++i) {
    const auto& s = c.final_live[i];
    t.final_live.push_back({std::vector<double>(c.final_points + i * d, c.final_points + (i + 1) * d), s.log_likelihood,
                            s.log_prior_weight, s.log_weight});
  }
  t.likelihood_calls  = c.likelihood_calls;
  t.captured_entries  = c.captured_entries;
  t.zero_evidence     = c.zero_evidence;
  t.heuristic_stopped = c.heuristic_stopped;
  t.raw_information   = c.raw_information;
  return t;
}
double nested_sampling_demo_log_likelihood(const std::vector<double>& p) {
  double v = 0;
  base::check(datamunge_algorithms_nested_sampling_demo_log_likelihood(p.data(), p.size(), &v));
  return v;
}
double nested_sampling_demo_log_evidence() {
  return datamunge_algorithms_nested_sampling_demo_log_evidence();
}
} // namespace datamunge::algorithms
