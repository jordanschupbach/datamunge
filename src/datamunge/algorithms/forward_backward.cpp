/// @file forward_backward.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/forward_backward.h).
#include <datamunge/algorithms/forward_backward.h>
#include <datamunge/algorithms/forward_backward.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

/// @brief Borrowed row view of a C++ model.
struct ModelView {
  std::vector<const double*> transition, emission;
  std::vector<std::size_t>   transition_widths, emission_widths;
  datamunge_algorithms_HiddenMarkovModel c{};
  explicit ModelView(const HiddenMarkovModel& h) {
    for (const auto& r : h.transition) {
      transition.push_back(r.data());
      transition_widths.push_back(r.size());
    }
    for (const auto& r : h.emission) {
      emission.push_back(r.data());
      emission_widths.push_back(r.size());
    }
    c = {h.initial.data(),  h.initial.size(),          transition.data(),     transition_widths.data(),
         transition.size(), emission.data(), emission_widths.data(), emission.size()};
  }
};

/// @brief base::check (DATAMUNGE_UNDERFLOW_ERROR maps to std::underflow_error).
void check(datamunge_status s) { b::check(s); }

template <class T>
std::vector<std::vector<T>> rows(const T* data, std::size_t r, std::size_t c) {
  std::vector<std::vector<T>> out;
  out.reserve(r);
  for (std::size_t i = 0; i < r; ++i) out.emplace_back(data + i * c, data + (i + 1) * c);
  return out;
}

struct ResultOwner {
  datamunge_algorithms_ForwardBackwardResult r{};
  ~ResultOwner() { datamunge_algorithms_ForwardBackwardResult_free(&r); }
};
struct EnumerationOwner {
  datamunge_algorithms_HmmPathEnumeration e{};
  ~EnumerationOwner() { datamunge_algorithms_HmmPathEnumeration_free(&e); }
};
} // namespace

ForwardBackwardResult forward_backward(const HiddenMarkovModel& h, const std::vector<std::size_t>& obs) {
  return forward_backward_work(h, obs, 0).result;
}

ForwardBackwardOutcome forward_backward_work(const HiddenMarkovModel&        h,
                                             const std::vector<std::size_t>& obs,
                                             std::size_t                     cap) {
  const ModelView                          m(h);
  ResultOwner                              o;
  datamunge_algorithms_ForwardBackwardWork w{};
  check(datamunge_algorithms_forward_backward_work(&m.c, obs.data(), obs.size(), cap, &o.r, &w));
  ForwardBackwardOutcome out;
  auto&                  r = out.result;
  r.alpha                  = rows(o.r.alpha, o.r.rows, o.r.cols);
  r.beta                   = rows(o.r.beta, o.r.rows, o.r.cols);
  r.gamma                  = rows(o.r.gamma, o.r.rows, o.r.cols);
  if (o.r.rows) r.scale.assign(o.r.scale, o.r.scale + o.r.rows);
  r.log_likelihood = o.r.log_likelihood;
  auto& k          = out.work;
  k.states                    = w.states;
  k.symbols                   = w.symbols;
  k.observations              = w.observations;
  k.initial_products          = w.initial_products;
  k.forward_transition_terms  = w.forward_transition_terms;
  k.forward_emission_products = w.forward_emission_products;
  k.forward_scalings          = w.forward_scalings;
  k.backward_initializations  = w.backward_initializations;
  k.backward_transition_terms = w.backward_transition_terms;
  k.backward_scalings         = w.backward_scalings;
  k.posterior_products        = w.posterior_products;
  k.posterior_divisions       = w.posterior_divisions;
  k.scale_logs                = w.scale_logs;
  k.completed_forward_steps   = w.completed_forward_steps;
  k.support_initial_tests     = w.support_initial_tests;
  k.support_pair_visits       = w.support_pair_visits;
  return out;
}

std::size_t forward_backward_entries(std::size_t n, std::size_t t) {
  std::size_t out = 0;
  b::check(datamunge_algorithms_forward_backward_entries(n, t, &out));
  return out;
}

std::size_t hmm_enumeration_paths(std::size_t n, std::size_t t) {
  std::size_t out = 0;
  b::check(datamunge_algorithms_hmm_enumeration_paths(n, t, &out));
  return out;
}

long double hmm_path_probability(const HiddenMarkovModel&        h,
                                 const std::vector<std::size_t>& obs,
                                 const std::vector<std::size_t>& q) {
  const ModelView m(h);
  long double     out = 0;
  check(datamunge_algorithms_hmm_path_probability(&m.c, obs.data(), obs.size(), q.data(), q.size(), &out));
  return out;
}

HmmPathEnumeration hmm_enumerate_paths(const HiddenMarkovModel&        h,
                                       const std::vector<std::size_t>& obs,
                                       std::size_t                     cap) {
  const ModelView  m(h);
  EnumerationOwner o;
  check(datamunge_algorithms_hmm_enumerate_paths(&m.c, obs.data(), obs.size(), cap, &o.e));
  const auto&        e = o.e;
  HmmPathEnumeration r;
  r.probability      = e.probability;
  r.log_likelihood   = e.log_likelihood;
  r.gamma            = rows(e.gamma, e.rows, e.cols);
  r.best_states.assign(e.best_states, e.best_states + e.best_count);
  r.best_probability = e.best_probability;
  r.paths            = e.paths;
  return r;
}

HiddenMarkovModel forward_backward_example_model() {
  double pi[DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_STATES];
  double a[DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_STATES * DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_STATES];
  double e[DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_STATES * DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_SYMBOLS];
  datamunge_algorithms_forward_backward_example_model(pi, a, e);
  constexpr std::size_t n = DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_STATES, k = DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_SYMBOLS;
  return {std::vector<double>(pi, pi + n), rows(a, n, n), rows(e, n, k)};
}

std::vector<std::size_t> forward_backward_example_observations() {
  std::vector<std::size_t> out(DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_OBSERVATIONS);
  datamunge_algorithms_forward_backward_example_observations(out.data());
  return out;
}

void hmm_validate(const HiddenMarkovModel& model, const std::vector<std::size_t>& observations) {
  const ModelView m(model);
  b::check(datamunge_algorithms_hmm_validate(&m.c, observations.data(), observations.size()));
}
} // namespace datamunge::algorithms
