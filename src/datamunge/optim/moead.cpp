/// @file moead.cpp
/// @brief Decomposition optimizer (wrapper over datamunge/optim/moead.h).
#include <datamunge/optim/moead.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/moead.h>

namespace datamunge::optim {

namespace {
/// @brief Rows [i * width, (i + 1) * width) of a flat C array.
std::vector<double> row(const double* p, std::size_t i, std::size_t width) {
  return std::vector<double>(p + i * width, p + (i + 1) * width);
}
/// @brief Frees a C result on scope exit.
struct ResultGuard {
  datamunge_optim_MOEADResult* p; ///< Owned result.
  ~ResultGuard() { datamunge_optim_MOEADResult_free(p); }
};
} // namespace

MOEAD::MOEAD(MOEADOptions options) : options_(std::move(options)) {}

std::vector<ParetoPoint> MOEAD::run(
    MultiObjectiveFunction&    function,
    const std::vector<double>& lower_bound,
    const std::vector<double>& upper_bound,
    MOEADTrace*                out,
    std::size_t                cap) const {
  const datamunge_optim_MOEADOptions o{options_.population_size, options_.max_generations,
                                       options_.neighborhood_size, options_.decomposition.data(),
                                       options_.decomposition.size(), options_.crossover_rate,
                                       options_.eta_crossover, options_.mutation_rate, options_.eta_mutation,
                                       options_.seed};
  detail::FunctionBridge      bridge;
  datamunge_optim_MOEADResult c{};
  const datamunge_optim_MultiObjectiveFunction table = bridge.multi_objective(function);
  base::check(datamunge_optim_moead_run(&table, lower_bound.data(), lower_bound.size(), upper_bound.data(),
                                        upper_bound.size(), &o, out ? 1 : 0, cap, &c));
  ResultGuard guard{&c};
  const std::size_t n = c.n, m = c.m, N = c.population, T = c.neighborhood;
  std::vector<ParetoPoint> front;
  front.reserve(c.front_count);
  for (std::size_t k = 0; k < c.front_count; ++k)
    front.push_back({row(c.final_x, c.front[k], n), row(c.final_f, c.front[k], m)});
  if (out) {
    out->options = options_;
    out->lower   = lower_bound;
    out->upper   = upper_bound;
    out->probe   = {std::vector<double>(c.probe_x, c.probe_x + n), std::vector<double>(c.probe_f, c.probe_f + m)};
    out->weights.reserve(N);
    out->neighbors.reserve(N);
    out->initial_population.reserve(N);
    out->final_population.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
      out->weights.push_back(row(c.weights, i, m));
      out->neighbors.emplace_back(c.neighbors + i * T, c.neighbors + (i + 1) * T);
      out->initial_population.push_back({row(c.initial_x, i, n), row(c.initial_f, i, m)});
      out->final_population.push_back({row(c.final_x, i, n), row(c.final_f, i, m)});
    }
    out->initial_ideal.assign(c.initial_ideal, c.initial_ideal + m);
    out->steps.reserve(c.step_count);
    for (std::size_t s = 0; s < c.step_count; ++s) {
      MOEADStep step;
      step.generation = c.steps[s].generation;
      step.subproblem = c.steps[s].subproblem;
      step.parent_a   = c.steps[s].parent_a;
      step.parent_b   = c.steps[s].parent_b;
      step.child      = {row(c.step_child_x, s, n), row(c.step_child_f, s, m)};
      step.ideal      = row(c.step_ideal, s, m);
      step.replacements.reserve(T);
      for (std::size_t q = 0; q < T; ++q) {
        const auto& r = c.replacements[s * T + q];
        step.replacements.push_back({r.neighbor, r.incumbent_score, r.child_score, r.replaced != 0});
      }
      out->steps.push_back(std::move(step));
    }
    out->final_ideal.assign(c.final_ideal, c.final_ideal + m);
    out->evaluations      = c.evaluations;
    out->captured_entries = c.captured_entries;
  }
  return front;
}

std::vector<ParetoPoint> MOEAD::optimize(
    MultiObjectiveFunction&    f,
    const std::vector<double>& l,
    const std::vector<double>& u) const {
  return run(f, l, u, nullptr, 0);
}
MOEADTrace MOEAD::trace(
    MultiObjectiveFunction&    f,
    const std::vector<double>& l,
    const std::vector<double>& u,
    std::size_t                cap) const {
  MOEADTrace t;
  t.front = run(f, l, u, &t, cap);
  return t;
}
} // namespace datamunge::optim
