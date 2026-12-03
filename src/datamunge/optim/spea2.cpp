/// @file spea2.cpp
/// @brief SPEA2 scoring, archive selection and seeded producer (wrapper over datamunge/optim/spea2.h).
#include <datamunge/optim/spea2.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/spea2.h>

/// @brief Canonical checked native producers and owned values.
namespace datamunge::optim {

/// @brief Private conversions between the C and C++ records.
namespace {
/// @brief Options as the C struct.
datamunge_optim_SPEA2Options c_options(const SPEA2Options& o) {
  return {o.population_size,     o.archive_size,       o.max_generations,   o.crossover_rate,
          o.eta_crossover,       o.mutation_rate,      o.eta_mutation,      o.seed,
          o.max_pool_size,       o.max_evaluations,    o.max_dominance_tests, o.max_distance_calls,
          o.max_history_values};
}
/// @brief Rows [i * width, (i + 1) * width) of a flat C array.
std::vector<double> row(const double* p, std::size_t i, std::size_t width) {
  return width ? std::vector<double>(p + i * width, p + (i + 1) * width) : std::vector<double>{};
}
/// @brief A C candidate with its vectors.
SPEA2Candidate candidate(const datamunge_optim_SPEA2Candidate& c, std::vector<double> x, std::vector<double> f) {
  return {std::move(x), std::move(f), c.fitness, c.strength, c.raw, c.density, c.pool_index};
}
/// @brief Frees a C run on scope exit.
struct RunGuard {
  datamunge_optim_SPEA2Run* p; ///< Owned run.
  ~RunGuard() { datamunge_optim_SPEA2Run_free(p); }
};
/// @brief Frees a C selection on scope exit.
struct SelectionGuard {
  datamunge_optim_SPEA2Selection* p; ///< Owned selection.
  ~SelectionGuard() { datamunge_optim_SPEA2Selection_free(p); }
};
/// @brief Runs the C producer and converts its result.
SPEA2Run produce(
    MultiObjectiveFunction&    function,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    const SPEA2Options&        options,
    bool                       capture) {
  const datamunge_optim_SPEA2Options           o = c_options(options);
  detail::FunctionBridge                       bridge;
  const datamunge_optim_MultiObjectiveFunction table = bridge.multi_objective(function);
  datamunge_optim_SPEA2Run                     c{};
  base::check(datamunge_optim_spea2_run(&table, lower.data(), lower.size(), upper.data(), upper.size(), &o,
                                        capture ? 1 : 0, &c));
  RunGuard          guard{&c};
  const std::size_t n = c.n, m = c.m;
  SPEA2Run          r;
  r.front.reserve(c.front_count);
  for (std::size_t i = 0; i < c.front_count; ++i) r.front.push_back({row(c.front_x, i, n), row(c.front_f, i, m)});
  r.evaluations      = c.evaluations;
  r.dominance_tests  = c.dominance_tests;
  r.distance_calls   = c.distance_calls;
  r.archive_removals = c.archive_removals;
  r.generations.reserve(c.generation_count);
  for (std::size_t g = 0; g < c.generation_count; ++g) {
    const auto&     cg = c.generations[g];
    SPEA2Generation out;
    out.generation  = cg.generation;
    out.evaluations = cg.evaluations;
    out.pool.reserve(cg.pool_count);
    for (std::size_t i = 0; i < cg.pool_count; ++i)
      out.pool.push_back(candidate(cg.pool[i], row(cg.pool_x, i, n), row(cg.pool_f, i, m)));
    out.selected.assign(cg.selected, cg.selected + cg.selected_count);
    out.truncated.assign(cg.truncated, cg.truncated + cg.truncated_count);
    r.generations.push_back(std::move(out));
  }
  return r;
}
} // namespace

SPEA2::SPEA2(SPEA2Options options) : options_(options) {}

SPEA2Run SPEA2::optimize_run(
    MultiObjectiveFunction&    f,
    const std::vector<double>& lo,
    const std::vector<double>& hi) const {
  return produce(f, lo, hi, options_, false);
}
SPEA2Run SPEA2::optimize_trace(
    MultiObjectiveFunction&    f,
    const std::vector<double>& lo,
    const std::vector<double>& hi) const {
  return produce(f, lo, hi, options_, true);
}
std::vector<ParetoPoint> SPEA2::optimize(
    MultiObjectiveFunction&    f,
    const std::vector<double>& lo,
    const std::vector<double>& hi) const {
  return optimize_run(f, lo, hi).front;
}
SPEA2Selection spea2_select_trace(
    const std::vector<std::vector<double>>& values,
    std::size_t                             capacity,
    const SPEA2Options&                     options) {
  std::vector<const double*> rows;
  std::vector<std::size_t>   sizes;
  rows.reserve(values.size());
  sizes.reserve(values.size());
  for (const auto& f : values) {
    rows.push_back(f.data());
    sizes.push_back(f.size());
  }
  const datamunge_optim_SPEA2Options o = c_options(options);
  datamunge_optim_SPEA2Selection     c{};
  base::check(
      datamunge_optim_spea2_select_trace(rows.data(), sizes.data(), values.size(), capacity, &o, &c));
  SelectionGuard guard{&c};
  SPEA2Selection out;
  out.pool.reserve(c.pool_count);
  for (std::size_t i = 0; i < c.pool_count; ++i) out.pool.push_back(candidate(c.pool[i], {}, values[i]));
  out.selected.assign(c.selected, c.selected + c.selected_count);
  out.truncated.assign(c.truncated, c.truncated + c.truncated_count);
  out.dominance_tests = c.dominance_tests;
  out.distance_calls  = c.distance_calls;
  return out;
}
} // namespace datamunge::optim
