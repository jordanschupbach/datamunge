/// @file nsga2.cpp
/// @brief NSGA-II producers (wrapper over datamunge/optim/nsga2.h).
#include <datamunge/optim/nsga2.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/nsga2.h>

namespace datamunge::optim {
namespace {
/// @brief Row pointers and lengths of a point cohort, as the C API takes them.
struct Rows {
  std::vector<const double*> f;  ///< Objective rows.
  std::vector<std::size_t>   fs; ///< Objective lengths.
  std::vector<const double*> x;  ///< Coordinate rows.
  std::vector<std::size_t>   xs; ///< Coordinate lengths.
};
/// @brief Rows of @p points.
Rows rows(const std::vector<ParetoPoint>& points) {
  Rows r;
  r.f.reserve(points.size());
  r.fs.reserve(points.size());
  r.x.reserve(points.size());
  r.xs.reserve(points.size());
  for (const auto& p : points) {
    r.f.push_back(p.objectives.data());
    r.fs.push_back(p.objectives.size());
    r.x.push_back(p.coordinates.data());
    r.xs.push_back(p.coordinates.size());
  }
  return r;
}
/// @brief Rows [i * width, (i + 1) * width) of a flat C array.
std::vector<double> row(const double* p, std::size_t i, std::size_t width) {
  return width ? std::vector<double>(p + i * width, p + (i + 1) * width) : std::vector<double>{};
}
/// @brief C work counters as NSGA2Work.
NSGA2Work work(const datamunge_optim_NSGA2Work& w) {
  return {w.evaluations,    w.ranking_passes, w.ranking_pairs, w.ranking_dominance_calls,
          w.crowding_sorts, w.crowding_gaps,  w.tournaments,   w.offspring_pairs};
}
/// @brief The points of an optimizer cohort (x/f arrays of the C ranking).
std::vector<ParetoPoint> cohort(const datamunge_optim_NSGA2Ranking& r) {
  std::vector<ParetoPoint> points;
  points.reserve(r.count);
  for (std::size_t i = 0; i < r.count; ++i) points.push_back({row(r.x, i, r.n), row(r.f, i, r.m)});
  return points;
}
/// @brief C ranking as NSGA2Ranking with the given points.
NSGA2Ranking ranking(const datamunge_optim_NSGA2Ranking& c, std::vector<ParetoPoint> points) {
  NSGA2Ranking r;
  r.points = std::move(points);
  r.ranks.assign(c.ranks, c.ranks + c.count);
  r.crowding.assign(c.crowding, c.crowding + c.count);
  r.crowding_assigned.assign(c.crowding_assigned, c.crowding_assigned + c.count);
  r.fronts.reserve(c.front_count);
  for (std::size_t f = 0; f < c.front_count; ++f)
    r.fronts.emplace_back(c.front_ids + c.front_offsets[f], c.front_ids + c.front_offsets[f + 1]);
  r.work = work(c.work);
  return r;
}
/// @brief C ranking trace as NSGA2RankingTrace with the given points.
NSGA2RankingTrace ranking_trace(const datamunge_optim_NSGA2RankingTrace& c, std::vector<ParetoPoint> points) {
  NSGA2RankingTrace t;
  t.ranking = ranking(c.ranking, std::move(points));
  t.pairs.reserve(c.pair_count);
  for (std::size_t i = 0; i < c.pair_count; ++i) {
    const auto& p = c.pairs[i];
    t.pairs.push_back({p.first, p.second, p.relation, p.calls});
  }
  t.orders.reserve(c.order_count);
  for (std::size_t i = 0; i < c.order_count; ++i) {
    const auto& o = c.orders[i];
    t.orders.push_back({o.front, o.objective,
                        std::vector<std::size_t>(c.order_ids + o.offset, c.order_ids + o.offset + o.count), o.range});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
/// @brief Frees a C ranking trace on scope exit.
struct RankingTraceGuard {
  datamunge_optim_NSGA2RankingTrace* p; ///< Owned trace.
  ~RankingTraceGuard() { datamunge_optim_NSGA2RankingTrace_free(p); }
};
/// @brief Frees a C run and history on scope exit.
struct RunGuard {
  datamunge_optim_NSGA2Run*   run;   ///< Owned run.
  datamunge_optim_NSGA2Trace* trace; ///< Owned history.
  ~RunGuard() {
    datamunge_optim_NSGA2Run_free(run);
    datamunge_optim_NSGA2Trace_free(trace);
  }
};
/// @brief Six 2-objective points without coordinates.
std::vector<ParetoPoint> six(void (*fill)(double*)) {
  double p[12];
  fill(p);
  std::vector<ParetoPoint> out;
  out.reserve(6);
  for (std::size_t i = 0; i < 6; ++i) out.push_back({{}, {p[2 * i], p[2 * i + 1]}});
  return out;
}
} // namespace

NSGA2Ranking nsga2_rank(const std::vector<ParetoPoint>& points) {
  const Rows                   r = rows(points);
  datamunge_optim_NSGA2Ranking c{};
  base::check(datamunge_optim_nsga2_rank(r.f.data(), r.fs.data(), r.x.data(), r.xs.data(), points.size(), &c));
  struct Guard {
    datamunge_optim_NSGA2Ranking* p;
    ~Guard() { datamunge_optim_NSGA2Ranking_free(p); }
  } guard{&c};
  return ranking(c, points);
}
NSGA2RankingTrace nsga2_rank_trace(const std::vector<ParetoPoint>& points, std::size_t cap) {
  const Rows                        r = rows(points);
  datamunge_optim_NSGA2RankingTrace c{};
  base::check(
      datamunge_optim_nsga2_rank_trace(r.f.data(), r.fs.data(), r.x.data(), r.xs.data(), points.size(), cap, &c));
  RankingTraceGuard guard{&c};
  return ranking_trace(c, points);
}
NSGA2SurvivalTrace
nsga2_survival_trace(const std::vector<ParetoPoint>& points, std::size_t keep, std::size_t cap) {
  const Rows                         r = rows(points);
  datamunge_optim_NSGA2SurvivalTrace c{};
  base::check(datamunge_optim_nsga2_survival_trace(r.f.data(), r.fs.data(), r.x.data(), r.xs.data(), points.size(),
                                                   keep, cap, &c));
  struct Guard {
    datamunge_optim_NSGA2SurvivalTrace* p;
    ~Guard() { datamunge_optim_NSGA2SurvivalTrace_free(p); }
  } guard{&c};
  NSGA2SurvivalTrace t;
  t.combined = ranking_trace(c.combined, points);
  t.selected.assign(c.selected, c.selected + c.selected_count);
  t.captured_entries = c.captured_entries;
  return t;
}
NSGA2::NSGA2(NSGA2Options options) : options_(options) {}
NSGA2Run NSGA2::execute(
    MultiObjectiveFunction&    function,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    NSGA2Trace*                history,
    std::size_t                cap) const {
  const datamunge_optim_NSGA2Options o{options_.population_size, options_.max_generations, options_.crossover_rate,
                                       options_.eta_crossover,   options_.mutation_rate,   options_.eta_mutation,
                                       options_.seed};
  detail::FunctionBridge                       bridge;
  const datamunge_optim_MultiObjectiveFunction table = bridge.multi_objective(function);
  datamunge_optim_NSGA2Run                     c{};
  datamunge_optim_NSGA2Trace                   h{};
  base::check(datamunge_optim_nsga2_run(&table, lower.data(), lower.size(), upper.data(), upper.size(), &o, cap, &c,
                                        history ? &h : nullptr));
  RunGuard                 guard{&c, &h};
  const std::size_t        n = c.n, m = c.objectives, N = c.effective_population;
  NSGA2Run                 result;
  result.population.reserve(N);
  for (std::size_t i = 0; i < N; ++i) result.population.push_back({row(c.population_x, i, n), row(c.population_f, i, m)});
  result.front.reserve(c.front_count);
  for (std::size_t k = 0; k < c.front_count; ++k) result.front.push_back(result.population[c.front[k]]);
  result.effective_population = N;
  result.objectives           = m;
  result.work                 = work(c.work);
  if (history) {
    history->options = options_;
    history->lower   = lower;
    history->upper   = upper;
    history->initial = ranking_trace(h.initial, cohort(h.initial.ranking));
    history->generations.reserve(h.generation_count);
    for (std::size_t g = 0; g < h.generation_count; ++g) {
      const auto&          cg = h.generations[g];
      NSGA2GenerationTrace out;
      out.tournaments.reserve(cg.tournament_count);
      for (std::size_t i = 0; i < cg.tournament_count; ++i) {
        const auto& t = cg.tournaments[i];
        out.tournaments.push_back(
            {t.first, t.second, t.winner, t.rank_first, t.rank_second, t.crowding_first, t.crowding_second});
      }
      out.parents.reserve(cg.parent_count);
      for (std::size_t i = 0; i < cg.parent_count; ++i) {
        const auto& p = cg.parents[i];
        out.parents.push_back({p.first_parent, p.second_parent, p.first_child, p.second_child});
      }
      out.combined = ranking_trace(cg.combined, cohort(cg.combined.ranking));
      out.selected.assign(cg.selected, cg.selected + cg.selected_count);
      history->generations.push_back(std::move(out));
    }
    history->captured_entries = h.captured_entries;
  }
  return result;
}
std::vector<ParetoPoint> NSGA2::optimize(
    MultiObjectiveFunction&    f,
    const std::vector<double>& lower,
    const std::vector<double>& upper) const {
  return execute(f, lower, upper, nullptr, 0).front;
}
NSGA2Run NSGA2::run(
    MultiObjectiveFunction&    f,
    const std::vector<double>& lower,
    const std::vector<double>& upper) const {
  return execute(f, lower, upper, nullptr, 0);
}
NSGA2Trace NSGA2::trace(
    MultiObjectiveFunction&    f,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    std::size_t                cap) const {
  NSGA2Trace t;
  t.run = execute(f, lower, upper, &t, cap);
  return t;
}
std::vector<ParetoPoint> nsga2_demo_points() { return six(&datamunge_optim_nsga2_demo_points); }
std::vector<ParetoPoint> nsga2_truncation_points() { return six(&datamunge_optim_nsga2_truncation_points); }
std::vector<ParetoPoint> nsga2_sorted_front(const std::vector<ParetoPoint>& front) {
  const Rows               r = rows(front);
  std::vector<std::size_t> order(front.size());
  base::check(datamunge_optim_nsga2_sorted_front(r.f.data(), r.fs.data(), r.x.data(), r.xs.data(), front.size(),
                                                 order.data()));
  std::vector<ParetoPoint> result;
  result.reserve(front.size());
  for (auto i : order) result.push_back(front[i]);
  return result;
}
} // namespace datamunge::optim
