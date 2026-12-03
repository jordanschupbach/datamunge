/// @file memetic.cpp
/// @brief C++ wrapper over the C memetic max-cut producer (datamunge/algorithms/memetic.h).

#include <datamunge/algorithms/memetic.h>
#include <datamunge/algorithms/memetic.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Compressed C view of a C++ graph.
struct CGraph {
  std::vector<std::size_t>                      offsets{0}; ///< rows + 1 offsets.
  std::vector<datamunge_algorithms_MemeticEdge> edges;      ///< Concatenated lists.
  datamunge_algorithms_MemeticGraph             view{};     ///< Non-owning view.
  explicit CGraph(const MemeticGraph& g) {
    offsets.reserve(g.size() + 1);
    for (const auto& row : g) {
      for (const auto& [v, w] : row)
        edges.push_back({v, w});
      offsets.push_back(edges.size());
    }
    view.rows    = g.size();
    view.offsets = offsets.data();
    view.edges   = edges.data();
  }
};
/// @brief Expands a C graph.
MemeticGraph expand(const datamunge_algorithms_MemeticGraph& g) {
  MemeticGraph out(g.rows);
  for (std::size_t u = 0; u < g.rows; ++u)
    for (std::size_t k = g.offsets[u]; k < g.offsets[u + 1]; ++k)
      out[u].emplace_back(g.edges[k].v, g.edges[k].w);
  return out;
}
/// @brief Copies an int array.
std::vector<int> ints(const int* p, std::size_t n) {
  return n ? std::vector<int>(p, p + n) : std::vector<int>();
}
/// @brief Copies a C partition.
MemeticMaxCutResult from_c(const datamunge_algorithms_MemeticMaxCutResult& r) {
  return {r.value, ints(r.side, r.side_count)};
}
/// @brief Copies a C analysis.
MemeticAnalysis from_c(const datamunge_algorithms_MemeticAnalysis& a) {
  MemeticAnalysis out;
  out.result                = from_c(a.result);
  out.complete              = a.complete;
  out.locally_refined       = a.locally_refined;
  out.initialized           = a.initialized;
  out.generations_completed = a.generations_completed;
  const auto& w             = a.work;
  out.work = {w.rng_draws, w.local_sweeps, w.local_checks, w.delta_references, w.flips, w.individuals,
              w.fitness_references, w.best_comparisons, w.improvements};
  return out;
}
} // namespace
MemeticMaxCutResult memetic_max_cut(
    int                 n,
    const MemeticGraph& graph,
    int                 pop_size,
    int                 generations,
    std::uint64_t       seed) {
  return memetic_max_cut_analyze(n, graph, pop_size, generations, seed, 0).result;
}
MemeticAnalysis memetic_max_cut_analyze(
    int                 n,
    const MemeticGraph& graph,
    int                 pop_size,
    int                 generations,
    std::uint64_t       seed,
    std::size_t         max_checks) {
  const CGraph g(graph);
  struct Owner {
    datamunge_algorithms_MemeticAnalysis a{};
    ~Owner() { datamunge_algorithms_MemeticAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_memetic_max_cut_analyze(n, &g.view, pop_size, generations, seed, max_checks, &o.a));
  return from_c(o.a);
}
MemeticTrace memetic_max_cut_trace(
    int                 n,
    const MemeticGraph& graph,
    int                 pop_size,
    int                 generations,
    std::uint64_t       seed,
    std::size_t         max_checks,
    std::size_t         limit) {
  const CGraph g(graph);
  struct Owner {
    datamunge_algorithms_MemeticTrace t{};
    ~Owner() { datamunge_algorithms_MemeticTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_memetic_max_cut_trace(
      n, &g.view, pop_size, generations, seed, max_checks, limit, &o.t));
  const auto   V = static_cast<std::size_t>(o.t.n);
  MemeticTrace out;
  out.n                     = o.t.n;
  out.graph                 = expand(o.t.graph);
  out.population_size       = o.t.population_size;
  out.requested_generations = o.t.requested_generations;
  out.seed                  = o.t.seed;
  out.max_local_checks      = o.t.max_local_checks;
  out.analysis              = from_c(o.t.analysis);
  out.draws.reserve(o.t.draw_count);
  for (std::size_t k = 0; k < o.t.draw_count; ++k) {
    const auto& d = o.t.draws[k];
    out.draws.push_back({d.kind, d.generation, d.individual, d.slot, d.before, d.after, d.bound, d.choice, d.unit});
  }
  out.local_steps.reserve(o.t.local_step_count);
  for (std::size_t k = 0; k < o.t.local_step_count; ++k) {
    const auto& s = o.t.local_steps[k];
    out.local_steps.push_back({s.generation, s.individual, s.sweep, s.vertex, s.before, s.delta, s.flipped, s.after});
  }
  out.individuals.reserve(o.t.individual_count);
  for (std::size_t k = 0; k < o.t.individual_count; ++k) {
    const auto& i = o.t.individuals[k];
    out.individuals.push_back({i.generation, i.slot, i.parent_a, i.parent_b, ints(i.before_local, V),
                               ints(i.after_local, V), i.fitness, i.refined, i.first_draw, i.past_draw,
                               i.first_local, i.past_local});
  }
  out.generations.reserve(o.t.generation_count);
  for (std::size_t k = 0; k < o.t.generation_count; ++k) {
    const auto&       gen = o.t.generations[k];
    MemeticGeneration rec;
    rec.index = gen.index;
    for (std::size_t m = 0; m < gen.members; ++m)
      rec.population.push_back(ints(gen.population + m * V, V));
    rec.fitness.assign(gen.fitness, gen.fitness + gen.members);
    rec.best_index    = gen.best_index;
    rec.best_value    = gen.best_value;
    rec.mean_fitness  = gen.mean_fitness;
    rec.distinct_cuts = gen.distinct_cuts;
    out.generations.push_back(std::move(rec));
  }
  out.captured_entries = o.t.captured_entries;
  return out;
}
double memetic_cut_value(int n, const MemeticGraph& graph, const std::vector<int>& side) {
  const CGraph g(graph);
  double       out = 0;
  base::check(datamunge_algorithms_memetic_cut_value(n, &g.view, side.data(), side.size(), &out));
  return out;
}
MemeticMaxCutResult
memetic_max_cut_exact(int n, const MemeticGraph& graph, std::size_t max_vertices) {
  const CGraph g(graph);
  struct Owner {
    datamunge_algorithms_MemeticMaxCutResult r{};
    ~Owner() { datamunge_algorithms_MemeticMaxCutResult_free(&r); }
  } o;
  base::check(datamunge_algorithms_memetic_max_cut_exact(n, &g.view, max_vertices, &o.r));
  return from_c(o.r);
}
MemeticGraph memetic_demo_graph() {
  struct Owner {
    datamunge_algorithms_MemeticGraph g{};
    ~Owner() { datamunge_algorithms_MemeticGraph_free(&g); }
  } o;
  base::check(datamunge_algorithms_memetic_demo_graph(&o.g));
  return expand(o.g);
}
} // namespace datamunge::algorithms
