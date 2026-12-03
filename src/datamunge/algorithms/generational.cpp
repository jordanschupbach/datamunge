/// @file generational.cpp
/// @brief C++ API over the C generational collector (datamunge/algorithms/generational.h); the
///        prepared heap keeps its sorted (source, field) slot set as a C++ container.
#include <datamunge/algorithms/generational.h>
#include <datamunge/algorithms/generational.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {
/// @brief Borrowed C view of an object graph (rows point into @p g).
struct View {
  std::vector<datamunge_algorithms_ObjectGraphRow> rows; ///< Row views.
  datamunge_algorithms_ObjectGraph graph{};              ///< Graph view.
  /// @brief Builds the view.  @param g The graph.
  explicit View(const ObjectGraph& g) {
    rows.reserve(g.refs.size());
    for (const auto& row : g.refs) rows.push_back({row.data(), row.size()});
    graph = {g.num_objects, rows.data(), rows.size(), g.roots.data(), g.roots.size(), g.sizes.data(), g.sizes.size()};
  }
};
/// @brief Converts C work counts.  @param w C counts.  @return C++ counts.
GenerationalWork work_of(const datamunge_algorithms_GenerationalWork& w) {
  GenerationalWork o;
  o.validation = {w.validation.rows, w.validation.references, w.validation.roots, w.validation.sizes};
  o.ages_checked = w.ages_checked;
  o.discovery_objects = w.discovery_objects;
  o.root_checks = w.root_checks;
  o.old_fields = w.old_fields;
  o.remembered_fields = w.remembered_fields;
  o.seed_candidates = w.seed_candidates;
  o.seed_marks = w.seed_marks;
  o.young_objects = w.young_objects;
  o.young_fields = w.young_fields;
  o.classified_young = w.classified_young;
  o.dense_result_slots = w.dense_result_slots;
  o.full_roots = w.full_roots;
  o.full_objects = w.full_objects;
  o.full_fields = w.full_fields;
  o.full_result_slots = w.full_result_slots;
  o.peak_young_stack = w.peak_young_stack;
  return o;
}
/// @brief Runs the C collector, optionally capturing events.
/// @param g Graph.  @param gen Ages.  @param events Receives events when non-null.  @param cap Event quota.
/// @return The owned run.
GenerationalRun run(const ObjectGraph& g, const std::vector<int>& gen, std::vector<GenerationalEvent>* events,
                    std::size_t cap) {
  const View v(g);
  datamunge_algorithms_GenerationalRun r{};
  datamunge_algorithms_GenerationalEvent* ev = nullptr;
  std::size_t count = 0;
  base::check(datamunge_algorithms_minor_gc_run(&v.graph, gen.data(), gen.size(), events ? &ev : nullptr,
                                                events ? &count : nullptr, cap, &r));
  struct Guard {
    datamunge_algorithms_GenerationalRun* r;
    datamunge_algorithms_GenerationalEvent* e;
    ~Guard() { datamunge_algorithms_GenerationalRun_free(r); datamunge_free(e); }
  } guard{&r, ev};
  GenerationalRun out;
  out.result.promoted.assign(r.promoted, r.promoted + r.num_objects);
  out.result.young_freed.assign(r.young_freed, r.young_freed + r.young_freed_count);
  out.result.remembered_set.assign(r.remembered_set, r.remembered_set + r.remembered_count);
  out.result.minor_scanned = r.minor_scanned;
  out.result.full_scanned = r.full_scanned;
  out.full_reachable.assign(r.full_reachable, r.full_reachable + r.num_objects);
  out.work = work_of(r.work);
  if (events) {
    events->reserve(count);
    for (std::size_t i = 0; i < count; ++i)
      events->push_back({datamunge_algorithms_generational_event_label(ev[i].kind), ev[i].object, ev[i].target,
                         ev[i].accepted, ev[i].stack_size});
  }
  return out;
}
} // namespace

GenerationalResult minor_gc(const ObjectGraph& g, const std::vector<int>& gen) {
  return minor_gc_run(g, gen).result;
}
GenerationalRun minor_gc_run(const ObjectGraph& g, const std::vector<int>& gen) {
  return run(g, gen, nullptr, 0);
}
GenerationalTrace
minor_gc_trace(const ObjectGraph& g, const std::vector<int>& gen, std::size_t max_events) {
  GenerationalTrace out;
  out.run = run(g, gen, &out.events, max_events);
  out.graph = g;
  out.generations = gen;
  return out;
}
GenerationalInput generational_chain_example(
    std::size_t old_count,
    std::size_t unreachable_young,
    std::size_t max_objects) {
  datamunge_algorithms_GenerationalInput c{};
  base::check(datamunge_algorithms_generational_chain_example(old_count, unreachable_young, max_objects, &c));
  struct Guard {
    datamunge_algorithms_GenerationalInput* c;
    ~Guard() { datamunge_algorithms_GenerationalInput_free(c); }
  } guard{&c};
  const auto n = static_cast<std::size_t>(c.num_objects);
  GenerationalInput out;
  out.graph.num_objects = c.num_objects;
  out.graph.refs.resize(n);
  for (std::size_t i = 0; i < n; ++i) out.graph.refs[i].assign(c.refs + c.ref_offsets[i], c.refs + c.ref_offsets[i + 1]);
  out.graph.roots = {c.roots[0], c.roots[1]};
  out.generations.assign(c.generations, c.generations + n);
  return out;
}
GenerationalHeap::GenerationalHeap(const ObjectGraph& graph, const std::vector<int>& generations) {
  datamunge_algorithms_GenerationalPrepared p{};
  {
    const View v(graph);
    base::check(datamunge_algorithms_generational_prepare(&v.graph, generations.data(), generations.size(), &p));
  }
  struct Guard {
    datamunge_algorithms_GenerationalPrepared* p;
    ~Guard() { datamunge_algorithms_GenerationalPrepared_free(p); }
  } guard{&p};
  preparation_ = work_of(p.work);
  graph_       = graph;
  generations_ = generations;
  young_ids_.assign(p.young_ids, p.young_ids + p.young_count);
  young_index_.assign(p.young_index, p.young_index + generations.size());
  for (std::size_t i = 0; i < p.slot_count; ++i) slots_.emplace_hint(slots_.end(), p.slot_sources[i], p.slot_fields[i]);
}
bool GenerationalHeap::set_reference(int source, std::size_t field, int target) {
  if (source < 0 || source >= graph_.num_objects || target < 0 || target >= graph_.num_objects ||
      field >= graph_.refs[source].size())
    throw std::out_of_range("generational: reference write outside modeled heap");
  const auto key      = std::pair{source, field};
  const bool boundary = young_index_[source] < 0 && young_index_[target] >= 0;
  if (boundary)
    slots_.insert(key);
  else
    slots_.erase(key);
  graph_.refs[source][field] = target;
  return boundary;
}
YoungCollection GenerationalHeap::collect() const {
  std::vector<int> sources;
  std::vector<std::size_t> fields;
  sources.reserve(slots_.size());
  fields.reserve(slots_.size());
  for (const auto& [source, field] : slots_) {
    sources.push_back(source);
    fields.push_back(field);
  }
  const View v(graph_);
  datamunge_algorithms_YoungCollection c{};
  base::check(datamunge_algorithms_generational_collect(&v.graph, young_ids_.data(), young_ids_.size(),
                                                        young_index_.data(), sources.data(), fields.data(),
                                                        sources.size(), &c));
  struct Guard {
    datamunge_algorithms_YoungCollection* c;
    ~Guard() { datamunge_algorithms_YoungCollection_free(c); }
  } guard{&c};
  YoungCollection out;
  out.survivors.assign(c.survivors, c.survivors + c.survivor_count);
  out.freed.assign(c.freed, c.freed + c.freed_count);
  out.work = work_of(c.work);
  return out;
}
std::vector<int> GenerationalHeap::remembered_sources() const {
  std::vector<int> out;
  for (const auto& [source, field] : slots_) {
    (void)field;
    if (out.empty() || out.back() != source)
      out.push_back(source);
  }
  return out;
}
ObjectGraph GenerationalHeap::snapshot() const {
  return graph_;
}
GenerationalWork GenerationalHeap::preparation_work() const {
  return preparation_;
}
} // namespace datamunge::algorithms
