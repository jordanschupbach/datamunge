/// @file general_problem_solver.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/general_problem_solver.h).
#include <datamunge/algorithms/general_problem_solver.h>
#include <datamunge/algorithms/general_problem_solver.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

std::vector<datamunge_algorithms_PlanningAction> c_actions(const std::vector<PlanningAction>& actions) {
    std::vector<datamunge_algorithms_PlanningAction> out;
    out.reserve(actions.size());
    for (const auto& a : actions) out.push_back({b::text(a.name), a.require, a.add, a.remove});
    return out;
}

PlanningRun convert(const datamunge_algorithms_PlanningRun& r, const std::vector<PlanningAction>& actions) {
    PlanningRun out;
    out.result.found       = r.found;
    out.result.final_state = r.final_state;
    out.action_indices.assign(r.action_indices, r.action_indices + r.action_count);
    if (r.found)
        for (const auto index : out.action_indices) out.result.actions.push_back(actions[index].name);
    auto& w           = out.work;
    w.visits          = r.work.visits;
    w.expanded        = r.work.expanded;
    w.operator_checks = r.work.operator_checks;
    w.applicable      = r.work.applicable;
    w.repeat_prunes   = r.work.repeat_prunes;
    w.reopenings      = r.work.reopenings;
    w.depth_cutoffs   = r.work.depth_cutoffs;
    w.backtracks      = r.work.backtracks;
    w.distinct_states = r.work.distinct_states;
    w.peak_stack      = r.work.peak_stack;
    return out;
}

struct RunOwner {
    datamunge_algorithms_PlanningRun r{};
    ~RunOwner() { datamunge_algorithms_PlanningRun_free(&r); }
};
struct TraceOwner {
    datamunge_algorithms_PlanningTrace t{};
    ~TraceOwner() { datamunge_algorithms_PlanningTrace_free(&t); }
};
} // namespace

std::string planning_event_name(PlanningEventKind kind) {
    const char* name = nullptr;
    b::check(datamunge_algorithms_planning_event_name(static_cast<datamunge_algorithms_PlanningEventKind>(kind),
                                                      &name));
    return name;
}

PlanningResult general_problem_solver(std::uint64_t initial, std::uint64_t goals,
                                      const std::vector<PlanningAction>& actions, std::size_t max_steps) {
    return general_problem_solver_run(initial, goals, actions, max_steps).result;
}

PlanningRun general_problem_solver_run(std::uint64_t initial, std::uint64_t goals,
                                       const std::vector<PlanningAction>& actions, std::size_t max_steps) {
    const auto a = c_actions(actions);
    RunOwner   o;
    b::check(datamunge_algorithms_general_problem_solver_run(initial, goals, a.data(), a.size(), max_steps, &o.r));
    return convert(o.r, actions);
}

PlanningTrace general_problem_solver_trace(std::uint64_t initial, std::uint64_t goals,
                                           const std::vector<PlanningAction>& actions, std::size_t max_steps,
                                           std::size_t max_events) {
    const auto a = c_actions(actions);
    TraceOwner o;
    b::check(datamunge_algorithms_general_problem_solver_trace(initial, goals, a.data(), a.size(), max_steps,
                                                               max_events, &o.t));
    PlanningTrace trace;
    trace.initial   = initial;
    trace.goals     = goals;
    trace.operators = actions;
    trace.run       = convert(o.t.run, actions);
    trace.events.reserve(o.t.event_count);
    for (std::size_t i = 0; i < o.t.event_count; ++i) {
        const auto&   e = o.t.events[i];
        PlanningEvent x;
        x.kind               = static_cast<PlanningEventKind>(e.kind);
        x.state              = e.state;
        x.next_state         = e.next_state;
        x.depth              = e.depth;
        x.action_index       = e.action_index;
        x.previous_depth     = e.previous_depth;
        x.applicable         = e.applicable;
        x.has_previous_depth = e.has_previous_depth;
        trace.events.push_back(x);
    }
    return trace;
}

PlanningCertificate check_planning_plan(std::uint64_t initial, std::uint64_t goals,
                                        const std::vector<PlanningAction>& actions,
                                        const std::vector<std::size_t>& action_indices, std::size_t max_states) {
    const auto                               a = c_actions(actions);
    datamunge_algorithms_PlanningCertificate c{};
    b::check(datamunge_algorithms_check_planning_plan(initial, goals, a.data(), a.size(), action_indices.data(),
                                                      action_indices.size(), max_states, &c));
    PlanningCertificate out;
    out.applicable    = c.applicable;
    out.reaches_goals = c.reaches_goals;
    out.applied       = c.applied;
    out.final_state   = c.final_state;
    out.states.assign(c.states, c.states + c.state_count);
    datamunge_algorithms_PlanningCertificate_free(&c);
    return out;
}

std::vector<PlanningAction> planning_binary_counter(std::size_t bits) {
    datamunge_algorithms_PlanningActions a{};
    b::check(datamunge_algorithms_planning_binary_counter(bits, &a));
    std::vector<PlanningAction> out;
    out.reserve(a.count);
    for (std::size_t k = 0; k < a.count; ++k) {
        const auto& x = a.actions[k];
        out.push_back({std::string(x.name.data, x.name.size), x.require, x.add, x.remove});
    }
    datamunge_algorithms_PlanningActions_free(&a);
    return out;
}
} // namespace datamunge::algorithms
