/// @file gnome_sort.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/gnome_sort.h).
#include <datamunge/algorithms/gnome_sort.h>
#include <datamunge/algorithms/gnome_sort.hpp>
#include <datamunge/base/bridge.hpp>

#include <utility>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

GnomeSortRun convert(const datamunge_algorithms_GnomeSortRun& r) {
    GnomeSortRun out;
    out.output.assign(r.output, r.output + r.count);
    out.original_indices.assign(r.original_indices, r.original_indices + r.count);
    out.work.visits          = r.work.visits;
    out.work.key_comparisons = r.work.key_comparisons;
    out.work.swaps           = r.work.swaps;
    out.work.forward_steps   = r.work.forward_steps;
    out.work.backward_steps  = r.work.backward_steps;
    out.work.boundary_visits = r.work.boundary_visits;
    return out;
}

struct RunOwner {
    datamunge_algorithms_GnomeSortRun r{};
    ~RunOwner() { datamunge_algorithms_GnomeSortRun_free(&r); }
};
struct TraceOwner {
    datamunge_algorithms_GnomeSortTrace t{};
    ~TraceOwner() { datamunge_algorithms_GnomeSortTrace_free(&t); }
};
} // namespace

std::vector<int> gnome_sort(std::vector<int> a) {
    datamunge_algorithms_gnome_sort(a.data(), a.size());
    return a;
}

GnomeSortRun gnome_sort_run(std::vector<int> a) {
    RunOwner o;
    b::check(datamunge_algorithms_gnome_sort_run(a.data(), a.size(), &o.r));
    return convert(o.r);
}

GnomeSortTrace gnome_sort_trace(std::vector<int> a, std::size_t max_records) {
    TraceOwner o;
    b::check(datamunge_algorithms_gnome_sort_trace(a.data(), a.size(), max_records, &o.t));
    GnomeSortTrace out;
    out.run = convert(o.t.run);
    out.events.reserve(o.t.event_count);
    for (std::size_t i = 0; i < o.t.event_count; ++i) {
        const auto&    e = o.t.events[i];
        GnomeSortEvent x;
        x.kind                 = static_cast<GnomeSortEventKind>(e.kind);
        x.ordinal              = e.ordinal;
        x.index_before         = e.index_before;
        x.index_after          = e.index_after;
        x.compared             = e.compared;
        x.swapped              = e.swapped;
        x.left                 = e.left;
        x.right                = e.right;
        x.left_original_index  = e.left_original_index;
        x.right_original_index = e.right_original_index;
        out.events.push_back(x);
    }
    return out;
}

AdjacentSortInputs adjacent_sort_inputs(std::size_t n, std::size_t max_values) {
    datamunge_algorithms_AdjacentSortInputs a{};
    b::check(datamunge_algorithms_adjacent_sort_inputs(n, max_values, &a));
    AdjacentSortInputs out;
    out.ascending.assign(a.ascending, a.ascending + a.count);
    out.descending.assign(a.descending, a.descending + a.count);
    out.adjacent_inversion.assign(a.adjacent_inversion, a.adjacent_inversion + a.count);
    out.last_minimum.assign(a.last_minimum, a.last_minimum + a.count);
    datamunge_algorithms_AdjacentSortInputs_free(&a);
    return out;
}
} // namespace datamunge::algorithms
