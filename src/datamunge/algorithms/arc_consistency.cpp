/// @file arc_consistency.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/arc_consistency.h).

#include <datamunge/algorithms/arc_consistency.h>
#include <datamunge/algorithms/arc_consistency.hpp>
#include <datamunge/base/bridge.hpp>

#include <cstddef>

namespace datamunge::algorithms {
namespace {

using Compatible = std::function<bool(int, int, int, int)>;

datamunge_status compatible_trampoline(int i, int a, int j, int b, void* user, bool* out) {
    return base::guard([&] { *out = (*static_cast<const Compatible*>(user))(i, a, j, b); });
}

} // namespace

Ac3Result ac3(std::vector<std::vector<int>>              domains,
              const std::vector<std::pair<int, int>>&    arcs,
              const std::function<bool(int, int, int, int)>& compatible) {
    std::vector<int>         values;
    std::vector<std::size_t> offsets{0};
    offsets.reserve(domains.size() + 1);
    for (const auto& d : domains) {
        values.insert(values.end(), d.begin(), d.end());
        offsets.push_back(values.size());
    }
    std::vector<datamunge_algorithms_Ac3Arc> c_arcs;
    c_arcs.reserve(arcs.size());
    for (const auto& [i, j] : arcs) c_arcs.push_back({i, j});
    struct Owner {
        datamunge_algorithms_Ac3Result c{};
        ~Owner() { datamunge_algorithms_Ac3Result_free(&c); }
    } owner;
    base::check(datamunge_algorithms_ac3(values.data(), offsets.data(), domains.size(), c_arcs.data(), c_arcs.size(),
                                         compatible_trampoline, const_cast<Compatible*>(&compatible), &owner.c));
    const auto& c = owner.c;
    Ac3Result   result;
    result.domains.resize(c.variable_count);
    for (std::size_t v = 0; v < c.variable_count; ++v)
        result.domains[v].assign(c.values + c.offsets[v], c.values + c.offsets[v + 1]);
    result.consistent = c.consistent;
    result.revisions  = c.revisions;
    result.removals   = c.removals;
    result.checks     = c.checks;
    result.candidates.assign(c.candidates, c.candidates + c.candidate_count);
    return result;
}

} // namespace datamunge::algorithms
