/// @file high_water_mark.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/high_water_mark.h).

#include <datamunge/algorithms/high_water_mark.h>
#include <datamunge/algorithms/high_water_mark.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

HighWaterMark high_water_mark(std::size_t n, const std::vector<std::pair<std::size_t, std::size_t>>& edges,
                              std::size_t start, std::size_t goal, const std::vector<double>& heuristic,
                              bool directed) {
    std::vector<std::size_t> flat;
    flat.reserve(2 * edges.size());
    for (const auto& [u, v] : edges) flat.push_back(u), flat.push_back(v);
    datamunge_algorithms_HighWaterMark c{};
    base::check(datamunge_algorithms_high_water_mark(n, flat.data(), edges.size(), start, goal, heuristic.data(),
                                                     heuristic.size(), directed ? 1 : 0, &c));
    HighWaterMark out;
    out.level   = c.level;
    out.below   = c.below;
    out.at_most = c.at_most;
    return out;
}

}  // namespace datamunge::algorithms
