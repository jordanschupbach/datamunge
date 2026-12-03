#pragma once

/// @file
/// @brief Shared sampling primitives for differential evolution (wrapper over
///        differential_evolution_detail.h).

#include "differential_evolution_detail.h"

#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>

namespace datamunge::optim::detail {

/// @brief Raw words of a caller's std::mt19937_64 for the C samplers.
inline datamunge_status mt19937_64_next(void* engine, std::uint64_t* out) {
    *out = (*static_cast<std::mt19937_64*>(engine))();
    return DATAMUNGE_OK;
}

/// @brief Rejection-sample distinct population indices, excluding the target.
/// @param rng Caller-owned local engine; advanced in place.
/// @param population_size Population size, validated to allow count distinct candidates.
/// @param exclude Target index that must not be selected.
/// @param count Number of leading entries to fill, at most five.
/// @return Fixed-size array with count distinct valid indices; unused entries remain zero.
inline std::array<std::size_t, 5> random_distinct_indices(std::mt19937_64& rng, const std::size_t population_size,
                                                   const std::size_t exclude, const std::size_t count) {
    datamunge_random_Source source = datamunge_random_source(mt19937_64_next, &rng);
    std::array<std::size_t, 5> result{};
    base::check(datamunge_optim_random_distinct_indices(&source, population_size, exclude, count, result.data()));
    return result;
}

} // namespace datamunge::optim::detail
