#pragma once

/// @file subsample_detail.hpp
/// @brief Shared uniform sampling without replacement (wrapper over subsample_detail.h).

#include "subsample_detail.h"

#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

/// @brief Internal row subsampling shared by statistical estimators.
namespace datamunge::stats::subsample_detail {

/// @brief Raw words of a caller's std::mt19937_64 for the C samplers.
inline datamunge_status mt19937_64_next(void* engine, std::uint64_t* out) {
    *out = (*static_cast<std::mt19937_64*>(engine))();
    return DATAMUNGE_OK;
}

/// @brief Uniformly selects a subset without replacement and restores input row order.
inline void draw_rows(std::vector<std::size_t>& indices, std::size_t size, std::mt19937_64& random) {
    datamunge_random_Source source = datamunge_random_source(mt19937_64_next, &random);
    base::check(datamunge_stats_subsample_draw_rows(indices.data(), indices.size(), size, &source));
}

} // namespace datamunge::stats::subsample_detail
